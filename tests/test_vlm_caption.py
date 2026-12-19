"""Unit tests for vlm_caption streaming, extraction, 5-tier TagInput, and CLI."""

from __future__ import annotations

import asyncio
from base64 import b64decode
import copy
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from openai import omit
from openai.types.responses import ResponseInputParam
from PIL import Image
from pydantic import TypeAdapter

from slopmachine.image_tagger.vlm_caption._cli import (
    ConsoleStreamHandler,
    main as cli_main,
    parse_tag_args,
)
from slopmachine.image_tagger.vlm_caption._stream import StreamEvent, handle_stream
from slopmachine.image_tagger.vlm_caption.caption import (
    TagInput,
    caption_image,
    extract_tagged_text,
    format_tags,
    revise_caption,
)
from slopmachine.image_tagger.wd14_tagger.tagger import TagResult

_INPUT_ADAPTER = TypeAdapter(ResponseInputParam)


class _FakeStream:
    def __init__(self, events: list[Any]) -> None:
        self._events = events
        self.closed = False

    async def __aenter__(self) -> _FakeStream:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.closed = True

    def __aiter__(self) -> _FakeStream:
        self._iter = iter(self._events)
        return self

    async def __anext__(self) -> Any:
        try:
            return next(self._iter)
        except StopIteration as err:
            raise StopAsyncIteration from err


class _FakeClient:
    def __init__(self, streams: list[_FakeStream]) -> None:
        self._streams = list(streams)
        self.calls: list[dict[str, Any]] = []
        self.closed = False
        self.responses = self

    async def __aenter__(self) -> _FakeClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.closed = True

    async def create(self, **kwargs: Any) -> _FakeStream:
        snapshot = {**kwargs, "input": copy.deepcopy(kwargs["input"])}
        # Validate every turn item against OpenAI's official ResponseInputParam union
        # (and ensure explicit "type": "message" for strict compatible servers like llama.cpp).
        _INPUT_ADAPTER.validate_python(snapshot["input"])
        for item in snapshot["input"]:
            assert "type" in item
        self.calls.append(snapshot)
        return self._streams.pop(0)


@pytest.fixture
def sample_image(tmp_path: Path) -> Path:
    img = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), color=(120, 150, 200)).save(img)
    return img


def _output_stream(text: str, *, reasoning: str | None = None) -> _FakeStream:
    events: list[Any] = []
    if reasoning is not None:
        events.extend(
            [
                SimpleNamespace(type="response.reasoning_text.delta", delta=reasoning),
                SimpleNamespace(type="response.reasoning_text.done", text=reasoning),
            ]
        )
    events.extend(
        [
            SimpleNamespace(type="response.output_text.delta", delta=text),
            SimpleNamespace(type="response.completed"),
        ]
    )
    return _FakeStream(events)


_SAMPLE_TAGS = TagInput(
    reviewed=("hatsune miku",),
    high=("1girl", "solo"),
    medium=("ribbon",),
    low=("blush",),
    removed=("glasses",),
)

_EXPECTED_TIERED_TAGS = (
    '<tags source="ai-detected" style="wd14" confidence="high">1girl, solo</tags>\n'
    '<tags source="ai-detected" style="wd14" confidence="medium">ribbon</tags>\n'
    '<tags source="ai-detected" style="wd14" confidence="low">blush</tags>\n'
    '<tags source="user-review" type="accepted">hatsune miku</tags>\n'
    '<tags source="user-review" type="rejected">glasses</tags>'
)


def test_handle_stream_silent_by_default_and_supports_async_handler(
    capsys: pytest.CaptureFixture[str],
) -> None:
    events = [
        SimpleNamespace(type="response.reasoning_text.delta", delta="思考"),
        SimpleNamespace(type="response.reasoning_text.done", text="思考"),
        SimpleNamespace(type="response.output_text.delta", delta="結果"),
        SimpleNamespace(type="response.completed"),
    ]
    output_text = asyncio.run(handle_stream(_FakeStream(events)))
    assert output_text == "結果"
    assert capsys.readouterr().out == ""

    received: list[StreamEvent] = []

    async def async_handler(event: StreamEvent) -> None:
        received.append(event)

    output_text2 = asyncio.run(
        handle_stream(_FakeStream(events), on_event=async_handler)
    )
    assert output_text2 == "結果"
    assert received == [
        StreamEvent("reasoning_delta", "思考"),
        StreamEvent("reasoning_done"),
        StreamEvent("output_delta", "結果"),
        StreamEvent("stream_end"),
    ]


def test_handle_stream_reasoning_text_and_output_incrementally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = [
        SimpleNamespace(type="response.created"),
        SimpleNamespace(type="response.reasoning_text.delta", delta="画像を"),
        SimpleNamespace(type="response.reasoning_text.delta", delta="確認中。"),
        SimpleNamespace(type="response.reasoning_text.done", text="画像を確認中。"),
        SimpleNamespace(type="response.output_text.delta", delta="こんにちは"),
        SimpleNamespace(type="response.output_text.delta", delta="！"),
        SimpleNamespace(type="response.output_text.done", text="こんにちは！"),
        SimpleNamespace(type="response.completed"),
    ]
    stream = _FakeStream(events)

    writes: list[tuple[str, bool]] = []

    def fake_print(
        *args: Any, end: str = "\n", flush: bool = False, **kwargs: Any
    ) -> None:
        text = " ".join(str(a) for a in args) + end
        writes.append((text, flush))

    monkeypatch.setattr("builtins.print", fake_print)

    output_text = asyncio.run(handle_stream(stream, on_event=ConsoleStreamHandler()))

    assert stream.closed
    assert output_text == "こんにちは！"
    assert all(flushed for _, flushed in writes)
    chunks = [text for text, _ in writes]
    assert (
        "".join(chunks) == "[reasoning]\n画像を確認中。\n\n[output]\nこんにちは！\n\n"
    )


def test_handle_stream_multiple_reasoning_summary_parts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    events = [
        SimpleNamespace(type="response.reasoning_summary_text.delta", delta="Step 1"),
        SimpleNamespace(type="response.reasoning_summary_text.done", text="Step 1"),
        SimpleNamespace(type="response.reasoning_summary_part.done"),
        SimpleNamespace(type="response.reasoning_summary_text.delta", delta="Step 2\n"),
        SimpleNamespace(type="response.reasoning_summary_part.done"),
        SimpleNamespace(type="response.output_text.delta", delta="Final caption"),
        SimpleNamespace(type="response.completed"),
    ]

    output_text = asyncio.run(
        handle_stream(_FakeStream(events), on_event=ConsoleStreamHandler())
    )

    assert output_text == "Final caption"
    captured = capsys.readouterr()
    assert captured.out == "[reasoning]\nStep 1\nStep 2\n\n[output]\nFinal caption\n\n"


def test_handle_stream_raises_on_stream_error() -> None:
    events = [SimpleNamespace(type="error", code="server_error", message="boom")]
    with pytest.raises(
        RuntimeError, match=r"OpenAI stream error \(server_error\): boom"
    ):
        asyncio.run(handle_stream(_FakeStream(events)))


def test_handle_stream_raises_on_response_failed() -> None:
    events = [
        SimpleNamespace(
            type="response.failed",
            response=SimpleNamespace(
                error=SimpleNamespace(code="rate_limit_exceeded", message="too fast")
            ),
        ),
    ]
    with pytest.raises(
        RuntimeError, match=r"Response failed \(rate_limit_exceeded\): too fast"
    ):
        asyncio.run(handle_stream(_FakeStream(events)))


def test_extract_tagged_text_variants() -> None:
    assert (
        extract_tagged_text(
            "前置きです。\n<caption-text>\n  窓辺で眠る茶トラ猫。 \n</caption-text>\n以上です。",
            mode="caption",
        )
        == "窓辺で眠る茶トラ猫。"
    )
    assert (
        extract_tagged_text(
            "<prompt-text>1girl, sunset beach, orange sky</prompt-text>",
            mode="prompt",
        )
        == "1girl, sunset beach, orange sky"
    )
    assert (
        extract_tagged_text(
            "<caption-text></caption-text> で囲んで出力します:\n<caption-text>本番のキャプション</caption-text>",
            mode="caption",
        )
        == "本番のキャプション"
    )
    assert (
        extract_tagged_text(
            "<prompt-text></prompt-text> 形式:\n<prompt-text>a cozy room, warm light",
            mode="prompt",
        )
        == "a cozy room, warm light"
    )
    assert extract_tagged_text("タグなしの出力", mode="caption") is None
    assert (
        extract_tagged_text("<caption-text>wrong mode</caption-text>", mode="prompt")
        is None
    )


def test_tag_input_normalization_priority_and_from_wd14() -> None:
    # Deduplicates within and across tiers with priority: reviewed/removed > high > medium > low
    tags = TagInput(
        reviewed=(" hatsune miku ", "hatsune miku", "blush"),
        high=("1girl", "hatsune miku", "glasses"),
        medium=("ribbon", "1girl"),
        low=("blush", "smile", "ribbon"),
        removed=("glasses", " "),
    )
    assert tags.reviewed == ("hatsune miku", "blush")
    assert tags.high == ("1girl",)
    assert tags.medium == ("ribbon",)
    assert tags.low == ("smile",)
    assert tags.removed == ("glasses",)
    assert not tags.is_empty

    assert TagInput().is_empty
    assert format_tags(None) is None
    assert format_tags(TagInput()) is None

    with pytest.raises(ValueError, match="both reviewed and removed"):
        TagInput(reviewed=("glasses",), removed=("GLASSES",))

    wd14 = TagResult(
        rating={"general": 0.99, "sensitive": 0.01},
        character={"hatsune miku": 0.92},
        general={
            "1girl": 0.95,
            "solo": 0.75,
            "ribbon": 0.50,
            "blush": 0.49,
            "glasses": 0.88,
        },
    )
    converted = TagInput.from_wd14(
        wd14,
        reviewed=("hatsune miku", "red hair streaks"),
        removed=("glasses",),
    )
    assert converted == TagInput(
        reviewed=("hatsune miku", "red hair streaks"),
        high=("general", "1girl", "solo"),
        medium=("ribbon",),
        low=("blush",),
        removed=("glasses",),
    )

    with pytest.raises(ValueError, match="high_threshold"):
        TagInput.from_wd14(wd14, high_threshold=0.4, medium_threshold=0.5)


def test_format_tags_tiered_and_flat() -> None:
    assert format_tags(_SAMPLE_TAGS, tag_format="tiered") == _EXPECTED_TIERED_TAGS
    assert format_tags(_SAMPLE_TAGS, tag_format="flat") == (
        '<tags source="ai-detected" style="wd14">1girl, solo, ribbon, blush</tags>\n'
        '<tags source="user-review" type="accepted">hatsune miku</tags>\n'
        '<tags source="user-review" type="rejected">glasses</tags>'
    )

    estimated_only = TagInput(high=("1girl",), medium=("ribbon",), low=("blush",))
    assert (
        format_tags(estimated_only, tag_format="flat")
        == '<tags source="ai-detected" style="wd14">1girl, ribbon, blush</tags>'
    )

    partial = TagInput(reviewed=("red mesh",), removed=("glasses",))
    assert format_tags(partial, tag_format="tiered") == (
        '<tags source="user-review" type="accepted">red mesh</tags>\n'
        '<tags source="user-review" type="rejected">glasses</tags>'
    )


def test_caption_image_without_tags_runs_image_only_and_is_silent(
    monkeypatch: pytest.MonkeyPatch,
    sample_image: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = _FakeClient(
        [_output_stream("<caption-text>画像のみの結果。</caption-text>")]
    )
    monkeypatch.setattr("slopmachine.image_tagger.vlm_caption.caption.AsyncOpenAI", lambda: client)

    result = asyncio.run(
        caption_image(
            sample_image,
            model="test-model",
            mode="caption",
            instruction="   ",
        )
    )

    assert result == "画像のみの結果。"
    assert capsys.readouterr().out == ""
    assert client.closed
    assert len(client.calls) == 1
    first_input = client.calls[0]["input"]
    assert [item["role"] for item in first_input] == ["developer", "user"]
    assert "<tags>" not in first_input[0]["content"][0]["text"]
    assert [part["type"] for part in first_input[1]["content"]] == ["input_image"]


def test_caption_image_with_5_tier_tags_and_handler(
    monkeypatch: pytest.MonkeyPatch,
    sample_image: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = _FakeClient(
        [
            _output_stream(
                "<caption-text>一発生成の結果。</caption-text>",
                reasoning="思考中",
            )
        ]
    )
    monkeypatch.setattr("slopmachine.image_tagger.vlm_caption.caption.AsyncOpenAI", lambda: client)

    result = asyncio.run(
        caption_image(
            sample_image,
            tags=_SAMPLE_TAGS,
            instruction="背景も詳しく書いてください。",
            model="test-model",
            mode="caption",
            on_event=ConsoleStreamHandler(show_phase_headers=True),
        )
    )

    assert result == "一発生成の結果。"
    assert len(client.calls) == 1
    assert client.calls[0]["reasoning"] is omit
    assert client.calls[0]["stream"] is True

    first_input = client.calls[0]["input"]
    dev_text = first_input[0]["content"][0]["text"]
    assert (
        dev_text
        == "画像を日本語で説明してください。説明は必ず <caption-text></caption-text> で囲んでください。"
    )

    # Order: tags -> image -> optional instruction
    user_content = first_input[1]["content"]
    assert [part["type"] for part in user_content] == [
        "input_text",
        "input_image",
        "input_text",
    ]
    assert user_content[0]["text"] == _EXPECTED_TIERED_TAGS
    assert user_content[2]["text"] == "背景も詳しく書いてください。"

    assert capsys.readouterr().out == (
        "=== [caption] ===\n"
        "[reasoning]\n"
        "思考中\n\n"
        "[output]\n"
        "<caption-text>一発生成の結果。</caption-text>\n\n"
    )


def test_revise_caption_with_5_tier_tags_and_instruction(
    monkeypatch: pytest.MonkeyPatch,
    sample_image: Path,
) -> None:
    client = _FakeClient(
        [
            _output_stream("<prompt-text>指示改稿済み。</prompt-text>"),
            _output_stream("<prompt-text>統合改稿済み。</prompt-text>"),
        ]
    )
    monkeypatch.setattr("slopmachine.image_tagger.vlm_caption.caption.AsyncOpenAI", lambda: client)

    # 1. Text instruction without tags: developer -> user(image) -> assistant(current) -> user(instruction)
    res1 = asyncio.run(
        revise_caption(
            sample_image,
            "長いプロンプト。",
            "1文に要約してください。",
            model="test-model",
            mode="prompt",
        )
    )
    assert res1 == "指示改稿済み。"
    turns1 = client.calls[0]["input"]
    assert [item["role"] for item in turns1] == [
        "developer",
        "user",
        "assistant",
        "user",
    ]
    assert [p["type"] for p in turns1[1]["content"]] == ["input_image"]
    assert turns1[2] == {
        "type": "message",
        "role": "assistant",
        "content": "<prompt-text>長いプロンプト。</prompt-text>",
    }
    assert turns1[3]["content"] == [
        {"type": "input_text", "text": "1文に要約してください。"}
    ]

    # 2. Both tags and text instruction: developer -> user(tags -> image) -> assistant(current) -> user(instruction)
    res2 = asyncio.run(
        revise_caption(
            sample_image,
            "元のプロンプト。",
            instruction="夕暮れの雰囲気にしてください。",
            tags=_SAMPLE_TAGS,
            model="test-model",
            mode="prompt",
        )
    )
    assert res2 == "統合改稿済み。"
    turns2 = client.calls[1]["input"]
    assert [item["role"] for item in turns2] == [
        "developer",
        "user",
        "assistant",
        "user",
    ]
    assert [p["type"] for p in turns2[1]["content"]] == ["input_text", "input_image"]
    assert turns2[1]["content"][0]["text"] == _EXPECTED_TIERED_TAGS
    assert turns2[2] == {
        "type": "message",
        "role": "assistant",
        "content": "<prompt-text>元のプロンプト。</prompt-text>",
    }
    assert turns2[3]["content"] == [
        {"type": "input_text", "text": "夕暮れの雰囲気にしてください。"}
    ]


def test_revise_caption_validation_errors(sample_image: Path) -> None:
    with pytest.raises(ValueError, match="current_text"):
        asyncio.run(revise_caption(sample_image, "   ", "修正"))

    with pytest.raises(ValueError, match="instruction"):
        asyncio.run(revise_caption(sample_image, "既存テキスト", "   "))

    with pytest.raises(ValueError, match="instruction"):
        asyncio.run(revise_caption(sample_image, "既存テキスト", "", tags=_SAMPLE_TAGS))


def test_caption_image_and_revise_accept_pil_image(
    monkeypatch: pytest.MonkeyPatch,
    sample_image: Path,
) -> None:
    pil_img = Image.new("RGB", (200, 100), color=(10, 20, 30))
    cmyk_img = Image.new("CMYK", (64, 32), color=(0, 50, 100, 0))
    client = _FakeClient(
        [
            _output_stream("<caption-text>PIL入力の結果。</caption-text>"),
            _output_stream("<caption-text>CMYK入力の結果。</caption-text>"),
            _output_stream("<caption-text>PIL改稿の結果。</caption-text>"),
            _output_stream("<caption-text>strパス入力の結果。</caption-text>"),
        ]
    )
    monkeypatch.setattr("slopmachine.image_tagger.vlm_caption.caption.AsyncOpenAI", lambda: client)

    res1 = asyncio.run(
        caption_image(pil_img, tags=_SAMPLE_TAGS, model="test-model", max_long_side=100)
    )
    assert res1 == "PIL入力の結果。"
    assert pil_img.size == (200, 100)

    data_url = client.calls[0]["input"][1]["content"][1]["image_url"]
    encoded_bytes = b64decode(data_url.split(",", 1)[1])
    with Image.open(BytesIO(encoded_bytes)) as sent_img:
        assert sent_img.size == (100, 50)

    res2 = asyncio.run(caption_image(cmyk_img, model="test-model"))
    assert res2 == "CMYK入力の結果。"

    res3 = asyncio.run(
        revise_caption(
            pil_img, "PIL入力の結果。", instruction="簡潔にして", model="test-model"
        )
    )
    assert res3 == "PIL改稿の結果。"

    res4 = asyncio.run(caption_image(str(sample_image), model="test-model"))
    assert res4 == "strパス入力の結果。"


def test_language_switching_english_and_validation(
    monkeypatch: pytest.MonkeyPatch,
    sample_image: Path,
) -> None:
    client = _FakeClient(
        [
            _output_stream("<caption-text>A girl standing by a window.</caption-text>"),
            _output_stream("<prompt-text>Revised English prompt.</prompt-text>"),
        ]
    )
    monkeypatch.setattr("slopmachine.image_tagger.vlm_caption.caption.AsyncOpenAI", lambda: client)

    cap_en = asyncio.run(
        caption_image(
            sample_image,
            tags=_SAMPLE_TAGS,
            model="test-model",
            mode="caption",
            language="en",
        )
    )
    assert cap_en == "A girl standing by a window."
    dev_en = client.calls[0]["input"][0]["content"][0]["text"]
    assert (
        dev_en
        == "Describe the image in English. Always wrap your description in <caption-text></caption-text>."
    )

    rev_en = asyncio.run(
        revise_caption(
            sample_image,
            "Old prompt.",
            tags=TagInput(reviewed=("sunset",), removed=("glasses",)),
            instruction="Make it more vivid.",
            model="test-model",
            mode="prompt",
            language="en",
        )
    )
    assert rev_en == "Revised English prompt."
    rev_turns = client.calls[1]["input"]
    assert "in English" in rev_turns[0]["content"][0]["text"]
    assert rev_turns[2] == {
        "type": "message",
        "role": "assistant",
        "content": "<prompt-text>Old prompt.</prompt-text>",
    }
    assert rev_turns[3]["content"] == [
        {"type": "input_text", "text": "Make it more vivid."}
    ]

    with pytest.raises(ValueError, match="Unknown language"):
        asyncio.run(caption_image(sample_image, language="fr"))  # type: ignore[arg-type]


def test_cli_5_tier_tags_auto_tag_and_revise(
    monkeypatch: pytest.MonkeyPatch,
    sample_image: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert parse_tag_args(["a, b", " c "]) == ["a", "b", "c"]

    recorded: dict[str, Any] = {}

    async def fake_caption(
        input_image: Path,
        *,
        tags: TagInput | None,
        instruction: str | None,
        model: str,
        mode: str,
        language: str,
        tag_format: str,
        on_event: Any,
    ) -> str:
        recorded["caption_tags"] = tags
        recorded["caption_instruction"] = instruction
        recorded["caption_language"] = language
        recorded["caption_on_event"] = on_event
        return "単発結果"

    monkeypatch.setattr("slopmachine.image_tagger.vlm_caption._cli.caption_image", fake_caption)

    # 5-tier manual tags + optional instruction without --auto-tag
    code = cli_main(
        [
            "--lang",
            "en",
            "--reviewed-tag",
            "hatsune miku",
            "--high-tag",
            "1girl, solo",
            "--medium-tag",
            "ribbon",
            "--low-tag",
            "blush",
            "--removed-tag",
            "glasses",
            "--instruction",
            "Focus on lighting.",
            str(sample_image),
        ]
    )
    assert code == 0
    assert recorded["caption_tags"] == _SAMPLE_TAGS
    assert recorded["caption_instruction"] == "Focus on lighting."
    assert recorded["caption_language"] == "en"
    assert isinstance(recorded["caption_on_event"], ConsoleStreamHandler)
    assert capsys.readouterr().out.strip() == "単発結果"

    # --auto-tag invokes WD14 helper and merges manual overrides
    monkeypatch.setattr(
        "slopmachine.image_tagger.vlm_caption._cli._predict_wd14_tag_input",
        lambda img, **kw: TagInput(
            reviewed=tuple(kw["reviewed"]),
            high=("1girl",),
            removed=tuple(kw["removed"]),
        ),
    )
    code_auto = cli_main(
        [
            "--auto-tag",
            "--reviewed-tag",
            "red mesh",
            "--removed-tag",
            "glasses",
            str(sample_image),
        ]
    )
    assert code_auto == 0
    assert recorded["caption_tags"] == TagInput(
        reviewed=("red mesh",), high=("1girl",), removed=("glasses",)
    )
    capsys.readouterr()

    # --current-text revision with 5-tier tags + required --instruction
    async def fake_revise(
        input_image: Path,
        current_text: str,
        instruction: str,
        *,
        tags: TagInput | None,
        tag_format: str,
        model: str,
        mode: str,
        language: str,
        on_event: Any,
    ) -> str:
        recorded["revise_tags"] = tags
        recorded["revise_instruction"] = instruction
        recorded["revise_language"] = language
        recorded["revise_on_event"] = on_event
        return "改稿結果"

    monkeypatch.setattr("slopmachine.image_tagger.vlm_caption._cli.revise_caption", fake_revise)

    code_rev = cli_main(
        [
            "--language",
            "en",
            "--current-text",
            "元の文章",
            "--reviewed-tag",
            "red mesh",
            "--removed-tag",
            "glasses",
            "--instruction",
            "語尾を丁寧にして",
            str(sample_image),
        ]
    )
    assert code_rev == 0
    assert recorded["revise_tags"] == TagInput(
        reviewed=("red mesh",), removed=("glasses",)
    )
    assert recorded["revise_instruction"] == "語尾を丁寧にして"
    assert recorded["revise_language"] == "en"
    assert isinstance(recorded["revise_on_event"], ConsoleStreamHandler)
    assert capsys.readouterr().out.strip() == "改稿結果"

    with pytest.raises(SystemExit):
        cli_main(
            [
                "--current-text",
                "元の文章",
                "--reviewed-tag",
                "red mesh",
                str(sample_image),
            ]
        )
