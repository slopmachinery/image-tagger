from __future__ import annotations

from base64 import b64encode
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
import os
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Literal

from openai import AsyncOpenAI, omit
from openai.types.shared_params import Reasoning
from PIL import Image

from ._stream import ProgressHandler, StreamEvent, emit_event, handle_stream

if TYPE_CHECKING:
    from slopmachine.image_tagger.wd14_tagger import TagResult

DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "gpt-4.1-mini")

ImageInput = str | Path | Image.Image
Language = Literal["ja", "en"]
Mode = Literal["caption", "prompt"]
TagFormat = Literal["tiered", "flat"]

LANGUAGES: tuple[Language, ...] = ("ja", "en")
TAG_FORMATS: tuple[TagFormat, ...] = ("tiered", "flat")

DEFAULT_HIGH_CONFIDENCE_THRESHOLD = 0.75
DEFAULT_MEDIUM_CONFIDENCE_THRESHOLD = 0.50

MODE_TAGS: dict[Mode, str] = {
    "caption": "caption-text",
    "prompt": "prompt-text",
}

_BASE_DEVELOPER_PROMPTS: dict[Language, dict[Mode, str]] = {
    "ja": {
        "caption": (
            "画像を日本語で説明してください。"
            "説明は必ず <caption-text></caption-text> で囲んでください。"
        ),
        "prompt": (
            "画像を生成するためのプロンプトを日本語で作成してください。"
            "タグ列挙をせず、ナラティブな文章として記述してください。"
            "プロンプトは必ず <prompt-text></prompt-text> で囲んでください。"
        ),
    },
    "en": {
        "caption": (
            "Describe the image in English. "
            "Always wrap your description in <caption-text></caption-text>."
        ),
        "prompt": (
            "Write an image-generation prompt for this image in English. "
            "Do not list tags; write it as a natural narrative description. "
            "Always wrap the prompt in <prompt-text></prompt-text>."
        ),
    },
}


def _normalize_tags(tags: Sequence[str] | None) -> tuple[str, ...]:
    if not tags:
        return ()
    seen: set[str] = set()
    normalized: list[str] = []
    for raw in tags:
        cleaned = raw.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            normalized.append(cleaned)
    return tuple(normalized)


def _dedupe_excluding(
    tags: Sequence[str],
    excluded: set[str],
) -> tuple[str, ...]:
    result: list[str] = []
    for tag in tags:
        key = tag.lower()
        if key not in excluded:
            excluded.add(key)
            result.append(tag)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class TagInput:
    """User-supplied tags categorized into 5 optional review/confidence tiers.

    Priority when deduplicating across tiers:
    ``reviewed`` and ``removed`` are explicit user decisions (overlapping between
    the two raises ``ValueError``), and both take precedence over estimated tiers
    (``high`` > ``medium`` > ``low``).
    """

    reviewed: tuple[str, ...] = ()
    high: tuple[str, ...] = ()
    medium: tuple[str, ...] = ()
    low: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        reviewed = _normalize_tags(self.reviewed)
        removed = _normalize_tags(self.removed)
        overlap = {t.lower() for t in reviewed} & {t.lower() for t in removed}
        if overlap:
            joined = ", ".join(sorted(overlap))
            raise ValueError(
                f"Tags cannot appear in both reviewed and removed: {joined}"
            )

        occupied = {t.lower() for t in reviewed} | {t.lower() for t in removed}
        high = _dedupe_excluding(_normalize_tags(self.high), occupied)
        medium = _dedupe_excluding(_normalize_tags(self.medium), occupied)
        low = _dedupe_excluding(_normalize_tags(self.low), occupied)

        object.__setattr__(self, "reviewed", reviewed)
        object.__setattr__(self, "high", high)
        object.__setattr__(self, "medium", medium)
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "removed", removed)

    @property
    def is_empty(self) -> bool:
        return not (
            self.reviewed or self.high or self.medium or self.low or self.removed
        )

    @classmethod
    def from_wd14(
        cls,
        result: TagResult,
        *,
        reviewed: Sequence[str] = (),
        high: Sequence[str] = (),
        medium: Sequence[str] = (),
        low: Sequence[str] = (),
        removed: Sequence[str] = (),
        include_character: bool = True,
        include_rating: bool = True,
        high_threshold: float = DEFAULT_HIGH_CONFIDENCE_THRESHOLD,
        medium_threshold: float = DEFAULT_MEDIUM_CONFIDENCE_THRESHOLD,
    ) -> TagInput:
        """Build a ``TagInput`` from a ``wd14_tagger.TagResult``."""
        if high_threshold < medium_threshold:
            raise ValueError("high_threshold must be >= medium_threshold")

        high_list: list[str] = list(high)
        medium_list: list[str] = list(medium)
        low_list: list[str] = list(low)

        def bucket(tag: str, score: float) -> None:
            if score >= high_threshold:
                high_list.append(tag)
            elif score >= medium_threshold:
                medium_list.append(tag)
            else:
                low_list.append(tag)

        if include_rating and result.rating:
            top_rating, top_score = next(iter(result.rating.items()))
            bucket(top_rating, top_score)
        if include_character:
            for tag, score in result.character.items():
                bucket(tag, score)
        for tag, score in result.general.items():
            bucket(tag, score)

        return cls(
            reviewed=tuple(reviewed),
            high=tuple(high_list),
            medium=tuple(medium_list),
            low=tuple(low_list),
            removed=tuple(removed),
        )


def extract_tagged_text(text: str, mode: Mode = "caption") -> str | None:
    """Extract content inside <caption-text> or <prompt-text> tags for the given mode."""
    tag = MODE_TAGS[mode]
    closed_pattern = re.compile(
        rf"<{re.escape(tag)}(?:\s[^>]*)?>(.*?)</{re.escape(tag)}\s*>",
        re.DOTALL | re.IGNORECASE,
    )
    matches = [m.strip() for m in closed_pattern.findall(text)]
    non_empty = [m for m in matches if m]
    if non_empty:
        return non_empty[-1]

    remaining = closed_pattern.sub("", text)
    open_matches = list(
        re.finditer(
            rf"<{re.escape(tag)}(?:\s[^>]*)?>",
            remaining,
            re.IGNORECASE,
        )
    )
    if open_matches:
        tail = remaining[open_matches[-1].end() :].strip()
        if tail:
            return tail

    return None


def _validate_language(language: str) -> Language:
    if language not in LANGUAGES:
        valid = ", ".join(LANGUAGES)
        raise ValueError(f"Unknown language {language!r}. Expected one of: {valid}")
    return language  # type: ignore[return-value]


def _validate_tag_format(tag_format: str) -> TagFormat:
    if tag_format not in TAG_FORMATS:
        valid = ", ".join(TAG_FORMATS)
        raise ValueError(f"Unknown tag_format {tag_format!r}. Expected one of: {valid}")
    return tag_format  # type: ignore[return-value]


def format_tags(
    tags: TagInput | None,
    *,
    tag_format: TagFormat = "tiered",
) -> str | None:
    """Format a ``TagInput`` as per-category ``<tags ...>`` lines without a root element."""
    validated_format = _validate_tag_format(tag_format)
    if tags is None or tags.is_empty:
        return None

    lines: list[str] = []
    if validated_format == "flat":
        estimated = [*tags.high, *tags.medium, *tags.low]
        if estimated:
            lines.append(
                f'<tags source="ai-detected" style="wd14">{", ".join(estimated)}</tags>'
            )
    else:
        if tags.high:
            lines.append(
                f'<tags source="ai-detected" style="wd14" confidence="high">'
                f'{", ".join(tags.high)}</tags>'
            )
        if tags.medium:
            lines.append(
                f'<tags source="ai-detected" style="wd14" confidence="medium">'
                f'{", ".join(tags.medium)}</tags>'
            )
        if tags.low:
            lines.append(
                f'<tags source="ai-detected" style="wd14" confidence="low">'
                f'{", ".join(tags.low)}</tags>'
            )

    if tags.reviewed:
        lines.append(
            f'<tags source="user-review" type="accepted">{", ".join(tags.reviewed)}</tags>'
        )
    if tags.removed:
        lines.append(
            f'<tags source="user-review" type="rejected">{", ".join(tags.removed)}</tags>'
        )

    return "\n".join(lines)


_PNG_MODES: frozenset[str] = frozenset({"1", "L", "LA", "P", "RGB", "RGBA"})


def _encode_pil_image_png(img: Image.Image, max_long_side: int) -> bytes:
    target = img
    if max_long_side > 0:
        width, height = target.size
        long_side = max(width, height)
        if long_side > max_long_side:
            scale = max_long_side / long_side
            new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
            target = target.resize(new_size, Image.LANCZOS)
    if target.mode not in _PNG_MODES:
        target = target.convert("RGB")
    with BytesIO() as buffer:
        target.save(buffer, format="PNG")
        return buffer.getvalue()


def _prepare_image_bytes(input_image: ImageInput, max_long_side: int) -> bytes:
    if isinstance(input_image, Image.Image):
        return _encode_pil_image_png(input_image, max_long_side=max_long_side)

    if max_long_side > 0:
        with Image.open(input_image) as img:
            width, height = img.size
            if max(width, height) > max_long_side:
                return _encode_pil_image_png(img, max_long_side=max_long_side)

    with open(input_image, "rb") as f:
        return f.read()


def _image_input_item(image_data: bytes) -> dict[str, Any]:
    return {
        "type": "input_image",
        "image_url": f"data:image/png;base64,{b64encode(image_data).decode()}",
        "detail": "auto",
    }


def _developer_message(text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "role": "developer",
        "content": [
            {
                "type": "input_text",
                "text": text,
            }
        ],
    }


def _user_message(
    image_data: bytes | None = None,
    *,
    tags_block: str | None = None,
    instruction: str | None = None,
) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    if tags_block is not None:
        content.append(
            {
                "type": "input_text",
                "text": tags_block,
            }
        )
    if image_data is not None:
        content.append(_image_input_item(image_data))
    if instruction is not None:
        content.append(
            {
                "type": "input_text",
                "text": instruction,
            }
        )
    return {
        "type": "message",
        "role": "user",
        "content": content,
    }


def _assistant_message(
    output_text: str, extracted: str | None, mode: Mode
) -> dict[str, Any]:
    tag = MODE_TAGS[mode]
    assistant_text = (
        f"<{tag}>{extracted}</{tag}>" if extracted is not None else output_text
    )
    return {
        "type": "message",
        "role": "assistant",
        "content": assistant_text,
    }


async def _call_model(
    client: AsyncOpenAI,
    turns: list[dict[str, Any]],
    *,
    model: str,
    reasoning: Reasoning | None,
    on_event: ProgressHandler | None = None,
) -> str:
    stream = await client.responses.create(
        model=model,
        input=turns,
        reasoning=reasoning if reasoning is not None else omit,
        stream=True,
    )
    return await handle_stream(stream, on_event=on_event)


async def caption_image(
    input_image: ImageInput,
    *,
    tags: TagInput | None = None,
    instruction: str | None = None,
    model: str = DEFAULT_MODEL,
    reasoning: Reasoning | None = None,
    mode: Mode = "caption",
    language: Language = "ja",
    tag_format: TagFormat = "tiered",
    max_long_side: int = 1024,
    on_event: ProgressHandler | None = None,
) -> str | None:
    """Generate a caption or prompt for ``input_image`` using optional 5-tier ``tags``.

    Does not run automatic tag estimation; when ``tags`` is omitted or empty,
    the VLM generates from the image alone. If ``instruction`` is given, the
    user message order is ``tags -> image -> instruction``.
    """
    validated_language = _validate_language(language)
    validated_tag_format = _validate_tag_format(tag_format)
    tags_block = format_tags(tags, tag_format=validated_tag_format)
    cleaned_instruction = instruction.strip() if instruction is not None else None
    if cleaned_instruction == "":
        cleaned_instruction = None
    image_data = _prepare_image_bytes(input_image, max_long_side=max_long_side)

    turns = [
        _developer_message(_BASE_DEVELOPER_PROMPTS[validated_language][mode]),
        _user_message(
            image_data,
            tags_block=tags_block,
            instruction=cleaned_instruction,
        ),
    ]

    await emit_event(on_event, StreamEvent("phase", f"[{mode}]"))
    async with AsyncOpenAI() as client:
        output_text = await _call_model(
            client, turns, model=model, reasoning=reasoning, on_event=on_event
        )
        return extract_tagged_text(output_text, mode=mode)


async def revise_caption(
    input_image: ImageInput,
    current_text: str,
    instruction: str,
    *,
    tags: TagInput | None = None,
    tag_format: TagFormat = "tiered",
    model: str = DEFAULT_MODEL,
    reasoning: Reasoning | None = None,
    mode: Mode = "caption",
    language: Language = "ja",
    max_long_side: int = 1024,
    on_event: ProgressHandler | None = None,
) -> str | None:
    """Statelessly revise an existing caption/prompt in a fresh VLM session.

    Connects ``current_text`` directly as the assistant output following
    ``developer -> user(tags -> image)``, then appends the user's required
    follow-up ``instruction``.
    """
    cleaned_current = current_text.strip()
    if not cleaned_current:
        raise ValueError("current_text must not be empty")

    cleaned_instruction = instruction.strip()
    if not cleaned_instruction:
        raise ValueError("instruction must not be empty")

    validated_language = _validate_language(language)
    validated_tag_format = _validate_tag_format(tag_format)
    tags_block = format_tags(tags, tag_format=validated_tag_format)
    image_data = _prepare_image_bytes(input_image, max_long_side=max_long_side)

    turns = [
        _developer_message(_BASE_DEVELOPER_PROMPTS[validated_language][mode]),
        _user_message(image_data, tags_block=tags_block),
        _assistant_message(cleaned_current, cleaned_current, mode=mode),
        _user_message(instruction=cleaned_instruction),
    ]

    await emit_event(on_event, StreamEvent("phase", "[revise]"))
    async with AsyncOpenAI() as client:
        output_text = await _call_model(
            client, turns, model=model, reasoning=reasoning, on_event=on_event
        )
        return extract_tagged_text(output_text, mode=mode)
