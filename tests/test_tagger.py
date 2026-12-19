"""Unit tests for wd14_tagger."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from slopmachine.image_tagger.wd14_tagger.cli import collect_images, main
from slopmachine.image_tagger.wd14_tagger.tagger import (
    DEFAULT_MODEL,
    TagResult,
    WD14Tagger,
    load_labels,
    mcut_threshold,
    prepare_image,
    resolve_model_repo,
)


@dataclass
class _FakeNodeArg:
    name: str
    shape: list[int | str]


class _FakeSession:
    def __init__(self, probs: list[float], target_size: int = 448) -> None:
        self._probs = np.asarray([probs], dtype=np.float32)
        self._target_size = target_size
        self.last_input: np.ndarray | None = None

    def get_inputs(self) -> list[_FakeNodeArg]:
        return [
            _FakeNodeArg(
                name="input_1", shape=[1, self._target_size, self._target_size, 3]
            )
        ]

    def get_outputs(self) -> list[_FakeNodeArg]:
        return [_FakeNodeArg(name="predictions", shape=[1, self._probs.shape[1]])]

    def run(
        self, output_names: list[str], feed: dict[str, np.ndarray]
    ) -> list[np.ndarray]:
        self.last_input = feed["input_1"]
        return [self._probs]


@pytest.fixture
def sample_tags_csv(tmp_path: Path) -> Path:
    csv_file = tmp_path / "selected_tags.csv"
    csv_file.write_text(
        "\n".join(
            [
                "tag_id,name,category,count",
                "1,general,9,1000",
                "2,sensitive,9,500",
                "3,questionable,9,100",
                "4,explicit,9,50",
                "5,1girl,0,5000",
                "6,long_hair,0,4000",
                "7,^_^,0,300",
                "8,blue_eyes,0,2000",
                "9,hatsune_miku,4,1500",
                "10,hakurei_reimu,4,1200",
            ]
        ),
        encoding="utf-8",
    )
    return csv_file


def test_prepare_image_rgb_to_bgr_and_range() -> None:
    # Pure red (R=255, G=10, B=20) should become BGR (20, 10, 255) in float32 [0..255].
    img = Image.new("RGB", (64, 64), color=(255, 10, 20))
    arr = prepare_image(img, target_size=64)

    assert arr.shape == (1, 64, 64, 3)
    assert arr.dtype == np.float32
    assert arr.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(arr[0, 32, 32], [20.0, 10.0, 255.0])


def test_prepare_image_rgba_composited_on_white() -> None:
    # Fully transparent image should composite to white (255, 255, 255).
    img = Image.new("RGBA", (32, 32), color=(0, 0, 0, 0))
    arr = prepare_image(img, target_size=32)

    np.testing.assert_allclose(arr[0, 16, 16], [255.0, 255.0, 255.0])


def test_prepare_image_pads_nonsquare_with_white() -> None:
    # Wide 100x50 black image -> padded to 100x100 with white top/bottom bars.
    img = Image.new("RGB", (100, 50), color=(0, 0, 0))
    arr = prepare_image(img, target_size=100)

    assert arr.shape == (1, 100, 100, 3)
    # Top row should be white padding; center should be black.
    np.testing.assert_allclose(arr[0, 0, 50], [255.0, 255.0, 255.0])
    np.testing.assert_allclose(arr[0, 50, 50], [0.0, 0.0, 0.0])


def test_load_labels_replaces_underscores_except_kaomoji(sample_tags_csv: Path) -> None:
    names, ratings, generals, characters = load_labels(
        sample_tags_csv, replace_underscore=True
    )

    assert ratings == [0, 1, 2, 3]
    assert generals == [4, 5, 6, 7]
    assert characters == [8, 9]
    assert names[5] == "long hair"
    assert names[6] == "^_^"
    assert names[8] == "hatsune miku"


def test_load_labels_keeps_underscores_when_disabled(sample_tags_csv: Path) -> None:
    names, _, _, _ = load_labels(sample_tags_csv, replace_underscore=False)
    assert names[5] == "long_hair"
    assert names[8] == "hatsune_miku"


def test_mcut_threshold() -> None:
    probs = np.array([0.95, 0.90, 0.85, 0.10, 0.05], dtype=np.float32)
    assert mcut_threshold(probs) == pytest.approx((0.85 + 0.10) / 2.0)


def test_resolve_model_repo() -> None:
    assert resolve_model_repo("swinv2-v3") == DEFAULT_MODEL
    assert (
        resolve_model_repo("eva02-large-v3") == "SmilingWolf/wd-eva02-large-tagger-v3"
    )
    assert resolve_model_repo("custom/my-tagger") == "custom/my-tagger"


def test_tagger_predict_filters_and_sorts(
    sample_tags_csv: Path, tmp_path: Path
) -> None:
    probs = [
        0.92,  # general (rating)
        0.05,  # sensitive
        0.02,  # questionable
        0.01,  # explicit
        0.98,  # 1girl
        0.65,  # long hair
        0.40,  # ^_^
        0.20,  # blue eyes (below 0.35)
        0.91,  # hatsune miku
        0.50,  # hakurei reimu (below 0.85)
    ]
    session = _FakeSession(probs, target_size=64)
    tagger = WD14Tagger.from_session(session, sample_tags_csv)

    img_path = tmp_path / "sample.png"
    Image.new("RGB", (80, 60), color=(10, 20, 30)).save(img_path)

    result = tagger.predict(img_path, general_threshold=0.35, character_threshold=0.85)

    assert isinstance(result, TagResult)
    assert session.last_input is not None
    assert session.last_input.shape == (1, 64, 64, 3)

    assert list(result.rating.keys()) == [
        "general",
        "sensitive",
        "questionable",
        "explicit",
    ]
    assert list(result.general.keys()) == ["1girl", "long hair", "^_^"]
    assert list(result.character.keys()) == ["hatsune miku"]
    assert result.tag_string == "1girl, long hair, ^_^"
    assert (
        result.to_tag_string(include_character=True, include_rating=True)
        == "general, hatsune miku, 1girl, long hair, ^_^"
    )


def test_collect_images(tmp_path: Path) -> None:
    sub = tmp_path / "sub"
    sub.mkdir()
    img1 = tmp_path / "a.png"
    img2 = sub / "b.jpg"
    txt = tmp_path / "notes.txt"
    Image.new("RGB", (10, 10)).save(img1)
    Image.new("RGB", (10, 10)).save(img2)
    txt.write_text("ignore", encoding="utf-8")

    assert collect_images([tmp_path], recursive=False) == [img1]
    assert collect_images([tmp_path], recursive=True) == [img1, img2]


def test_cli_json_and_save_txt(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    sample_tags_csv: Path,
    tmp_path: Path,
) -> None:
    probs = [0.9, 0.05, 0.03, 0.02, 0.95, 0.70, 0.10, 0.05, 0.88, 0.10]
    fake_tagger = WD14Tagger.from_session(
        _FakeSession(probs, target_size=32), sample_tags_csv
    )

    monkeypatch.setattr(
        "slopmachine.image_tagger.wd14_tagger.cli.WD14Tagger",
        lambda **kwargs: fake_tagger,
    )

    img_path = tmp_path / "test.png"
    Image.new("RGB", (32, 32), color=(255, 255, 255)).save(img_path)

    exit_code = main(
        [str(img_path), "--format", "json", "--save-txt", "--include-character"]
    )
    assert exit_code == 0

    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert str(img_path) in parsed
    assert list(parsed[str(img_path)]["general"].keys()) == ["1girl", "long hair"]
    assert list(parsed[str(img_path)]["character"].keys()) == ["hatsune miku"]

    txt_file = tmp_path / "test.txt"
    assert txt_file.read_text(encoding="utf-8") == "hatsune miku, 1girl, long hair"
