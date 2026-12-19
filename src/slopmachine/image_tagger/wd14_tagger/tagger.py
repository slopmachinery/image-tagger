"""Core WD14-tagger implementation backed by ONNX Runtime."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image

DEFAULT_MODEL = "SmilingWolf/wd-swinv2-tagger-v3"

KNOWN_MODELS: dict[str, str] = {
    "swinv2-v3": "SmilingWolf/wd-swinv2-tagger-v3",
    "vit-v3": "SmilingWolf/wd-vit-tagger-v3",
    "vit-large-v3": "SmilingWolf/wd-vit-large-tagger-v3",
    "convnext-v3": "SmilingWolf/wd-convnext-tagger-v3",
    "eva02-large-v3": "SmilingWolf/wd-eva02-large-tagger-v3",
    "swinv2-v2": "SmilingWolf/wd-v1-4-swinv2-tagger-v2",
    "convnext-v2": "SmilingWolf/wd-v1-4-convnext-tagger-v2",
    "convnextv2-v2": "SmilingWolf/wd-v1-4-convnextv2-tagger-v2",
    "vit-v2": "SmilingWolf/wd-v1-4-vit-tagger-v2",
    "moat-v2": "SmilingWolf/wd-v1-4-moat-tagger-v2",
}

MODEL_FILENAME = "model.onnx"
LABEL_FILENAME = "selected_tags.csv"

# Kaomoji tags that should preserve underscores (matching SmilingWolf's official script).
KAOMOJIS: frozenset[str] = frozenset(
    {
        "0_0",
        "(o)_(o)",
        "+_+",
        "+_-",
        "._.",
        "<o>_<o>",
        "<|>_<|>",
        "=_=",
        ">_<",
        "3_3",
        "6_9",
        ">_o",
        "@_@",
        "^_^",
        "o_o",
        "u_u",
        "x_x",
        "|_|",
        "||_||",
    }
)


@dataclass(frozen=True, slots=True)
class TagResult:
    """Prediction result from WD14-tagger."""

    rating: dict[str, float]
    general: dict[str, float]
    character: dict[str, float]

    def to_tag_string(
        self,
        *,
        include_character: bool = False,
        include_rating: bool = False,
        separator: str = ", ",
    ) -> str:
        """Format predicted tags as a separated string."""
        tags: list[str] = []
        if include_rating and self.rating:
            top_rating = next(iter(self.rating))
            tags.append(top_rating)
        if include_character:
            tags.extend(self.character.keys())
        tags.extend(self.general.keys())
        return separator.join(tags)

    @property
    def tag_string(self) -> str:
        """Comma-separated general tags."""
        return self.to_tag_string()

    def to_dict(self) -> dict[str, dict[str, float]]:
        """Convert result to a plain JSON-serializable dictionary."""
        return {
            "rating": dict(self.rating),
            "general": dict(self.general),
            "character": dict(self.character),
        }


def resolve_model_repo(model: str) -> str:
    """Resolve a short alias (e.g. 'swinv2-v3') or pass through a Hugging Face repo ID."""
    return KNOWN_MODELS.get(model, model)


def mcut_threshold(probs: np.ndarray) -> float:
    """Maximum Cut Thresholding (MCut) for multi-label classification."""
    if probs.size == 0:
        return 0.0
    if probs.size == 1:
        return float(probs[0])
    sorted_probs = probs[probs.argsort()[::-1]]
    diffs = sorted_probs[:-1] - sorted_probs[1:]
    t = int(diffs.argmax())
    return float((sorted_probs[t] + sorted_probs[t + 1]) / 2.0)


def load_labels(
    csv_path: str | Path,
    *,
    replace_underscore: bool = True,
) -> tuple[list[str], list[int], list[int], list[int]]:
    """Load tag names and category index lists from selected_tags.csv."""
    tag_names: list[str] = []
    rating_indexes: list[int] = []
    general_indexes: list[int] = []
    character_indexes: list[int] = []

    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            raw_name = row["name"]
            if replace_underscore and raw_name not in KAOMOJIS:
                name = raw_name.replace("_", " ")
            else:
                name = raw_name
            tag_names.append(name)

            category = int(row["category"])
            if category == 9:
                rating_indexes.append(idx)
            elif category == 0:
                general_indexes.append(idx)
            elif category == 4:
                character_indexes.append(idx)

    return tag_names, rating_indexes, general_indexes, character_indexes


def prepare_image(image: Image.Image, target_size: int) -> np.ndarray:
    """Preprocess a PIL Image for WD14 ONNX inference.

    Follows SmilingWolf's official preprocessing:
    1. Alpha-composite onto a white background and convert to RGB.
    2. Pad to a square canvas with white background.
    3. Resize to (target_size, target_size) with bicubic resampling.
    4. Convert to float32 BGR in [0, 255] with NHWC shape (1, H, W, 3).
    """
    rgba = image.convert("RGBA")
    canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    canvas.alpha_composite(rgba)
    rgb = canvas.convert("RGB")

    width, height = rgb.size
    max_dim = max(width, height)
    if width != height:
        padded = Image.new("RGB", (max_dim, max_dim), (255, 255, 255))
        pad_left = (max_dim - width) // 2
        pad_top = (max_dim - height) // 2
        padded.paste(rgb, (pad_left, pad_top))
        rgb = padded

    if max_dim != target_size:
        rgb = rgb.resize((target_size, target_size), Image.Resampling.BICUBIC)

    # RGB -> BGR, keep 0..255 range as float32, NHWC layout.
    image_array = np.asarray(rgb, dtype=np.float32)[:, :, ::-1]
    image_array = np.expand_dims(image_array, axis=0)
    return np.ascontiguousarray(image_array)


class WD14Tagger:
    """WD14 image tagger powered by ONNX Runtime (CPU by default)."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        model_path: str | Path | None = None,
        tags_path: str | Path | None = None,
        providers: Sequence[str] | None = None,
        replace_underscore: bool = True,
        cache_dir: str | Path | None = None,
        hf_token: str | None = None,
    ) -> None:
        self.model_repo = resolve_model_repo(model)
        self.replace_underscore = replace_underscore

        if model_path is None:
            resolved_model_path = Path(
                hf_hub_download(
                    repo_id=self.model_repo,
                    filename=MODEL_FILENAME,
                    cache_dir=cache_dir,
                    token=hf_token,
                )
            )
        else:
            resolved_model_path = Path(model_path)

        if tags_path is None:
            resolved_tags_path = Path(
                hf_hub_download(
                    repo_id=self.model_repo,
                    filename=LABEL_FILENAME,
                    cache_dir=cache_dir,
                    token=hf_token,
                )
            )
        else:
            resolved_tags_path = Path(tags_path)

        self.model_path = resolved_model_path
        self.tags_path = resolved_tags_path

        selected_providers = list(providers) if providers is not None else ["CPUExecutionProvider"]
        self._session = ort.InferenceSession(str(self.model_path), providers=selected_providers)

        model_input = self._session.get_inputs()[0]
        self._input_name: str = model_input.name
        self._output_name: str = self._session.get_outputs()[0].name
        self.target_size: int = int(model_input.shape[1])

        (
            self._tag_names,
            self._rating_indexes,
            self._general_indexes,
            self._character_indexes,
        ) = load_labels(self.tags_path, replace_underscore=replace_underscore)

    @classmethod
    def from_session(
        cls,
        session: Any,
        tags_path: str | Path,
        *,
        replace_underscore: bool = True,
        model_repo: str = DEFAULT_MODEL,
    ) -> WD14Tagger:
        """Create a WD14Tagger from an existing ONNX InferenceSession (useful for testing/custom sessions)."""
        instance = cls.__new__(cls)
        instance.model_repo = model_repo
        instance.replace_underscore = replace_underscore
        instance.model_path = Path()
        instance.tags_path = Path(tags_path)
        instance._session = session

        model_input = session.get_inputs()[0]
        instance._input_name = model_input.name
        instance._output_name = session.get_outputs()[0].name
        instance.target_size = int(model_input.shape[1])

        (
            instance._tag_names,
            instance._rating_indexes,
            instance._general_indexes,
            instance._character_indexes,
        ) = load_labels(tags_path, replace_underscore=replace_underscore)
        return instance

    def predict(
        self,
        image: str | Path | Image.Image,
        *,
        general_threshold: float = 0.35,
        character_threshold: float = 0.85,
        general_mcut: bool = False,
        character_mcut: bool = False,
    ) -> TagResult:
        """Predict tags for a single image (file path or PIL Image)."""
        if isinstance(image, Image.Image):
            input_tensor = prepare_image(image, self.target_size)
        else:
            with Image.open(image) as img:
                input_tensor = prepare_image(img, self.target_size)

        preds = self._session.run([self._output_name], {self._input_name: input_tensor})[0][0]
        probs = np.asarray(preds, dtype=np.float32)

        rating = self._extract_tags(probs, self._rating_indexes, threshold=None)

        if general_mcut and self._general_indexes:
            gen_probs = probs[self._general_indexes]
            eff_general_threshold = mcut_threshold(gen_probs)
        else:
            eff_general_threshold = general_threshold

        if character_mcut and self._character_indexes:
            char_probs = probs[self._character_indexes]
            eff_character_threshold = max(0.15, mcut_threshold(char_probs))
        else:
            eff_character_threshold = character_threshold

        general = self._extract_tags(probs, self._general_indexes, threshold=eff_general_threshold)
        character = self._extract_tags(
            probs, self._character_indexes, threshold=eff_character_threshold
        )

        return TagResult(rating=rating, general=general, character=character)

    def _extract_tags(
        self,
        probs: np.ndarray,
        indexes: list[int],
        *,
        threshold: float | None,
    ) -> dict[str, float]:
        pairs: list[tuple[str, float]] = []
        for idx in indexes:
            score = float(probs[idx])
            if threshold is None or score >= threshold:
                pairs.append((self._tag_names[idx], score))
        pairs.sort(key=lambda item: item[1], reverse=True)
        return dict(pairs)


@lru_cache(maxsize=4)
def _get_cached_tagger(model: str, replace_underscore: bool) -> WD14Tagger:
    return WD14Tagger(model=model, replace_underscore=replace_underscore)


def tag_image(
    image: str | Path | Image.Image,
    *,
    model: str = DEFAULT_MODEL,
    general_threshold: float = 0.35,
    character_threshold: float = 0.85,
    general_mcut: bool = False,
    character_mcut: bool = False,
    replace_underscore: bool = True,
) -> TagResult:
    """Convenience function to tag an image with a cached WD14Tagger instance."""
    tagger = _get_cached_tagger(resolve_model_repo(model), replace_underscore)
    return tagger.predict(
        image,
        general_threshold=general_threshold,
        character_threshold=character_threshold,
        general_mcut=general_mcut,
        character_mcut=character_mcut,
    )
