"""Command-line interface for WD14-tagger."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from slopmachine.image_tagger.wd14_tagger.tagger import (
    DEFAULT_MODEL,
    KNOWN_MODELS,
    WD14Tagger,
)

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
)


def collect_images(paths: Sequence[Path], *, recursive: bool = False) -> list[Path]:
    """Expand files and directories into a sorted list of image paths."""
    collected: list[Path] = []
    seen: set[Path] = set()

    for path in paths:
        if path.is_file():
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                collected.append(path)
        elif path.is_dir():
            iterator = path.rglob("*") if recursive else path.iterdir()
            for child in sorted(iterator):
                if child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS:
                    resolved = child.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        collected.append(child)
        else:
            raise FileNotFoundError(f"Path not found: {path}")

    return collected


def build_parser() -> argparse.ArgumentParser:
    aliases = ", ".join(KNOWN_MODELS.keys())
    parser = argparse.ArgumentParser(
        prog="wd14-tagger",
        description="Tag images using SmilingWolf WD14-tagger ONNX models.",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="Image file(s) or directory(ies) to tag.",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help=f"Hugging Face repo ID or alias ({aliases}). Default: {DEFAULT_MODEL}",
    )
    parser.add_argument(
        "-g",
        "--general-threshold",
        type=float,
        default=0.35,
        help="Confidence threshold for general tags (default: 0.35).",
    )
    parser.add_argument(
        "-c",
        "--character-threshold",
        type=float,
        default=0.85,
        help="Confidence threshold for character tags (default: 0.85).",
    )
    parser.add_argument(
        "--general-mcut",
        action="store_true",
        help="Use MCut dynamic thresholding for general tags.",
    )
    parser.add_argument(
        "--character-mcut",
        action="store_true",
        help="Use MCut dynamic thresholding for character tags.",
    )
    parser.add_argument(
        "--keep-underscores",
        action="store_true",
        help="Keep underscores in tag names instead of replacing them with spaces.",
    )
    parser.add_argument(
        "--include-character",
        action="store_true",
        help="Include character tags in text output and .txt caption files.",
    )
    parser.add_argument(
        "--include-rating",
        action="store_true",
        help="Include top rating tag in text output and .txt caption files.",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Recursively search directories for images.",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text).",
    )
    parser.add_argument(
        "--save-txt",
        action="store_true",
        help="Save comma-separated tags to a .txt file next to each image.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        images = collect_images(args.paths, recursive=args.recursive)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not images:
        print("No images found.", file=sys.stderr)
        return 1

    tagger = WD14Tagger(
        model=args.model,
        replace_underscore=not args.keep_underscores,
    )

    json_results: dict[str, dict[str, dict[str, float]]] = {}

    for image_path in images:
        result = tagger.predict(
            image_path,
            general_threshold=args.general_threshold,
            character_threshold=args.character_threshold,
            general_mcut=args.general_mcut,
            character_mcut=args.character_mcut,
        )
        tag_str = result.to_tag_string(
            include_character=args.include_character,
            include_rating=args.include_rating,
        )

        if args.save_txt:
            txt_path = image_path.with_suffix(".txt")
            txt_path.write_text(tag_str, encoding="utf-8")

        if args.format == "json":
            json_results[str(image_path)] = result.to_dict()
        else:
            if len(images) > 1:
                print(f"{image_path}: {tag_str}")
            else:
                print(tag_str)

    if args.format == "json":
        print(json.dumps(json_results, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
