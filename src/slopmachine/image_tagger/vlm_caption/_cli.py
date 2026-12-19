from __future__ import annotations

from argparse import ArgumentParser
import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from ._stream import StreamEvent
from .caption import (
    DEFAULT_MODEL,
    LANGUAGES,
    TAG_FORMATS,
    TagInput,
    caption_image,
    revise_caption,
)

_Section = Literal["reasoning", "output"]


class ConsoleStreamHandler:
    """CLI handler that incrementally prints intermediate stream events to stdout."""

    def __init__(self, *, show_phase_headers: bool = False) -> None:
        self.show_phase_headers = show_phase_headers
        self._section: _Section | None = None
        self._saw_reasoning = False
        self._pending_reasoning_newline = False
        self._trailing_newlines = 0
        self._wrote_anything = False
        self._wrote_in_stream = False

    def _write_chunk(self, text: str) -> None:
        if not text:
            return
        print(text, end="", flush=True)
        self._wrote_anything = True
        if text.endswith("\n"):
            stripped = text.rstrip("\n")
            added = len(text) - len(stripped)
            self._trailing_newlines = (
                (self._trailing_newlines + added) if not stripped else added
            )
        else:
            self._trailing_newlines = 0

    def _ensure_newlines(self, count: int) -> None:
        if self._trailing_newlines < count:
            self._write_chunk("\n" * (count - self._trailing_newlines))

    def _reset_stream_state(self) -> None:
        self._section = None
        self._saw_reasoning = False
        self._pending_reasoning_newline = False
        self._wrote_in_stream = False

    def __call__(self, event: StreamEvent) -> None:
        kind = event.kind

        if kind == "phase":
            self._reset_stream_state()
            if self.show_phase_headers and event.text:
                if self._wrote_anything:
                    self._ensure_newlines(2)
                self._write_chunk(f"=== {event.text} ===\n")

        elif kind == "reasoning_delta":
            if not event.text:
                return
            if self._section != "reasoning":
                if self._wrote_in_stream:
                    self._ensure_newlines(2)
                self._write_chunk("[reasoning]\n")
                self._section = "reasoning"
                self._saw_reasoning = True
                self._pending_reasoning_newline = False
            elif self._pending_reasoning_newline:
                self._ensure_newlines(1)
                self._pending_reasoning_newline = False
            self._write_chunk(event.text)
            self._wrote_in_stream = True

        elif kind == "reasoning_done":
            if self._section == "reasoning":
                self._pending_reasoning_newline = True

        elif kind in ("output_delta", "refusal_delta"):
            if not event.text:
                return
            if self._section != "output":
                if self._saw_reasoning:
                    self._ensure_newlines(2)
                    self._write_chunk("[output]\n")
                self._section = "output"
            self._write_chunk(event.text)
            self._wrote_in_stream = True

        elif kind == "stream_end":
            self._ensure_newlines(2)
            self._reset_stream_state()

        elif kind == "error":
            if self._wrote_anything:
                self._ensure_newlines(1)
            self._reset_stream_state()


def parse_tag_args(values: Sequence[str] | None) -> list[str]:
    if not values:
        return []
    result: list[str] = []
    for raw in values:
        for part in raw.split(","):
            cleaned = part.strip()
            if cleaned:
                result.append(cleaned)
    return result


def _predict_wd14_tag_input(
    input_image: Path,
    *,
    reviewed: Sequence[str],
    high: Sequence[str],
    medium: Sequence[str],
    low: Sequence[str],
    removed: Sequence[str],
) -> TagInput:
    from slopmachine.image_tagger.wd14_tagger import WD14Tagger

    tagger = WD14Tagger()
    result = tagger.predict(input_image)
    return TagInput.from_wd14(
        result,
        reviewed=reviewed,
        high=high,
        medium=medium,
        low=low,
        removed=removed,
    )


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description="VLM Caption CLI")
    parser.add_argument("input_image", type=Path, help="Input image file")
    parser.add_argument(
        "--model", help="Model to use for captioning", default=DEFAULT_MODEL
    )
    parser.add_argument(
        "--mode",
        help="Mode for captioning",
        choices=["caption", "prompt"],
        default="caption",
    )
    parser.add_argument(
        "--language",
        "--lang",
        dest="language",
        help="Output language (ja or en)",
        choices=list(LANGUAGES),
        default="ja",
    )
    parser.add_argument(
        "--tag-format",
        help="Tag formatting sent to VLM",
        choices=list(TAG_FORMATS),
        default="tiered",
    )
    parser.add_argument(
        "--auto-tag",
        action="store_true",
        help="Run WD14-tagger to populate high/medium/low tags automatically",
    )
    parser.add_argument(
        "--reviewed-tag",
        action="append",
        default=None,
        help="User-reviewed confirmed tag(s) (repeatable or comma-separated)",
    )
    parser.add_argument(
        "--high-tag",
        action="append",
        default=None,
        help="High-confidence tag(s) (repeatable or comma-separated)",
    )
    parser.add_argument(
        "--medium-tag",
        action="append",
        default=None,
        help="Medium-confidence tag(s) (repeatable or comma-separated)",
    )
    parser.add_argument(
        "--low-tag",
        action="append",
        default=None,
        help="Low-confidence tag(s) (repeatable or comma-separated)",
    )
    parser.add_argument(
        "--removed-tag",
        action="append",
        default=None,
        help="Negative tag(s) removed by user review (repeatable or comma-separated)",
    )
    parser.add_argument(
        "--current-text",
        default=None,
        help="Existing caption/prompt text to revise in a fresh session",
    )
    parser.add_argument(
        "--instruction",
        default=None,
        help="Optional instruction for captioning, or required instruction when --current-text is set",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    reviewed = parse_tag_args(args.reviewed_tag)
    high = parse_tag_args(args.high_tag)
    medium = parse_tag_args(args.medium_tag)
    low = parse_tag_args(args.low_tag)
    removed = parse_tag_args(args.removed_tag)

    try:
        if args.auto_tag:
            tags: TagInput | None = _predict_wd14_tag_input(
                args.input_image,
                reviewed=reviewed,
                high=high,
                medium=medium,
                low=low,
                removed=removed,
            )
        else:
            built = TagInput(
                reviewed=tuple(reviewed),
                high=tuple(high),
                medium=tuple(medium),
                low=tuple(low),
                removed=tuple(removed),
            )
            tags = None if built.is_empty else built
    except ValueError as err:
        parser.error(str(err))

    handler = ConsoleStreamHandler()

    if args.current_text is not None:
        if not (args.instruction or "").strip():
            parser.error("--current-text requires a non-empty --instruction")
        try:
            revised = asyncio.run(
                revise_caption(
                    args.input_image,
                    args.current_text,
                    args.instruction,
                    tags=tags,
                    tag_format=args.tag_format,
                    model=args.model,
                    mode=args.mode,
                    language=args.language,
                    on_event=handler,
                )
            )
        except ValueError as err:
            parser.error(str(err))
        print(revised)
        return 0

    try:
        extracted = asyncio.run(
            caption_image(
                args.input_image,
                tags=tags,
                instruction=args.instruction,
                model=args.model,
                mode=args.mode,
                language=args.language,
                tag_format=args.tag_format,
                on_event=handler,
            )
        )
    except ValueError as err:
        parser.error(str(err))
    print(extracted)
    return 0
