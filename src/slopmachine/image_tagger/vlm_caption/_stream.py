from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import inspect
from typing import Any, Literal

StreamEventKind = Literal[
    "phase",
    "reasoning_delta",
    "reasoning_done",
    "output_delta",
    "refusal_delta",
    "stream_end",
    "error",
]


@dataclass(frozen=True, slots=True)
class StreamEvent:
    """Intermediate streaming or lifecycle event emitted during caption generation."""

    kind: StreamEventKind
    text: str = ""


ProgressHandler = Callable[[StreamEvent], Any]


async def emit_event(
    handler: ProgressHandler | None,
    event: StreamEvent,
) -> None:
    """Invoke a sync or async progress handler if provided."""
    if handler is None:
        return
    result = handler(event)
    if inspect.isawaitable(result):
        await result


async def handle_stream(
    stream: Any,
    *,
    on_event: ProgressHandler | None = None,
) -> str:
    """Consume an OpenAI Responses stream, emitting intermediate events to ``on_event``."""
    output_chunks: list[str] = []

    async with stream:
        async for event in stream:
            event_type = event.type

            if event_type in (
                "response.reasoning_text.delta",
                "response.reasoning_summary_text.delta",
            ):
                delta = event.delta
                if delta:
                    await emit_event(on_event, StreamEvent("reasoning_delta", delta))

            elif event_type in (
                "response.reasoning_text.done",
                "response.reasoning_summary_text.done",
                "response.reasoning_summary_part.done",
            ):
                await emit_event(on_event, StreamEvent("reasoning_done"))

            elif event_type == "response.output_text.delta":
                delta = event.delta
                if delta:
                    output_chunks.append(delta)
                    await emit_event(on_event, StreamEvent("output_delta", delta))

            elif event_type == "response.refusal.delta":
                delta = event.delta
                if delta:
                    await emit_event(on_event, StreamEvent("refusal_delta", delta))

            elif event_type == "response.output_text.done":
                if not output_chunks and getattr(event, "text", ""):
                    output_chunks.append(event.text)

            elif event_type == "error":
                code = f" ({event.code})" if event.code else ""
                message = f"OpenAI stream error{code}: {event.message}"
                await emit_event(on_event, StreamEvent("error", message))
                raise RuntimeError(message)

            elif event_type == "response.failed":
                err = event.response.error
                if err is not None:
                    message = f"Response failed ({err.code}): {err.message}"
                else:
                    message = "Response failed."
                await emit_event(on_event, StreamEvent("error", message))
                raise RuntimeError(message)

    await emit_event(on_event, StreamEvent("stream_end"))
    return "".join(output_chunks)
