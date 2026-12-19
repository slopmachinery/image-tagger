from .._app import app
from fastapi import File, UploadFile, Form, Query
from PIL import Image
from typing import Literal
from slopmachine.image_tagger.vlm_caption import caption_image, TagInput, StreamEvent
from pydantic import BaseModel, Field
from ._tagger import _tag_image
from logging import getLogger
from dataclasses import dataclass
from uuid import UUID
import asyncio
from ._ws import register_task, task_status

logger = getLogger("uvicorn." + __name__)


class CaptionForm(BaseModel):
    reviewed_tags: str = ""
    high_confidence_tags: str = ""
    medium_confidence_tags: str = ""
    low_confidence_tags: str = ""
    removed_tags: str = ""
    instruction: str = ""
    auto_tagging: bool = Field(default=False)


@dataclass
class CaptionResponseTags:
    high_confidence: list[str]
    medium_confidence: list[str]
    low_confidence: list[str]


@dataclass
class CaptionResponse:
    caption: str
    tags: CaptionResponseTags | None


@dataclass
class PromptResponse:
    prompt: str
    tags: CaptionResponseTags | None


@app.post("/caption/sync")
async def caption_sync(
    file: UploadFile = File(...),
    form: CaptionForm = Form(...),
    mode: Literal["caption", "prompt"] = Query("caption"),
    lang: Literal["en", "ja"] = Query("ja"),
) -> CaptionResponse | PromptResponse:
    return await _caption_task(
        None,
        image=Image.open(file.file),
        mode=mode,
        lang=lang,
        reviewed_tags=form.reviewed_tags,
        high_confidence_tags=form.high_confidence_tags,
        medium_confidence_tags=form.medium_confidence_tags,
        low_confidence_tags=form.low_confidence_tags,
        removed_tags=form.removed_tags,
        instruction=form.instruction or None,
        auto_tagging=form.auto_tagging,
    )


async def _caption_task(
    task_id: UUID | None,
    *,
    image: Image.Image,
    mode: Literal["caption", "prompt"],
    lang: Literal["en", "ja"],
    reviewed_tags: str,
    high_confidence_tags: str,
    medium_confidence_tags: str,
    low_confidence_tags: str,
    removed_tags: str,
    instruction: str | None,
    auto_tagging: bool,
):
    tags_response = None

    if auto_tagging:
        await task_status(task_id, {"message": "Starting auto-tagging..."})
        if high_confidence_tags or medium_confidence_tags or low_confidence_tags:
            raise ValueError(
                "Cannot provide high, medium, or low confidence tags when auto_tagging is enabled."
            )

        tags = await _tag_image(image)

        high_confidence_tags = ", ".join(tags.tags["high_confidence"])
        medium_confidence_tags = ", ".join(tags.tags["medium_confidence"])
        low_confidence_tags = ", ".join(tags.tags["low_confidence"])
        tags_response = CaptionResponseTags(
            high_confidence=tags.tags["high_confidence"],
            medium_confidence=tags.tags["medium_confidence"],
            low_confidence=tags.tags["low_confidence"],
        )
        await task_status(task_id, {"message": "Auto-tagging completed."})

    await task_status(task_id, {"message": "Starting captioning or prompting..."})

    def _event_handler(event: StreamEvent):
        if event.kind == "reasoning_delta":
            asyncio.create_task(task_status(task_id, {"reasoning": event.text}))
        if event.kind == "reasoning_done":
            asyncio.create_task(
                task_status(task_id, {"message": "Reasoning completed."})
            )

    result = await caption_image(
        image,
        mode=mode,
        language=lang,
        tags=TagInput(
            reviewed=tuple(t.strip() for t in reviewed_tags.split(",") if t.strip()),
            high=tuple(t.strip() for t in high_confidence_tags.split(",") if t.strip()),
            medium=tuple(
                t.strip() for t in medium_confidence_tags.split(",") if t.strip()
            ),
            low=tuple(t.strip() for t in low_confidence_tags.split(",") if t.strip()),
            removed=tuple(t.strip() for t in removed_tags.split(",") if t.strip()),
        ),
        instruction=instruction,
        on_event=_event_handler,
    )
    if result is None:
        raise ValueError("Captioning or prompting failed.")

    await task_status(task_id, {"message": "Captioning or prompting completed."})

    if mode == "caption":
        return CaptionResponse(caption=result, tags=tags_response)
    else:
        return PromptResponse(prompt=result, tags=tags_response)


class CaptionTask(BaseModel):
    task_id: UUID


@app.post("/caption")
async def caption(
    file: UploadFile = File(...),
    form: CaptionForm = Form(...),
    mode: Literal["caption", "prompt"] = Query("caption"),
    lang: Literal["en", "ja"] = Query("ja"),
    session_id: str = Form(...),
) -> CaptionTask:
    image = Image.open(file.file)

    def start_task(task_id: UUID):
        return asyncio.create_task(
            _caption_task(
                task_id,
                image=image,
                mode=mode,
                lang=lang,
                reviewed_tags=form.reviewed_tags,
                high_confidence_tags=form.high_confidence_tags,
                medium_confidence_tags=form.medium_confidence_tags,
                low_confidence_tags=form.low_confidence_tags,
                removed_tags=form.removed_tags,
                instruction=form.instruction or None,
                auto_tagging=form.auto_tagging,
            )
        )

    task_id = register_task(session_id, start_task)

    return CaptionTask(task_id=task_id)
