from .._app import app
from fastapi import File, UploadFile, Form, Query
from PIL import Image
from typing import Literal
from slopmachine.image_tagger.vlm_caption import TagInput, revise_caption, StreamEvent
from pydantic import BaseModel
from logging import getLogger
from dataclasses import dataclass
from uuid import UUID
from ._ws import register_task, task_status
import asyncio

logger = getLogger("uvicorn." + __name__)


@dataclass
class RevisedCaptionResponse:
    caption: str


@dataclass
class RevisedPromptResponse:
    prompt: str


async def _revise_task(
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
    instruction: str,
    current: str,
):
    await task_status(task_id, {"status": "started"})

    def _event_handler(event: StreamEvent):
        if event.kind == "reasoning_delta":
            asyncio.create_task(task_status(task_id, {"reasoning": event.text}))
        if event.kind == "reasoning_done":
            asyncio.create_task(
                task_status(task_id, {"message": "Reasoning completed."})
            )

    result = await revise_caption(
        image,
        mode=mode,
        current_text=current,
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

    if mode == "caption":
        return RevisedCaptionResponse(caption=result)
    else:
        return RevisedPromptResponse(prompt=result)


class ReviseForm(BaseModel):
    current: str
    instruction: str
    reviewed_tags: str = ""
    high_confidence_tags: str = ""
    medium_confidence_tags: str = ""
    low_confidence_tags: str = ""
    removed_tags: str = ""


@app.post("/caption/revise/sync")
async def revise_sync(
    file: UploadFile = File(...),
    form: ReviseForm = Form(...),
    mode: Literal["caption", "prompt"] = Query("caption"),
    lang: Literal["en", "ja"] = Query("ja"),
) -> RevisedCaptionResponse | RevisedPromptResponse:
    return await _revise_task(
        None,
        image=Image.open(file.file),
        mode=mode,
        current=form.current,
        instruction=form.instruction,
        reviewed_tags=form.reviewed_tags,
        high_confidence_tags=form.high_confidence_tags,
        medium_confidence_tags=form.medium_confidence_tags,
        low_confidence_tags=form.low_confidence_tags,
        removed_tags=form.removed_tags,
        lang=lang,
    )


class ReviseTask(BaseModel):
    task_id: UUID


@app.post("/caption/revise")
async def revise(
    file: UploadFile = File(...),
    form: ReviseForm = Form(...),
    mode: Literal["caption", "prompt"] = Query("caption"),
    lang: Literal["en", "ja"] = Query("ja"),
    session_id: str = Form(...),
) -> ReviseTask:
    image = Image.open(file.file)

    def start_task(task_id: UUID):
        return asyncio.create_task(
            _revise_task(
                task_id,
                image=image,
                mode=mode,
                current=form.current,
                instruction=form.instruction,
                reviewed_tags=form.reviewed_tags,
                high_confidence_tags=form.high_confidence_tags,
                medium_confidence_tags=form.medium_confidence_tags,
                low_confidence_tags=form.low_confidence_tags,
                removed_tags=form.removed_tags,
                lang=lang,
            )
        )

    task_id = register_task(session_id, start_task)

    return ReviseTask(task_id=task_id)
