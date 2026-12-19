from .._app import app
from fastapi import File, UploadFile, Query, Form
from PIL import Image
import asyncio
from slopmachine.image_tagger.wd14_tagger import WD14Tagger
from dataclasses import dataclass
from typing import Literal


@dataclass
class TagResult:
    tags: dict[
        Literal["high_confidence", "medium_confidence", "low_confidence"], list[str]
    ]
    tag_confidence: dict[str, float]


async def _tag_image(
    image: Image.Image, threshold: float = 0.35, character_threshold: float = 1.0
):
    shrink = 1024 / max(image.size)
    if shrink < 1:
        new_size = (int(image.size[0] * shrink), int(image.size[1] * shrink))
        image = image.resize(new_size)
    tagger = getattr(app.state, "wd14_tagger", None)
    if tagger is None:
        tagger = await asyncio.to_thread(WD14Tagger)
        app.state.wd14_tagger = tagger
    tags = await asyncio.to_thread(
        tagger.predict,
        image,
        general_threshold=threshold,
        character_threshold=character_threshold,
    )
    tags_all = {
        **tags.character,
        **tags.general,
        **{
            tag: conf
            for tag, conf in tags.rating.items()
            if conf >= max(tags.rating.values())
        },
    }

    tags_all = dict(sorted(tags_all.items(), key=lambda x: x[1], reverse=True))
    high_confidence_tags_list = [tag for tag, conf in tags_all.items() if conf >= 0.8]
    medium_confidence_tags_list = [
        tag for tag, conf in tags_all.items() if 0.5 <= conf < 0.8
    ]
    low_confidence_tags_list = [tag for tag, conf in tags_all.items() if conf < 0.5]
    return TagResult(
        tags={
            "high_confidence": high_confidence_tags_list,
            "medium_confidence": medium_confidence_tags_list,
            "low_confidence": low_confidence_tags_list,
        },
        tag_confidence=tags_all,
    )


@dataclass
class TaggerResponse:
    tags: dict[
        Literal["high_confidence", "medium_confidence", "low_confidence"], list[str]
    ]
    tag_confidence: dict[str, float] | None


@app.post("/tagger")
async def tagger_endpoint(
    file: UploadFile = File(...),
    confidence: bool = Query(False),
    threshold: float = Form(0.35),
    character_threshold: float = Form(1.0),
) -> TaggerResponse:
    image = Image.open(file.file)
    tags = await _tag_image(
        image, threshold=threshold, character_threshold=character_threshold
    )
    if confidence:
        return TaggerResponse(
            tags=tags.tags,
            tag_confidence=tags.tag_confidence,
        )
    else:
        return TaggerResponse(
            tags=tags.tags,
            tag_confidence=None,
        )
