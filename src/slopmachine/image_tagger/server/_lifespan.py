from contextlib import asynccontextmanager
import asyncio
from logging import getLogger

from fastapi import FastAPI

from slopmachine.image_tagger.wd14_tagger import WD14Tagger

logger = getLogger("uvicorn." + __name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Preloading WD14 tagger model...")
    app.state.wd14_tagger = await asyncio.to_thread(WD14Tagger)
    logger.info("WD14 tagger model loaded.")
    yield
