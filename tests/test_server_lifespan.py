"""Unit tests for server lifespan WD14 model preloading."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from PIL import Image

from slopmachine.image_tagger.server import _lifespan
from slopmachine.image_tagger.server._app import app
from slopmachine.image_tagger.server._endpoints import _tagger
from slopmachine.image_tagger.wd14_tagger.tagger import TagResult


def test_lifespan_preloads_wd14_tagger(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_tagger = object()
    calls = 0

    def fake_factory() -> object:
        nonlocal calls
        calls += 1
        return fake_tagger

    monkeypatch.setattr(_lifespan, "WD14Tagger", fake_factory)

    test_app = FastAPI()

    async def run() -> None:
        async with _lifespan.lifespan(test_app):
            assert test_app.state.wd14_tagger is fake_tagger

    asyncio.run(run())
    assert calls == 1


def test_tag_image_reuses_preloaded_tagger(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeTagger:
        def __init__(self) -> None:
            self.predict_calls = 0

        def predict(
            self,
            image: Image.Image,
            *,
            general_threshold: float,
            character_threshold: float,
        ) -> TagResult:
            self.predict_calls += 1
            return TagResult(
                rating={"general": 0.99},
                general={"1girl": 0.9, "solo": 0.6, "blue_eyes": 0.4},
                character={},
            )

    fake_tagger = _FakeTagger()
    monkeypatch.setattr(app, "state", SimpleNamespace(wd14_tagger=fake_tagger))

    def fail_if_called() -> None:
        raise AssertionError("WD14Tagger should not be instantiated when preloaded")

    monkeypatch.setattr(_tagger, "WD14Tagger", fail_if_called)

    img = Image.new("RGB", (64, 64), color=(255, 255, 255))
    result = asyncio.run(_tagger._tag_image(img, threshold=0.35, character_threshold=1.0))

    assert fake_tagger.predict_calls == 1
    assert "1girl" in result.tags["high_confidence"]
    assert "solo" in result.tags["medium_confidence"]
    assert "blue_eyes" in result.tags["low_confidence"]
