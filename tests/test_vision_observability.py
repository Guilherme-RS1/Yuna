from __future__ import annotations

from PIL import Image

import yuna.observability.bus as obs
from yuna.services.vision.eagle_budget import EagleBudget
from yuna.services.vision.eagle_client import EagleClientError, EagleResult
from yuna.services.vision.eagle_vision import EagleVisionService
from yuna.services.vision.local_ocr import LocalOCR


class _FakeSuccessClient:
    provider = "gemini"

    def analyze_frames(self, frames: list[Image.Image], *, activity: str, jpeg_quality: int) -> EagleResult:
        return EagleResult(provider=self.provider, summary=f"{activity}:{len(frames)}:{jpeg_quality}", confidence=0.8, raw={})


class _FakeFailClient:
    provider = "groq"

    def __init__(self, message: str) -> None:
        self._message = message

    def analyze_frames(self, frames: list[Image.Image], *, activity: str, jpeg_quality: int) -> EagleResult:
        raise EagleClientError(self._message)


def test_eagle_emits_provider_used_after_success(monkeypatch, tmp_path) -> None:
    events: list[tuple[str, dict]] = []
    monkeypatch.setattr("yuna.services.vision.eagle_vision.emit", lambda event, source, data=None: events.append((event, data or {})))
    results: list[EagleResult] = []
    service = EagleVisionService(
        enabled=True,
        clients=[_FakeSuccessClient()],
        budget=EagleBudget(path=tmp_path / "budget.json", daily_budget=10, min_interval_seconds=0),
        jpeg_quality=77,
        mosaic_frames=3,
        source="test",
    )

    for color in ("red", "green", "blue"):
        service.remember_frame(Image.new("RGB", (8, 8), color))
    service.maybe_start(activity="game", change_score=1.0, on_result=results.append)
    assert service._thread is not None
    service._thread.join(timeout=3)

    assert results and results[0].provider == "gemini"
    provider_events = [data for event, data in events if event == obs.VISION_EAGLE_PROVIDER_USED]
    assert provider_events
    assert provider_events[0]["provider"] == "gemini"
    assert provider_events[0]["frames"] == 3


def test_eagle_emits_block_reason_when_budget_denies(monkeypatch, tmp_path) -> None:
    events: list[tuple[str, dict]] = []
    monkeypatch.setattr("yuna.services.vision.eagle_vision.emit", lambda event, source, data=None: events.append((event, data or {})))
    service = EagleVisionService(
        enabled=True,
        clients=[_FakeSuccessClient()],
        budget=EagleBudget(path=tmp_path / "budget.json", daily_budget=0, min_interval_seconds=0),
        jpeg_quality=80,
        mosaic_frames=1,
        source="test",
    )
    service.remember_frame(Image.new("RGB", (8, 8), "white"))

    service.maybe_start(activity="desktop", change_score=1.0, on_result=lambda result: None)

    skipped = [data for event, data in events if event == obs.VISION_EAGLE_SKIPPED]
    assert skipped
    assert "budget diario esgotado" in skipped[0]["reason"]
    assert skipped[0]["activity"] == "desktop"


def test_eagle_emits_rate_limit_and_exhausted_fallbacks(monkeypatch, tmp_path) -> None:
    events: list[tuple[str, dict]] = []
    monkeypatch.setattr("yuna.services.vision.eagle_vision.emit", lambda event, source, data=None: events.append((event, data or {})))
    service = EagleVisionService(
        enabled=True,
        clients=[_FakeFailClient("rate limit 429")],
        budget=EagleBudget(path=tmp_path / "budget.json", daily_budget=10, min_interval_seconds=0),
        jpeg_quality=80,
        mosaic_frames=1,
        source="test",
    )
    service.remember_frame(Image.new("RGB", (8, 8), "white"))

    service.maybe_start(activity="video", change_score=1.0, on_result=lambda result: None)
    assert service._thread is not None
    service._thread.join(timeout=3)

    assert any(event == obs.VISION_PROVIDER_RATE_LIMITED for event, _ in events)
    assert any(data.get("reason") == "todos os providers falharam" for event, data in events if event == obs.VISION_EAGLE_SKIPPED)


def test_local_ocr_emits_started_ok_and_error(monkeypatch) -> None:
    events: list[tuple[str, dict]] = []
    monkeypatch.setattr(obs, "emit", lambda event, source, data=None: events.append((event, data or {})))

    class GoodEngine:
        def ocr(self, image, cls=False):
            return [[[[[0, 0], [1, 1]], ("Hello", 0.9)]]]

    ocr = LocalOCR(max_items=3)
    ocr._engine = GoodEngine()
    assert ocr.extract_text(Image.new("RGB", (8, 8), "white")) == ["Hello"]
    assert any(event == obs.VISION_OCR_STARTED for event, _ in events)
    assert any(event == obs.VISION_OCR_OK and data["items"] == 1 for event, data in events)

    class BadEngine:
        def ocr(self, image, cls=False):
            raise RuntimeError("ocr broke")

    ocr._engine = BadEngine()
    assert ocr.extract_text(Image.new("RGB", (8, 8), "white")) == []
    assert any(event == obs.VISION_OCR_ERROR and data["error"] == "ocr broke" for event, data in events)
