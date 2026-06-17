"""Servico de visao miope local da Yuna.

A visao miope roda em alta frequencia, sem VLM local e sem chamadas cloud. Ela
captura a tela, extrai sinais baratos, resume texto visivel e informa mudancas
para o estado visual compacto.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from yuna.services.vision.activity_classifier import ActivityResult, classify_activity
from yuna.services.vision.activity_modes import apply_activity_mode
from yuna.services.vision.local_ocr import LocalOCR
from yuna.services.vision.screen_capture import CaptureResult, ScreenCapture, hash_distance, save_png
from yuna.services.vision.window_utils import get_active_process_name, get_active_window_title


@dataclass(frozen=True)
class MyopicResult:
    """Resultado de um ciclo da visao miope."""

    image: Image.Image
    width: int
    height: int
    backend: str
    frame_hash: str
    perceptual_hash: str
    change_score: float
    activity: ActivityResult
    active_app: str
    window_title: str
    summary: str
    important_text: list[str]
    recent_changes: list[str]


class MyopicVisionService:
    """Executa percepcao visual local, barata e frequente."""

    def __init__(
        self,
        *,
        capture: ScreenCapture,
        ocr: LocalOCR,
        latest_screenshot_path: Path,
        ocr_enabled: bool,
        ocr_interval_seconds: float,
        max_text_items: int,
        min_change_score: float,
        max_summary_chars: int,
    ) -> None:
        self._capture = capture
        self._ocr = ocr
        self._latest_screenshot_path = latest_screenshot_path
        self._ocr_enabled = ocr_enabled
        self._ocr_interval_seconds = ocr_interval_seconds
        self._max_text_items = max_text_items
        self._min_change_score = min_change_score
        self._max_summary_chars = max_summary_chars
        self._last_ocr_at = 0.0
        self._last_text_items: list[str] = []
        self._last_perceptual_hash = ""
        self._last_window_title = ""

    def observe(self) -> MyopicResult:
        """Executa um ciclo miope completo e retorna contexto compacto."""
        captured = self._capture.capture()
        frame_hash = hashlib.sha256(captured.png_bytes).hexdigest()
        change_score = self._change_score(captured.perceptual_hash)
        save_png(self._latest_screenshot_path, captured.png_bytes)

        window_title = get_active_window_title()
        active_app = get_active_process_name() or infer_active_app(window_title)
        previous_text_items = list(self._last_text_items)
        text_items = self._maybe_ocr(captured)
        visible_text = "\n".join(text_items)
        activity = classify_activity(
            window_title=window_title,
            visible_text=visible_text,
            active_process=active_app,
        )
        recent_changes = self._build_recent_changes(
            window_title=window_title,
            text_items=text_items,
            previous_text_items=previous_text_items,
            change_score=change_score,
        )
        mode_result = apply_activity_mode(
            activity=activity.activity,
            window_title=window_title,
            text_items=text_items,
            recent_changes=recent_changes,
            change_score=change_score,
            max_summary_chars=self._max_summary_chars,
            max_text_items=self._max_text_items,
        )
        self._last_window_title = window_title

        return MyopicResult(
            image=captured.image,
            width=captured.width,
            height=captured.height,
            backend=captured.backend,
            frame_hash=frame_hash,
            perceptual_hash=captured.perceptual_hash,
            change_score=change_score,
            activity=activity,
            active_app=active_app,
            window_title=window_title,
            summary=mode_result.summary,
            important_text=mode_result.important_text,
            recent_changes=mode_result.recent_changes,
        )

    def _change_score(self, perceptual_hash: str) -> float:
        if not self._last_perceptual_hash:
            self._last_perceptual_hash = perceptual_hash
            return 1.0
        distance = hash_distance(self._last_perceptual_hash, perceptual_hash)
        self._last_perceptual_hash = perceptual_hash
        return min(distance / 64.0, 1.0)

    def _maybe_ocr(self, captured: CaptureResult) -> list[str]:
        if not self._ocr_enabled:
            return []
        now = time.time()
        if now - self._last_ocr_at < self._ocr_interval_seconds:
            return list(self._last_text_items)
        self._last_ocr_at = now
        text_items = self._ocr.extract_text(captured.image)
        if text_items:
            self._last_text_items = text_items
        return list(self._last_text_items)

    def _build_recent_changes(
        self,
        *,
        window_title: str,
        text_items: list[str],
        previous_text_items: list[str],
        change_score: float,
    ) -> list[str]:
        changes: list[str] = []
        if change_score >= self._min_change_score:
            changes.append("a tela mudou desde a ultima captura")
        if window_title and window_title != self._last_window_title:
            changes.append(f"janela ativa: {window_title}")
        if text_items != previous_text_items and text_items:
            changes.append("texto visivel mudou")
        return changes[:4]

def infer_active_app(window_title: str) -> str:
    """Extrai um nome de app aproximado a partir do titulo da janela."""
    title = window_title.strip()
    if not title:
        return ""
    separators = (" - ", " | ", " — ")
    for separator in separators:
        if separator in title:
            candidate = title.rsplit(separator, 1)[-1].strip()
            if candidate:
                return candidate[:80]
    return title[:80]
