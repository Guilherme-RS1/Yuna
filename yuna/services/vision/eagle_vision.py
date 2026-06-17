"""Orquestracao da visao de aguia cloud."""

from __future__ import annotations

import threading
import logging
from collections import deque
from collections.abc import Callable

from PIL import Image

from yuna.observability.bus import (
    VISION_EAGLE_PROVIDER_USED,
    VISION_EAGLE_REQUESTED,
    VISION_EAGLE_SKIPPED,
    VISION_PROVIDER_RATE_LIMITED,
    emit,
)
from yuna.services.vision.eagle_budget import EagleBudget
from yuna.services.vision.eagle_client import EagleClient, EagleClientError, EagleResult


EagleResultHandler = Callable[[EagleResult], None]


class EagleVisionService:
    """Agenda e executa analise cloud sem bloquear o daemon principal."""

    def __init__(
        self,
        *,
        enabled: bool,
        clients: list[EagleClient],
        budget: EagleBudget,
        jpeg_quality: int,
        mosaic_frames: int,
        source: str,
    ) -> None:
        self._enabled = enabled
        self._clients = clients
        self._budget = budget
        self._jpeg_quality = jpeg_quality
        self._source = source
        self._frame_buffer: deque[Image.Image] = deque(maxlen=max(1, mosaic_frames))
        self._thread: threading.Thread | None = None
        self._requested = False
        self._runtime_disabled = False
        self._logger = logging.getLogger("yuna.vision")

    def request(self) -> None:
        """Forca uma tentativa de aguia no proximo ciclo permitido."""
        self._requested = True

    def remember_frame(self, image: Image.Image) -> None:
        """Armazena uma copia curta do historico visual recente."""
        self._frame_buffer.append(image.copy())

    def maybe_start(
        self,
        *,
        activity: str,
        change_score: float,
        on_result: EagleResultHandler,
    ) -> None:
        """Agenda uma chamada cloud se budget, cooldown e estado permitirem."""
        if not self._enabled:
            emit(
                VISION_EAGLE_SKIPPED,
                self._source,
                {"reason": "aguia desativada por config", "activity": activity},
            )
            return
        if self._runtime_disabled:
            emit(
                VISION_EAGLE_SKIPPED,
                self._source,
                {"reason": "aguia desativada em runtime", "activity": activity},
            )
            return
        if self._thread is not None and self._thread.is_alive():
            emit(
                VISION_EAGLE_SKIPPED,
                self._source,
                {"reason": "chamada de aguia ainda em andamento", "activity": activity},
            )
            return

        forced = self._requested
        can_call, reason = self._budget.can_call(
            activity=activity,
            change_score=1.0 if forced else change_score,
            forced=forced,
        )
        if not can_call:
            payload = {
                "reason": reason,
                "activity": activity,
                "change_score": change_score,
                "forced": forced,
            }
            emit(VISION_EAGLE_SKIPPED, self._source, payload)
            self._logger.debug("[VISION] aguia bloqueada: %s", payload)
            self._requested = False
            return

        frames = [frame.copy() for frame in self._frame_buffer]
        if not frames:
            emit(
                VISION_EAGLE_SKIPPED,
                self._source,
                {"reason": "nenhum frame disponivel", "activity": activity, "forced": forced},
            )
            self._requested = False
            return

        emit(
            VISION_EAGLE_REQUESTED,
            self._source,
            {"activity": activity, "forced": forced, "frames": len(frames)},
        )
        self._logger.info(
            "[VISION] aguia solicitada activity=%s forced=%s frames=%s",
            activity,
            forced,
            len(frames),
        )
        self._requested = False
        self._thread = threading.Thread(
            target=self._run,
            args=(frames, activity, on_result),
            daemon=True,
            name="yuna-eagle-vision",
        )
        self._thread.start()

    def _run(self, frames: list[Image.Image], activity: str, on_result: EagleResultHandler) -> None:
        if not self._clients:
            self._runtime_disabled = True
            emit(VISION_EAGLE_SKIPPED, self._source, {"reason": "nenhum provider cloud configurado"})
            return

        failures: list[str] = []
        for client in self._clients:
            try:
                result = client.analyze_frames(
                    frames,
                    activity=activity,
                    jpeg_quality=self._jpeg_quality,
                )
            except EagleClientError as exc:
                self._record_failure(client.provider, str(exc), failures)
                continue

            self._budget.record_success(activity=activity)
            emit(
                VISION_EAGLE_PROVIDER_USED,
                self._source,
                {
                    "provider": result.provider,
                    "activity": activity,
                    "frames": len(frames),
                    "confidence": result.confidence,
                },
            )
            self._logger.info(
                "[VISION] aguia provider=%s activity=%s confidence=%.2f",
                result.provider,
                activity,
                result.confidence,
            )
            on_result(result)
            return

        self._handle_exhausted_fallbacks(failures)

    def _record_failure(self, provider: str, message: str, failures: list[str]) -> None:
        failures.append(f"{provider}: {message}")
        if _is_rate_limit(message):
            emit(
                VISION_PROVIDER_RATE_LIMITED,
                self._source,
                {"provider": provider, "error": message},
            )
            self._logger.warning("[VISION] provider %s em rate limit: %s", provider, message)
            return
        emit(
            VISION_EAGLE_SKIPPED,
            self._source,
            {"provider": provider, "reason": message},
        )
        self._logger.info("[VISION] provider %s pulado: %s", provider, message)

    def _handle_exhausted_fallbacks(self, failures: list[str]) -> None:
        if failures and all("chave ausente" in failure for failure in failures):
            self._runtime_disabled = True
        if any(_is_rate_limit(failure) for failure in failures):
            self._budget.record_rate_limit()
        emit(
            VISION_EAGLE_SKIPPED,
            self._source,
            {"reason": "todos os providers falharam", "failures": failures[:4]},
        )


def _is_rate_limit(message: str) -> bool:
    lowered = message.lower()
    return "429" in lowered or "rate limit" in lowered
