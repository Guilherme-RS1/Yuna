"""Daemon de visao da Yuna.

O daemon roda em uma thread dedicada e mantem a percepcao visual desacoplada do
pipeline de conversa. A camada miope local atualiza contexto compacto em alta
frequencia; a visao de aguia cloud e opcional e protegida por budget.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, cast

import yaml

from yuna.observability.bus import (
    VISION_ACTIVITY_CHANGED,
    VISION_CAPTURE_ERROR,
    VISION_CAPTURE_OK,
    VISION_DATA_UPDATED,
    VISION_EAGLE_UPDATED,
    VISION_MODE_CHANGED,
    VISION_MYOPIC_UPDATED,
    emit,
)
from yuna.services.vision.eagle_budget import EagleBudget, parse_activity_policies, parse_default_policy
from yuna.services.vision.eagle_client import EagleClient, EagleResult
from yuna.services.vision.eagle_vision import EagleVisionService
from yuna.services.vision.local_ocr import LocalOCR
from yuna.services.vision.myopic_vision import MyopicResult
from yuna.services.vision.myopic_vision import MyopicVisionService
from yuna.services.vision.screen_capture import BackendName, ScreenCapture
from yuna.services.vision.visual_state import VisualSnapshot, VisualState


current_daemon: VisionDaemon | None = None


class VisionDaemon(threading.Thread):
    """Sensor visual passivo da Yuna.

    A thread e daemon porque a visao e um servico auxiliar: ela nao deve impedir
    o encerramento do processo principal.
    """

    def __init__(self, config_path: Path = Path("config/vision.yaml")) -> None:
        super().__init__(name="VisionDaemonThread", daemon=True)
        self._config_path = config_path
        self._stop_event = threading.Event()
        self._config_lock = threading.Lock()
        self._visual_state = VisualState()
        self._last_error_log_at = 0.0
        self._last_activity = ""
        self._logger = logging.getLogger("yuna.vision")
        self._load_config()
        self._setup_file_logging()

    def start(self) -> None:  # type: ignore[override]
        """Inicia a thread de visao e registra a instancia atual."""
        global current_daemon
        if self.is_alive():
            return
        current_daemon = self
        super().start()

    def stop(self) -> None:
        """Solicita encerramento limpo da thread de visao."""
        self._stop_event.set()
        self.join(timeout=3.0)

    def request_eagle_mode(self) -> None:
        """Forca uma tentativa de visao de aguia no proximo ciclo."""
        self._eagle.request()

    def run(self) -> None:  # pragma: no cover - validado por smoke test.
        """Executa o loop miope continuo e agenda aguia quando permitido."""
        while not self._stop_event.is_set():
            started_at = time.time()
            try:
                self._tick()
            except Exception as exc:
                self._log_capture_error(str(exc))

            elapsed = time.time() - started_at
            interval = max(0.1, self._capture_interval - elapsed)
            self._stop_event.wait(interval)

    def _tick(self) -> None:
        if not self._capture_enabled:
            self._stop_event.wait(1.0)
            return

        result = self._myopic.observe()
        self._emit_capture_ok(result)
        snapshot = self._update_myopic_state(result)
        self._emit_activity_change_if_needed(result)
        self._emit_snapshot(snapshot)
        emit(VISION_MYOPIC_UPDATED, self.__class__.__name__, snapshot.to_dict())
        self._eagle.remember_frame(result.image)
        self._eagle.maybe_start(
            activity=snapshot.activity,
            change_score=result.change_score,
            on_result=lambda eagle_result, activity=snapshot.activity: self._handle_eagle_result(
                eagle_result,
                activity,
            ),
        )

    def _load_config(self) -> None:
        if not self._config_path.is_file():
            raise FileNotFoundError(f"Config file not found: {self._config_path}")
        with self._config_path.open("r", encoding="utf-8") as file:
            cfg: dict[str, Any] = yaml.safe_load(file) or {}

        capture_cfg = cfg.get("capture", {})
        myopic_cfg = cfg.get("myopic", {})
        eagle_cfg = cfg.get("eagle", {})
        provider_cfg = cfg.get("providers", {})
        logging_cfg = cfg.get("logging", {})

        with self._config_lock:
            self._capture_enabled = bool(capture_cfg.get("enabled", True))
            self._capture_interval = float(capture_cfg.get("interval_seconds", 1.0))
            self._latest_screenshot_path = Path(
                str(capture_cfg.get("latest_screenshot_path", "data/latest_screenshot.png"))
            )
            resize_width = _optional_int(capture_cfg.get("resize_width"))
            resize_height = _optional_int(capture_cfg.get("resize_height"))
            capture_backend = str(capture_cfg.get("backend", "auto")).lower()
            if capture_backend not in {"auto", "mss", "pyautogui"}:
                capture_backend = "auto"
            self._capture = ScreenCapture(
                resize_width=resize_width,
                resize_height=resize_height,
                backend=cast(BackendName, capture_backend),
            )

            self._myopic_enabled = bool(myopic_cfg.get("enabled", True))
            self._ocr_enabled = bool(myopic_cfg.get("ocr_enabled", True))
            self._ocr_interval = float(myopic_cfg.get("ocr_interval_seconds", 3.0))
            self._max_text_items = int(myopic_cfg.get("max_text_items", 12))
            self._min_change_score = float(myopic_cfg.get("min_change_score", 0.05))
            self._max_summary_chars = int(myopic_cfg.get("max_summary_chars", 420))
            self._ocr = LocalOCR(max_items=self._max_text_items)
            self._myopic = MyopicVisionService(
                capture=self._capture,
                ocr=self._ocr,
                latest_screenshot_path=self._latest_screenshot_path,
                ocr_enabled=self._myopic_enabled and self._ocr_enabled,
                ocr_interval_seconds=self._ocr_interval,
                max_text_items=self._max_text_items,
                min_change_score=self._min_change_score,
                max_summary_chars=self._max_summary_chars,
            )

            self._eagle_provider = str(eagle_cfg.get("provider", "gemini"))
            fallback_interval = float(eagle_cfg.get("min_interval_seconds", 180))
            budget = EagleBudget(
                daily_budget=int(eagle_cfg.get("daily_budget", 40)),
                min_interval_seconds=fallback_interval,
                cooldown_seconds=float(eagle_cfg.get("cooldown_seconds", 900)),
                default_policy=parse_default_policy(
                    eagle_cfg.get("default_policy"),
                    fallback_interval_seconds=fallback_interval,
                ),
                activity_policies=parse_activity_policies(eagle_cfg.get("activity_policies")),
            )
            eagle_clients = _build_eagle_clients(
                primary_provider=self._eagle_provider,
                fallback_providers=eagle_cfg.get("fallback_providers", eagle_cfg.get("fallback_provider", [])),
                provider_cfg=provider_cfg,
            )
            self._eagle = EagleVisionService(
                enabled=bool(eagle_cfg.get("enabled", True)),
                clients=eagle_clients,
                budget=budget,
                jpeg_quality=int(eagle_cfg.get("jpeg_quality", 80)),
                mosaic_frames=max(1, int(eagle_cfg.get("mosaic_frames", 1))),
                source=self.__class__.__name__,
            )

            self._min_error_interval = float(logging_cfg.get("min_error_interval_seconds", 20))

    def _setup_file_logging(self) -> None:
        log_dir = Path("logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "vision.log"
        logger = logging.getLogger()
        exists = any(
            isinstance(handler, logging.FileHandler)
            and str(getattr(handler, "baseFilename", "")).endswith("vision.log")
            for handler in logger.handlers
        )
        if exists:
            return
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s"))
        logger.addHandler(file_handler)

    def _emit_capture_ok(self, result: MyopicResult) -> None:
        emit(
            VISION_CAPTURE_OK,
            self.__class__.__name__,
            {
                "width": result.width,
                "height": result.height,
                "backend": result.backend,
                "frame_hash": result.frame_hash,
                "perceptual_hash": result.perceptual_hash,
                "change_score": result.change_score,
            },
        )
        self._logger.debug(
            "[VISION] captura ok backend=%s size=%sx%s change=%.2f",
            result.backend,
            result.width,
            result.height,
            result.change_score,
        )

    def _update_myopic_state(self, result: MyopicResult) -> VisualSnapshot:
        return self._visual_state.update_myopic(
            activity=result.activity.activity,
            active_app=result.active_app,
            window_title=result.window_title,
            summary=result.summary,
            important_text=result.important_text,
            recent_changes=result.recent_changes,
            confidence=result.activity.confidence,
            frame_hash=result.perceptual_hash,
            capture_backend=result.backend,
            change_score=result.change_score,
        )

    def _emit_activity_change_if_needed(self, result: MyopicResult) -> None:
        if result.activity.activity == self._last_activity:
            return
        emit(
            VISION_ACTIVITY_CHANGED,
            self.__class__.__name__,
            {
                "from": self._last_activity,
                "to": result.activity.activity,
                "reason": result.activity.reason,
            },
        )
        emit(VISION_MODE_CHANGED, self.__class__.__name__, {"mode": result.activity.activity})
        self._logger.info(
            "[VISION] atividade mudou %s -> %s (%s)",
            self._last_activity or "unknown",
            result.activity.activity,
            result.activity.reason,
        )
        self._last_activity = result.activity.activity

    def _handle_eagle_result(self, result: EagleResult, activity: str) -> None:
        snapshot = self._visual_state.update_eagle(
            summary=f"[{result.provider}] {result.summary}",
            confidence=result.confidence,
            activity=activity,
        )
        self._emit_snapshot(snapshot)
        payload = snapshot.to_dict()
        payload["provider"] = result.provider
        emit(VISION_EAGLE_UPDATED, self.__class__.__name__, payload)

    def _emit_snapshot(self, snapshot: VisualSnapshot) -> None:
        emit(
            VISION_DATA_UPDATED,
            self.__class__.__name__,
            {
                "description": snapshot.to_prompt_text(),
                "visual_state": snapshot.to_dict(),
                "timestamp": snapshot.updated_at,
                "frame_hash": snapshot.frame_hash,
            },
        )

    def _log_capture_error(self, message: str) -> None:
        now = time.time()
        emit(VISION_CAPTURE_ERROR, self.__class__.__name__, {"error": message})
        if now - self._last_error_log_at < self._min_error_interval:
            return
        self._last_error_log_at = now
        logging.getLogger("yuna.vision").error("[VISION] erro no daemon: %s", message)


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _build_eagle_clients(
    *,
    primary_provider: str,
    fallback_providers: Any,
    provider_cfg: dict[str, Any],
) -> list[EagleClient]:
    providers = [primary_provider, *_normalize_provider_list(fallback_providers)]
    clients: list[EagleClient] = []
    seen: set[str] = set()
    for provider in providers:
        normalized = str(provider).strip().lower()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        cfg = provider_cfg.get(normalized, {})
        if not isinstance(cfg, dict):
            continue
        model = str(cfg.get("model", "")).strip()
        endpoint = str(cfg.get("endpoint", "")).strip()
        api_key_env = str(cfg.get("api_key_env", "")).strip()
        if not model or not endpoint or not api_key_env:
            continue
        clients.append(
            EagleClient(
                provider=normalized,
                model=model,
                endpoint=endpoint,
                api_key_env=api_key_env,
            )
        )
    return clients


def _normalize_provider_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        return [value]
    return []
