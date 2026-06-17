"""Logger persistente com rotacao diaria e filtro de eventos ruidosos."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import List

from yuna.observability.events import YunaEvent

_LOG_ROOT = Path("logs")
_buffer: List[str] = []
_buffer_lock = threading.Lock()

_current_file: Path | None = None
_current_date_str: str | None = None

_FLUSH_INTERVAL = 5.0
_FLUSH_SIZE = 50
_LOG_THROTTLE_SECONDS = 30.0
_last_logged_by_key: dict[str, float] = {}

_HIGH_VOLUME_VISION_EVENTS = {
    "VISION_CAPTURE_OK",
    "VISION_DATA_UPDATED",
    "VISION_MYOPIC_UPDATED",
    "VISION_EAGLE_SKIPPED",
}
_IMPORTANT_VISION_EVENTS = {
    "VISION_CAPTURE_ERROR",
    "VISION_OCR_ERROR",
    "VISION_ACTIVITY_CHANGED",
    "VISION_EAGLE_REQUESTED",
    "VISION_EAGLE_UPDATED",
    "VISION_EAGLE_PROVIDER_USED",
    "VISION_PROVIDER_RATE_LIMITED",
}


def _get_log_path() -> Path:
    today = datetime.now().strftime("%Y-%m-%d")
    log_dir = _LOG_ROOT / today
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / "log.jsonl"


def handle(event: YunaEvent) -> None:
    """Handler registrado no bus para salvar eventos relevantes em JSONL."""
    global _current_file, _current_date_str

    if event.get("event") == "VAD_FRAME":
        return
    if not _should_persist_event(event):
        return

    today_str = datetime.now().strftime("%Y-%m-%d")
    if _current_file is None or today_str != _current_date_str:
        _current_date_str = today_str
        _current_file = _get_log_path()

    line = json.dumps(event, ensure_ascii=False)

    with _buffer_lock:
        _buffer.append(line)
        should_flush = len(_buffer) >= _FLUSH_SIZE

    if should_flush:
        flush()


def _should_persist_event(event: YunaEvent) -> bool:
    event_type = event.get("event", "")
    if event_type in _IMPORTANT_VISION_EVENTS:
        return True
    if event_type not in _HIGH_VOLUME_VISION_EVENTS:
        return True

    data = event.get("data", {}) or {}
    if event_type == "VISION_EAGLE_SKIPPED":
        reason = str(data.get("reason", ""))
        if reason == "chamada de aguia ainda em andamento":
            return False
        return _allow_throttled(f"{event_type}:{data.get('activity')}:{reason}")

    if event_type == "VISION_CAPTURE_OK":
        return _allow_throttled(f"{event_type}:{data.get('backend')}")

    if event_type in {"VISION_DATA_UPDATED", "VISION_MYOPIC_UPDATED"}:
        visual_state = data.get("visual_state") if event_type == "VISION_DATA_UPDATED" else data
        if not isinstance(visual_state, dict):
            return _allow_throttled(event_type)
        key = (
            f"{event_type}:"
            f"{visual_state.get('activity')}:"
            f"{visual_state.get('window_title')}:"
            f"{visual_state.get('eagle_updated_at')}"
        )
        return _allow_throttled(key)

    return True


def _allow_throttled(key: str) -> bool:
    now = time.time()
    last = _last_logged_by_key.get(key, 0.0)
    if now - last < _LOG_THROTTLE_SECONDS:
        return False
    _last_logged_by_key[key] = now
    return True


def flush() -> None:
    global _buffer, _current_file
    with _buffer_lock:
        if not _buffer or _current_file is None:
            return
        lines = _buffer.copy()
        _buffer.clear()

    try:
        with open(_current_file, "a", encoding="utf-8") as file:
            file.write("\n".join(lines) + "\n")
    except Exception as exc:
        print(f"\n  [LOGGER] erro ao gravar: {exc}")


def _periodic_flush() -> None:
    while True:
        time.sleep(_FLUSH_INTERVAL)
        flush()


_flush_thread = threading.Thread(
    target=_periodic_flush,
    daemon=True,
    name="yuna-log-flush",
)
_flush_thread.start()
