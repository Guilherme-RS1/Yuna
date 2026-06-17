"""Event bus central da Yuna.

Qualquer módulo pode emitir eventos sem conhecer o logger.
O bus despacha para todos os handlers registrados de forma assíncrona.
"""

from __future__ import annotations
import time
import queue
import threading
from typing import Callable, List, Dict, Any
from yuna.observability.events import YunaEvent

# Novos tipos de eventos para comunicação entre visão e grounding
VISION_DATA_UPDATED = "VISION_DATA_UPDATED"
GROUNDING_RESULT_READY = "GROUNDING_RESULT_READY"
# Evento disparado quando o modo de captura da visão muda (Míope ↔ Águia).
VISION_MODE_CHANGED = "VISION_MODE_CHANGED"
# Evento disparado pelo nó THINK para solicitar o processamento de grounding.
REQUEST_GROUNDING = "REQUEST_GROUNDING"
RESOURCE_UNLOADED = "RESOURCE_UNLOADED"
VISION_CAPTURE_OK = "VISION_CAPTURE_OK"
VISION_CAPTURE_ERROR = "VISION_CAPTURE_ERROR"
VISION_MYOPIC_UPDATED = "VISION_MYOPIC_UPDATED"
VISION_OCR_STARTED = "VISION_OCR_STARTED"
VISION_OCR_OK = "VISION_OCR_OK"
VISION_OCR_ERROR = "VISION_OCR_ERROR"
VISION_ACTIVITY_CHANGED = "VISION_ACTIVITY_CHANGED"
VISION_EAGLE_REQUESTED = "VISION_EAGLE_REQUESTED"
VISION_EAGLE_SKIPPED = "VISION_EAGLE_SKIPPED"
VISION_EAGLE_UPDATED = "VISION_EAGLE_UPDATED"
VISION_EAGLE_PROVIDER_USED = "VISION_EAGLE_PROVIDER_USED"
VISION_PROVIDER_RATE_LIMITED = "VISION_PROVIDER_RATE_LIMITED"
WEB_SEARCH_REQUESTED = "WEB_SEARCH_REQUESTED"
WEB_SEARCH_SKIPPED = "WEB_SEARCH_SKIPPED"
WEB_SEARCH_UPDATED = "WEB_SEARCH_UPDATED"
WEB_PROVIDER_RATE_LIMITED = "WEB_PROVIDER_RATE_LIMITED"

_event_queue: queue.Queue[YunaEvent] = queue.Queue(maxsize=10000)
_handlers: List[Callable[[YunaEvent], None]] = []
_session_id: str = ""

_dispatch_thread: threading.Thread | None = None
_stop_event = threading.Event()

def set_session_id(session_id: str) -> None:
    global _session_id
    _session_id = session_id

def get_session_id() -> str:
    return _session_id

def register_handler(handler: Callable[[YunaEvent], None]) -> None:
    """Registra um handler para receber eventos (Evita duplicados)."""
    global _handlers
    if handler not in _handlers:
        _handlers.append(handler)

def emit(event_type: str, source: str, data: Dict[str, Any] | None = None) -> None:
    if not _session_id:
        return  # session não iniciada
    
    evt: YunaEvent = {
        "timestamp": time.time(),
        "session_id": _session_id,
        "event": event_type,
        "source": source,
        "data": data or {},
    }
    try:
        _event_queue.put_nowait(evt)
    except queue.Full:
        pass

def _dispatch_worker() -> None:
    while not _stop_event.is_set():
        try:
            evt = _event_queue.get(timeout=0.5)
            for handler in _handlers:
                try:
                    handler(evt)
                except Exception:
                    pass
        except queue.Empty:
            continue

def start() -> None:
    """Inicia o dispatch thread apenas se já não estiver rodando."""
    global _dispatch_thread
    if _dispatch_thread is not None and _dispatch_thread.is_alive():
        return  # Já está ativo e processando, não recria thread
        
    _stop_event.clear()
    _dispatch_thread = threading.Thread(target=_dispatch_worker, daemon=True)
    _dispatch_thread.start()


def stop() -> None:
    """Para o dispatch thread gracefully."""
    _stop_event.set()
    if _dispatch_thread:
        _dispatch_thread.join(timeout=3.0)

# End of bus module - updated for event-driven architecture.
