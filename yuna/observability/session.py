"""Gerencia o ciclo de vida de uma sessão de observabilidade."""
from __future__ import annotations
import time
import uuid
import yuna.observability.bus as bus
import yuna.observability.logger as logger
import yuna.observability.metrics as metrics_module
from yuna.observability.metrics import metrics
from yuna.observability.analyzer import analyzer
from yuna.observability.snapshot import tracker

def start_session() -> str:
    session_id = uuid.uuid4().hex[:12]
    bus.set_session_id(session_id)

    # Registra de forma segura (não vai duplicar na lista interna)
    bus.register_handler(logger.handle)        
    bus.register_handler(metrics_module.handle) 
    bus.register_handler(analyzer.handle)       
    bus.register_handler(tracker.handle)        

    # Inicializa a thread de monitoramento de forma segura
    bus.start()

    bus.emit("SESSION_START", "session", {
        "session_id": session_id,
        "started_at": time.time(),
    })

    return session_id

def end_session(last_emotions: dict[str, float] | None = None) -> None:
    bus.emit("SESSION_END", "session", {
        "metrics": metrics.summary(),
        "final_emotions": last_emotions or {},
        "total_snapshots": len(tracker._snapshots),
    })
    # Força a escrita imediata do buffer ao fim da sessão para não perder dados
    logger.flush()