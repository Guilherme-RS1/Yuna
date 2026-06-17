"""Consolidador — move episódios relevantes para memória semântica.

Roda em background após cada sessão.
Decide o que vale consolidar baseado em salience e filtros.
"""

from __future__ import annotations

import threading
from typing import Dict

from yuna.memory.episodic import get_pending, mark_consolidated, purge_expired
from yuna.memory.manager import save_memory
from yuna.cognition.filters import classify_memory

_SALIENCE_THRESHOLD = 0.45  # mínimo para consolidar


def consolidate(max_episodes: int = 10) -> Dict[str, int]:
    """Consolida episódios pendentes na memória semântica.

    Parameters
    ----------
    max_episodes:
        Máximo de episódios a processar por chamada.

    Returns
    -------
    dict
        Estatísticas: consolidated, skipped, expired.
    """
    stats = {"consolidated": 0, "skipped": 0, "expired": 0}

    # Remove expirados primeiro
    stats["expired"] = purge_expired()

    pending = get_pending(limit=max_episodes)

    for episode in pending:
        user_input = episode["user_input"]
        response = episode["response"]
        salience = episode["salience"]

        # Salience baixa — não vale consolidar
        if salience < _SALIENCE_THRESHOLD:
            stats["skipped"] += 1
            mark_consolidated(episode["id"])  # marca para não reprocessar
            continue

        # Memory Gating — filtro de qualidade
        decision = classify_memory(user_input, response)
        if decision != "save":
            stats["skipped"] += 1
            mark_consolidated(episode["id"])
            continue

        # Salva na memória semântica
        try:
            save_memory(user_input, response)
            mark_consolidated(episode["id"])
            stats["consolidated"] += 1
        except Exception as e:
            print(f"\n  [CONSOLIDATOR] erro: {e}")

    try:
        import yuna.observability.bus as obs
        obs.emit("MEMORY_CONSOLIDATION", "consolidator", stats)
    except Exception:
        pass

    return stats


def consolidate_async(max_episodes: int = 10) -> None:
    """Consolida em background — não bloqueia o pipeline."""
    threading.Thread(
        target=consolidate,
        args=(max_episodes,),
        daemon=True,
        name="yuna-consolidator",
    ).start()