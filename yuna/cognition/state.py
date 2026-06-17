"""Camada de cognição – interface de alto nível para o estado emocional.

Abstrai o acesso ao banco SQLite, expondo operações semânticas
(carregar, atualizar, resetar) em vez de SQL direto.
"""

from __future__ import annotations

import logging
from typing import Dict, cast

from yuna.services.database import init_db, load_state, save_state
from yuna.core.constants import EMOTIONS, BASELINE_EMOTION_VALUE
import time

logger = logging.getLogger(__name__)


def get_current_state() -> Dict[str, float]:
    """Retorna o estado emocional atual do banco."""
    init_db()
    data = load_state()
    return cast(Dict[str, float], data["emotions"])


def update_state(changes: Dict[str, float]) -> None:
    """Aplica mudanças diretas ao estado (sem decay, sem peso).

    Útil para testes ou para forçar um estado emocional específico.
    Chaves desconhecidas são ignoradas com aviso de log.
    """
    current = get_current_state()
    for key, val in changes.items():
        if key in EMOTIONS:
            current[key] = max(0.0, min(1.0, current[key] + val))
        else:
            logger.warning(
                "update_state: chave desconhecida '%s' ignorada. "
                "Emoções válidas: %s",
                key,
                list(EMOTIONS),
            )
    save_state(current, int(time.time()))


def reset_state() -> None:
    """Reseta todas as emoções para o valor de baseline."""
    baseline = {e: BASELINE_EMOTION_VALUE for e in EMOTIONS}
    save_state(baseline, int(time.time()))