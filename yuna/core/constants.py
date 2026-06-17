"""Constantes usadas em todo o projeto YUNA.

Este módulo contém valores que são compartilhados entre diferentes
componentes, como pesos de influência emocional e taxas de decaimento
exponencial. Centralizar essas constantes facilita a manutenção e garante
coerência com a filosofia de *Desacoplamento Total* descrita em
`ARCHITECTURE.md`.
"""

from __future__ import annotations

from typing import Dict

# ---------------------------------------------------------------------------
# Emoções suportadas pelo motor de psicologia (PsycheEngine)
# ---------------------------------------------------------------------------
EMOTIONS = [
    "joy",
    "tension",
    "intimacy",
    "energy",
    "affection",
    "defensiveness",
    "curiosity",
    "social_battery",
    "confidence",
]

# ---------------------------------------------------------------------------
# Pesos de influência – multiplicadores aplicados quando um evento altera
# uma emoção. Valores típicos entre 0.5 e 2.0 permitem ajustar a sensibilidade.
# ---------------------------------------------------------------------------
EMOTION_WEIGHTS: Dict[str, float] = {
    "joy": 1.0,
    "tension": 1.2,
    "intimacy": 0.9,
    "energy": 1.1,
    "affection": 1.0,
    "defensiveness": 1.3,
    "curiosity": 0.8,
    "social_battery": 1.0,
    "confidence": 1.0,
}

# ---------------------------------------------------------------------------
# Taxas de decaimento exponencial (por segundo). Quanto maior o valor,
# mais rápido a emoção tende ao ponto de equilíbrio (baseline).
# ---------------------------------------------------------------------------
DECAY_RATES: Dict[str, float] = {
    "joy": 0.0003,
    "tension": 0.0005,
    "intimacy": 0.0002,
    "energy": 0.0004,
    "affection": 0.0003,
    "defensiveness": 0.0006,
    "curiosity": 0.0002,
    "social_battery": 0.0001,  # era 0.0005 — muito agressivo
    "confidence": 0.0002,
}

BASELINE_EMOTION_VALUE: float = 0.5
