"""Estado operacional da Yuna — ela percebe quando algo está errado.

Rastreia qualidade de STT, falhas de TTS, interrupções e latência.
Injetado no contexto para que ela reaja ao próprio estado técnico.
"""

from __future__ import annotations

import time
from typing import Dict


class OperationalState:
    """Percepção operacional da Yuna sobre o próprio funcionamento."""

    def __init__(self) -> None:
        self.stt_confidence: float = 1.0
        self.tts_failures: int = 0
        self.interruptions: int = 0
        self.last_latency_ms: float = 0
        self.context_loss: bool = False
        self._last_reset: float = time.time()

    def record_stt(self, confidence: float) -> None:
        self.stt_confidence = confidence

    def record_tts_failure(self) -> None:
        self.tts_failures += 1

    def record_interruption(self) -> None:
        self.interruptions += 1

    def record_latency(self, ms: float) -> None:
        self.last_latency_ms = ms

    def record_context_loss(self) -> None:
        self.context_loss = True

    def reset_session(self) -> None:
        self.tts_failures = 0
        self.interruptions = 0
        self.context_loss = False
        self._last_reset = time.time()

    def get_awareness_hint(self) -> str:
        """Retorna hint para injetar no prompt quando algo está errado."""
        hints = []

        if self.stt_confidence < 0.6:
            hints.append("o áudio veio com qualidade baixa, pode não ter entendido tudo")

        if self.tts_failures >= 2:
            hints.append("sua voz falhou algumas vezes recentemente")

        if self.interruptions >= 3:
            hints.append("você foi interrompida várias vezes seguidas")

        if self.last_latency_ms > 8000:
            hints.append("você está respondendo devagar")

        if self.context_loss:
            hints.append("você pode ter perdido parte do contexto")
            self.context_loss = False

        if not hints:
            return ""

        return "PERCEPÇÃO OPERACIONAL (pode mencionar naturalmente se relevante):\n" + \
               "\n".join(f"- {h}" for h in hints)

    def as_dict(self) -> Dict:
        return {
            "stt_confidence": self.stt_confidence,
            "tts_failures": self.tts_failures,
            "interruptions": self.interruptions,
            "latency_ms": self.last_latency_ms,
        }


# Singleton da sessão
operational = OperationalState()