"""Métricas da sessão atual."""

from __future__ import annotations

import time
from typing import Dict, List
from yuna.observability.events import YunaEvent
from collections import defaultdict


class SessionMetrics:
    def __init__(self) -> None:
        self.session_start: float = time.time()
        self.turn_count: int = 0
        self.interruption_count: int = 0
        self.tts_failure_count: int = 0
        self.provider_fallbacks: int = 0
        self._latencies: Dict[str, List[float]] = defaultdict(list)

    def record_turn(self) -> None:
        self.turn_count += 1

    def record_interruption(self) -> None:
        self.interruption_count += 1

    def record_tts_failure(self) -> None:
        self.tts_failure_count += 1

    def record_provider_fallback(self) -> None:
        self.provider_fallbacks += 1

    def record_latency(self, category: str, ms: float) -> None:
        self._latencies[category].append(ms)

    def get_avg_latency(self, category: str) -> float:
        values = self._latencies.get(category, [])
        return sum(values) / len(values) if values else 0.0

    def summary(self) -> Dict:
        duration = time.time() - self.session_start
        return {
            "duration_seconds": round(duration, 2),
            "turn_count": self.turn_count,
            "interruption_count": self.interruption_count,
            "tts_failure_count": self.tts_failure_count,
            "provider_fallbacks": self.provider_fallbacks,
            "avg_latencies": {
                cat: round(self.get_avg_latency(cat), 2)
                for cat in self._latencies
            },
        }


def handle(event: YunaEvent) -> None:
    evt_type = event.get("event", "")
    data = event.get("data", {})

    if evt_type == "INTERRUPTION":
        metrics.record_interruption()
    elif evt_type == "TTS_FAILURE":
        metrics.record_tts_failure()
    elif evt_type == "PROVIDER_FALLBACK":
        metrics.record_provider_fallback()
    elif evt_type == "USER_INPUT":
        metrics.record_turn()
    elif evt_type in ("LLM_LATENCY", "TTS_LATENCY", "STT_LATENCY", "THINK_TIME"):
        ms = data.get("ms", 0)
        metrics.record_latency(evt_type, ms)


metrics = SessionMetrics()