"""Relationship Snapshot — fotografia periódica do estado relacional.

Captura o estado completo da Yuna a cada N turnos para análise de deriva de
personalidade e evolução do relacionamento.
"""

from __future__ import annotations
from yuna.observability.events import YunaEvent

import time
from typing import Dict

import yuna.observability.bus as bus


class RelationshipTracker:
    """Rastreia evolução do relacionamento ao longo da sessão."""

    def __init__(self, snapshot_every_n_turns: int = 5) -> None:
        self._turn_count: int = 0
        self._snapshot_every: int = snapshot_every_n_turns
        self._session_start: float = time.time()
        self._emotion_baseline: Dict = {}
        self._social_baseline: Dict = {}
        self._snapshots: list = []

    def handle(self, event: YunaEvent) -> None:
            evt_type = event.get("event", "")
            data = event.get("data", {})

            if evt_type == "USER_INPUT":
                self._turn_count += 1
                if self._turn_count % self._snapshot_every == 0:
                    self._take_snapshot()

            elif evt_type == "SOCIAL_STATE_COMPUTED":
                social = data.get("social_state", {})
                if not self._social_baseline:
                    self._social_baseline = dict(social)

            elif evt_type == "EMOTION_SHIFT":
                emotions = data.get("after", {})
                if not self._emotion_baseline:
                    self._emotion_baseline = dict(emotions)

            # Detecta PERSONALITY_DRIFT (Fase 3)
            elif evt_type == "SOCIAL_STATE_COMPUTED" and self._social_baseline:
                current = data.get("social_state", {})
                drift = self._compute_drift(self._social_baseline, current)
                if drift > 0.3:
                    bus.emit("PERSONALITY_DRIFT", "snapshot", {
                        "baseline": self._social_baseline,
                        "current": current,
                        "drift_magnitude": round(drift, 3),
                        "session_age_minutes": round(
                            (time.time() - self._session_start) / 60, 2
                        ),
                    })

    def _take_snapshot(self) -> None:
        """Tira fotografia do estado relacional atual."""
        snapshot = {
            "turn": self._turn_count,
            "session_age_minutes": round(
                (time.time() - self._session_start) / 60, 2
            ),
        }
        self._snapshots.append(snapshot)
        bus.emit("RELATIONSHIP_SNAPSHOT", "snapshot", snapshot)

    def _compute_drift(self, baseline: Dict, current: Dict) -> float:
        """Calcula magnitude da deriva do estado social."""
        deltas = []
        for key in baseline:
            if key in current:
                deltas.append(abs(current[key] - baseline[key]))
        return sum(deltas) / len(deltas) if deltas else 0.0


# Singleton instance used by the rest of the codebase
tracker = RelationshipTracker(snapshot_every_n_turns=5)
