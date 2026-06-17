"""Estado visual compacto e thread-safe da Yuna.

O estado visual e atualizado por sensores em background e lido pelo daemon ou
pelo no de pensamento via eventos. Mutacoes sao protegidas por ``Lock``.
"""

from __future__ import annotations

import datetime as _dt
import threading
from dataclasses import dataclass, field
from typing import Any

_DEFAULT_PROMPT_LIMIT = 700
_MAX_IMPORTANT_TEXT = 8
_MAX_RECENT_CHANGES = 5


@dataclass
class VisualSnapshot:
    """Representacao compacta do que a Yuna sabe sobre a tela."""

    schema_version: int = 1
    activity: str = "unknown"
    active_app: str = ""
    window_title: str = ""
    summary: str = ""
    important_text: list[str] = field(default_factory=list)
    recent_changes: list[str] = field(default_factory=list)
    eagle_summary: str = ""
    eagle_activity: str = ""
    confidence: float = 0.0
    frame_hash: str = ""
    capture_backend: str = ""
    change_score: float = 0.0
    updated_at: str = ""
    eagle_updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Retorna uma copia serializavel do snapshot."""
        return {
            "schema_version": self.schema_version,
            "activity": self.activity,
            "active_app": self.active_app,
            "window_title": self.window_title,
            "summary": self.summary,
            "important_text": list(self.important_text),
            "recent_changes": list(self.recent_changes),
            "eagle_summary": self.eagle_summary,
            "eagle_activity": self.eagle_activity,
            "confidence": self.confidence,
            "frame_hash": self.frame_hash,
            "capture_backend": self.capture_backend,
            "change_score": self.change_score,
            "updated_at": self.updated_at,
            "eagle_updated_at": self.eagle_updated_at,
        }

    def to_prompt_text(self, max_chars: int = _DEFAULT_PROMPT_LIMIT) -> str:
        """Formata contexto curto para o prompt da Yuna."""
        parts = [
            f"- Atividade: {self.activity}",
        ]
        if self.active_app:
            parts.append(f"- App: {self.active_app}")
        parts.append(f"- Janela: {self.window_title or 'desconhecida'}")
        if self.summary:
            parts.append(f"- Resumo: {self.summary}")
        if self.important_text:
            joined = "; ".join(self.important_text[:6])
            parts.append(f"- Texto importante: {joined}")
        if self.recent_changes:
            joined = "; ".join(self.recent_changes[:4])
            parts.append(f"- Mudancas recentes: {joined}")
        if self.eagle_summary and self.eagle_activity == self.activity:
            parts.append(f"- Visao profunda: {self.eagle_summary}")
        if self.change_score:
            parts.append(f"- Mudanca visual: {self.change_score:.2f}")
        parts.append(f"- Confianca: {self.confidence:.2f}")
        text = "\n".join(parts)
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 3].rstrip() + "..."


class VisualState:
    """Container thread-safe para o estado visual atual."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot = VisualSnapshot()

    def update_myopic(
        self,
        *,
        activity: str,
        active_app: str,
        window_title: str,
        summary: str,
        important_text: list[str],
        recent_changes: list[str],
        confidence: float,
        frame_hash: str,
        capture_backend: str,
        change_score: float,
    ) -> VisualSnapshot:
        """Atualiza a camada miope e preserva a ultima visao de aguia."""
        with self._lock:
            self._snapshot.activity = activity
            self._snapshot.active_app = active_app
            self._snapshot.window_title = window_title
            self._snapshot.summary = summary
            self._snapshot.important_text = _clean_list(important_text, _MAX_IMPORTANT_TEXT)
            self._snapshot.recent_changes = _clean_list(recent_changes, _MAX_RECENT_CHANGES)
            if self._snapshot.eagle_activity and self._snapshot.eagle_activity != activity:
                self._snapshot.eagle_summary = ""
                self._snapshot.eagle_activity = ""
                self._snapshot.eagle_updated_at = ""
            self._snapshot.confidence = _clamp_confidence(confidence)
            self._snapshot.frame_hash = frame_hash
            self._snapshot.capture_backend = capture_backend
            self._snapshot.change_score = max(0.0, min(change_score, 1.0))
            self._snapshot.updated_at = _dt.datetime.now().isoformat(timespec="seconds")
            return self._copy_snapshot()

    def update_eagle(self, *, summary: str, confidence: float, activity: str = "") -> VisualSnapshot:
        """Atualiza somente a leitura profunda cloud."""
        with self._lock:
            self._snapshot.eagle_summary = _truncate(summary, 420)
            self._snapshot.eagle_activity = activity or self._snapshot.activity
            self._snapshot.confidence = max(self._snapshot.confidence, _clamp_confidence(confidence))
            self._snapshot.eagle_updated_at = _dt.datetime.now().isoformat(timespec="seconds")
            return self._copy_snapshot()

    def snapshot(self) -> VisualSnapshot:
        """Retorna copia isolada para evitar mutacao externa."""
        with self._lock:
            return self._copy_snapshot()

    def _copy_snapshot(self) -> VisualSnapshot:
        current = self._snapshot
        return VisualSnapshot(
            schema_version=current.schema_version,
            activity=current.activity,
            active_app=current.active_app,
            window_title=current.window_title,
            summary=current.summary,
            important_text=list(current.important_text),
            recent_changes=list(current.recent_changes),
            eagle_summary=current.eagle_summary,
            eagle_activity=current.eagle_activity,
            confidence=current.confidence,
            frame_hash=current.frame_hash,
            capture_backend=current.capture_backend,
            change_score=current.change_score,
            updated_at=current.updated_at,
            eagle_updated_at=current.eagle_updated_at,
        )


def _clean_list(values: list[str], limit: int) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for value in values:
        item = " ".join(str(value).split())
        if not item:
            continue
        item = _truncate(item, 160)
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(item)
        if len(cleaned) >= limit:
            break
    return cleaned


def _clamp_confidence(value: float) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(numeric, 1.0))


def _truncate(text: str, max_chars: int) -> str:
    normalized = " ".join(str(text).split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 3].rstrip() + "..."
