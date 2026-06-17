"""Centralized operational state for phonetic review.

This module defines a simple thread‑safe state holder that indicates whether the
system is operating in normal mode or in phonetic‑review mode.  The state is
intended to be accessed from any part of the codebase (e.g. the main loop,
the review handler, or other services) without creating circular imports.

The architecture mandates that **no** audio capture (vad.listen) or manual STT
calls occur inside the phonetic‑review flow.  By exposing a global mode we can
coordinate behaviour across services while keeping the logic decoupled from the
brain layer.
"""

from __future__ import annotations

import enum
import threading

__all__ = ["OperationalMode", "get_mode", "set_mode"]


class OperationalMode(str, enum.Enum):
    """Possible runtime modes for Yuna.

    * ``NORMAL`` – regular conversational operation.
    * ``PHONETIC_REVIEW`` – the system is handling a phonetic review session.
    """

    NORMAL = "NORMAL"
    PHONETIC_REVIEW = "PHONETIC_REVIEW"


_mode_lock = threading.Lock()
_current_mode: OperationalMode = OperationalMode.NORMAL


def get_mode() -> OperationalMode:
    """Return the current operational mode in a thread‑safe manner."""
    with _mode_lock:
        return _current_mode


def set_mode(mode: OperationalMode) -> None:
    """Set the operational mode.

    The function is deliberately tiny – the surrounding services are
    responsible for ensuring that transitions respect the architectural rules
    (e.g., no new VAD streams are started while switching to ``PHONETIC_REVIEW``).
    """
    with _mode_lock:
        _current_mode = mode
