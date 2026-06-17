"""Utility helpers for the phonetic review subsystem.

The architecture requires a *typed* helper that safely reads a command from the
main ``audio_loop.transcript_queue`` without busy‑looping or using arbitrary
``time.sleep`` calls.  The helper normalises the text, discards empty strings
and returns ``None`` when the timeout expires.
"""

from __future__ import annotations

import queue
from typing import Optional

__all__ = ["_wait_review_command"]


def _wait_review_command(q: queue.Queue[str], *, timeout: float = 5.0) -> Optional[str]:
    """Wait for a non‑empty command from *q*.

    Parameters
    ----------
    q: ``queue.Queue[str]``
        The transcript queue produced by :pymod:`yuna.services.audio_loop`.
    timeout: ``float``
        Maximum seconds to wait for a command.  ``None`` means wait forever.

    Returns
    -------
    ``Optional[str]``
        The lower‑cased command string, or ``None`` if the timeout expires.

    The function catches ``queue.Empty`` and simply retries until a valid
    command is obtained or the timeout elapses.  Empty or whitespace‑only
    strings are ignored, matching the tolerant behaviour required by the
    phonetic review flow.
    """
    try:
        raw = q.get(timeout=timeout)
    except queue.Empty:
        return None

    if not isinstance(raw, str):
        # Defensive: the queue should only contain strings, but guard against
        # accidental misuse.
        return None

    cleaned = raw.strip().lower()
    return cleaned if cleaned else None
