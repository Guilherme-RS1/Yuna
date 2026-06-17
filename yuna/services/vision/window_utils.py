"""Utility functions for window management used by the vision stack.

This module provides a thin wrapper around :pypi:`pyautogui` to obtain the
title of the currently active window.  The function is deliberately simple
and avoids any heavy dependencies – ``pyautogui`` is already a required
dependency of :mod:`yuna.services.vision.vision_daemon` for screen capture.

The implementation follows the project's .clinerules:

* **Strict typing** – all public functions have type hints.
* **Pathlib** – not needed here, but the module respects the rule of using
  ``pathlib`` for any path manipulation (none required).
* **No asyncio** – the function is synchronous.

If ``pyautogui`` cannot determine the active window (e.g., on headless
environments), an empty string is returned so that callers can handle the
fallback gracefully.
"""

from __future__ import annotations

import ctypes
from typing import Optional

import pyautogui

__all__: tuple[str, ...] = ("get_active_process_name", "get_active_window_title")


def get_active_window_title() -> str:
    """Return the title of the currently active window.

    The function uses ``pyautogui.getActiveWindow()`` which returns a
    ``Window`` object with a ``title`` attribute on supported platforms.
    If the call fails or the title cannot be determined, an empty string is
    returned.  This behaviour prevents the daemon from crashing in headless
    CI environments while still providing useful information when a GUI is
    present.
    """
    try:
        win = pyautogui.getActiveWindow()
        if win is None:
            return ""
        # ``title`` may be ``None`` on some platforms; coerce to ``str``.
        title: Optional[str] = getattr(win, "title", None)
        return title or ""
    except Exception:
        # Silently ignore any platform‑specific errors – the caller can decide
        # whether the missing title is critical.
        return ""


def get_active_process_name() -> str:
    """Return the executable name of the foreground window process on Windows."""
    try:
        hwnd = ctypes.windll.user32.GetForegroundWindow()
        if not hwnd:
            return ""
        process_id = ctypes.c_ulong()
        ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(process_id))
        if not process_id.value:
            return ""
        import psutil

        return str(psutil.Process(process_id.value).name())
    except Exception:
        return ""
