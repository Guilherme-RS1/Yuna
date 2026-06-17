"""Captura de tela resiliente para a pilha de visao da Yuna.

O modulo encapsula backends de screenshot em uma classe pequena. A captura e
sincrona porque o ciclo de vida da thread pertence ao ``VisionDaemon``.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import mss
from PIL import Image

BackendName = Literal["mss", "pyautogui", "auto"]


@dataclass(frozen=True)
class CaptureResult:
    """Frame capturado ja normalizado para uso pelas camadas de visao."""

    image: Image.Image
    png_bytes: bytes
    width: int
    height: int
    backend: str
    perceptual_hash: str


class ScreenCapture:
    """Captura a tela principal usando ``mss`` com fallback local controlado."""

    def __init__(
        self,
        resize_width: int | None = None,
        resize_height: int | None = None,
        backend: BackendName = "auto",
    ) -> None:
        self._resize_width = resize_width
        self._resize_height = resize_height
        self._backend = backend

    def capture(self) -> CaptureResult:
        """Captura a tela principal e retorna PNG bytes.

        Levanta excecao para o chamador decidir logging/cooldown. O daemon nunca
        deve propagar essa excecao para a thread principal.
        """
        image, backend = self._capture_raw()

        if self._resize_width and self._resize_height:
            target_size = (int(self._resize_width), int(self._resize_height))
            image = image.resize(target_size, Image.Resampling.LANCZOS)

        png_bytes = _to_png_bytes(image)
        return CaptureResult(
            image=image,
            png_bytes=png_bytes,
            width=image.width,
            height=image.height,
            backend=backend,
            perceptual_hash=perceptual_hash(image),
        )

    def _capture_raw(self) -> tuple[Image.Image, str]:
        if self._backend == "mss":
            return self._capture_mss(), "mss"
        if self._backend == "pyautogui":
            return self._capture_pyautogui(), "pyautogui"

        errors: list[str] = []
        try:
            return self._capture_mss(), "mss"
        except Exception as exc:
            errors.append(f"mss: {exc}")
        try:
            return self._capture_pyautogui(), "pyautogui"
        except Exception as exc:
            errors.append(f"pyautogui: {exc}")
        raise RuntimeError("; ".join(errors))

    def _capture_mss(self) -> Image.Image:
        with mss.mss() as sct:
            monitor: dict[str, Any] = dict(sct.monitors[1])
            shot = sct.grab(monitor)
            return Image.frombytes("RGB", shot.size, shot.rgb)

    def _capture_pyautogui(self) -> Image.Image:
        import pyautogui

        shot = pyautogui.screenshot()
        return shot.convert("RGB")


def save_png(path: Path, png_bytes: bytes) -> None:
    """Persiste um PNG para debug/grounding usando ``pathlib``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes)


def perceptual_hash(image: Image.Image) -> str:
    """Calcula um hash perceptual medio simples de 64 bits."""
    small = image.convert("L").resize((8, 8), Image.Resampling.LANCZOS)
    pixels = list(small.getdata())
    average = sum(pixels) / len(pixels)
    bits = "".join("1" if pixel >= average else "0" for pixel in pixels)
    return f"{int(bits, 2):016x}"


def hash_distance(left: str, right: str) -> int:
    """Retorna distancia de Hamming entre dois hashes perceptuais hexadecimais."""
    if not left or not right:
        return 64
    try:
        diff = int(left, 16) ^ int(right, 16)
    except ValueError:
        return 64
    return diff.bit_count()


def _to_png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
