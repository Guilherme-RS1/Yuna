"""OCR local opcional para a visao miope.

O PaddleOCR e carregado sob demanda porque pode ser pesado. Falhas retornam
lista vazia para preservar o full-duplex.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np
from PIL import Image

import yuna.observability.bus as obs


class LocalOCR:
    """Wrapper lazy para OCR local."""

    def __init__(self, max_items: int = 12) -> None:
        self._max_items = max_items
        self._lock = threading.Lock()
        self._engine: Any | None = None
        self._failed = False

    def extract_text(self, image: Image.Image) -> list[str]:
        """Extrai textos curtos e deduplicados da imagem."""
        engine = self._get_engine()
        if engine is None:
            return []
        obs.emit(obs.VISION_OCR_STARTED, self.__class__.__name__, {"max_items": self._max_items})
        try:
            result = engine.ocr(np.array(image.convert("RGB")), cls=False)
        except Exception as exc:
            obs.emit(obs.VISION_OCR_ERROR, self.__class__.__name__, {"error": str(exc)})
            logging.getLogger("yuna.vision").warning("OCR local falhou: %s", exc)
            return []
        texts = _normalize_paddle_result(result, self._max_items)
        obs.emit(obs.VISION_OCR_OK, self.__class__.__name__, {"items": len(texts)})
        return texts

    def _get_engine(self) -> Any | None:
        if self._failed:
            return None
        with self._lock:
            if self._engine is not None:
                return self._engine
            try:
                from paddleocr import PaddleOCR

                self._engine = PaddleOCR(use_angle_cls=False, lang="pt", show_log=False)
                return self._engine
            except Exception as exc:
                self._failed = True
                obs.emit(
                    obs.VISION_OCR_ERROR,
                    self.__class__.__name__,
                    {"error": str(exc), "stage": "init"},
                )
                logging.getLogger("yuna.vision").warning("PaddleOCR indisponivel: %s", exc)
                return None


def _normalize_paddle_result(result: Any, max_items: int) -> list[str]:
    texts: list[str] = []
    seen: set[str] = set()
    blocks = result or []
    for page in blocks:
        if not page:
            continue
        for item in page:
            try:
                text = str(item[1][0]).strip()
                confidence = float(item[1][1])
            except Exception:
                continue
            if confidence < 0.45 or len(text) < 2:
                continue
            normalized = " ".join(text.split())
            key = normalized.lower()
            if key in seen:
                continue
            seen.add(key)
            texts.append(normalized)
            if len(texts) >= max_items:
                return texts
    return texts
