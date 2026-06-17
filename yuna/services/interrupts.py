"""Detector de interrupção hard realtime da Yuna."""

from __future__ import annotations

import re
import unicodedata

_INTERRUPT_PHRASES = {
    "cala boca yuna",
    "cala boca",
    "calar a boca",
    "para de falar",
    "pare de falar",
    "fica quieta",
    "fica quieto",
    "ficar quieta",
    "ficar quieto",
    "quieta",
    "quieto",
    "nao fala",
    "não fala",
    "nao precisa falar",
    "não precisa falar",
    "silencio",
    "modo silencio",
    "chega",
    "ja entendi",
    "entendi",
    "ta bom",
    "tá bom",
    "ta",
    "tá",
    "para",
    "pare",
    "parou",
    "ja deu",
    "já deu",
}


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = unicodedata.normalize("NFD", text)
    text = text.encode("ascii", "ignore").decode("utf-8")
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def is_interrupt(text: str) -> bool:
    normalized = _normalize(text)
    for phrase in _INTERRUPT_PHRASES:
        normalized_phrase = _normalize(phrase)
        if re.search(rf"(?<!\w){re.escape(normalized_phrase)}(?!\w)", normalized):
            return True
    return False
