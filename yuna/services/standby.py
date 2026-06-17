"""Gerenciamento do modo standby da Yuna.

Estado: ACTIVE (responde normalmente) ou STANDBY (só escuta wake word).

Thread safety: o estado é protegido por threading.Lock.
"""

from __future__ import annotations

import re
import threading
import unicodedata

# Wake word que tira a Yuna do standby.
# Deve ser uma palavra robusta acusticamente — evitar nomes próprios ambíguos.
# Variações fonéticas comuns do Whisper são incluídas na lista.
_WAKE_WORDS: frozenset[str] = frozenset({
    "acorda",
    "acorde",
    "volta",
    "voltar",
    "ativa",
    "ativar",
})

# Frases que ativam o standby (complementam as de interrupts.py)
_STANDBY_PHRASES: frozenset[str] = frozenset({
    "cala boca yuna",
    "cala boca",
    "calar a boca",
    "para de falar",
    "pare de falar",
    "fica quieta",
    "fica quieto",
    "ficar quieta",
    "ficar quieto",
    "nao fala",
    "não fala",
    "silencio",
    "chega",
    "modo silencio",
    "dorme",
})

_lock = threading.Lock()
_in_standby: bool = False


def enter_standby() -> None:
    """Coloca a Yuna em standby. Ela para de responder a inputs normais."""
    global _in_standby
    with _lock:
        _in_standby = True


def exit_standby() -> None:
    """Tira a Yuna do standby. Ela volta a responder normalmente."""
    global _in_standby
    with _lock:
        _in_standby = False


def is_standby() -> bool:
    """Retorna True se a Yuna está em standby."""
    with _lock:
        return _in_standby


def is_standby_trigger(text: str) -> bool:
    """Retorna True se o texto deve colocar a Yuna em standby."""
    normalized = _normalize(text)
    return any(
        re.search(rf"(?<!\w){re.escape(_normalize(phrase))}(?!\w)", normalized)
        for phrase in _STANDBY_PHRASES
    )


def is_wake_word(text: str) -> bool:
    """Retorna True se o texto é uma wake word que tira a Yuna do standby."""
    normalized = _normalize(text)
    # Verifica se alguma wake word está contida no texto transcrito
    # (o Whisper pode adicionar pontuação ou artigos antes/depois)
    return any(
        re.search(rf"(?<!\w){re.escape(_normalize(word))}(?!\w)", normalized)
        for word in _WAKE_WORDS
    )


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = unicodedata.normalize("NFD", text)
    text = text.encode("ascii", "ignore").decode("utf-8")
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text
