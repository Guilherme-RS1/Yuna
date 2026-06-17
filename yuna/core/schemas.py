"""Tipos compartilhados usados em todo o projeto YUNA."""

from __future__ import annotations

from typing import TypedDict, Dict, Any, Literal


# ---------------------------------------------------------------------------
# Estado principal do grafo
# ---------------------------------------------------------------------------

class GraphState(TypedDict, total=False):
    """Estado que flui entre os nós do LangGraph."""

    user_input: str
    emotions_pack: Dict[str, float]
    prompt: str
    response: str
    metadata: Dict[str, Any]


# ---------------------------------------------------------------------------
# Sistema de eventos de streaming
# ---------------------------------------------------------------------------

class TokenEvent(TypedDict):
    type: Literal["token"]
    data: str


class AudioEvent(TypedDict):
    type: Literal["audio"]
    data: bytes


class InterruptEvent(TypedDict):
    type: Literal["interrupt"]
    data: None


class EmotionEvent(TypedDict):
    type: Literal["emotion"]
    data: Dict[str, float]


class PersistEvent(TypedDict):
    type: Literal["persist"]
    data: None


# ---------------------------------------------------------------------------
# Contexto de interrupção
# ---------------------------------------------------------------------------

class InterruptContext(TypedDict, total=False):
    """Contexto salvo quando Yuna é interrompida durante a fala."""
    spoken_so_far: str
    interrupted_at: float


# ---------------------------------------------------------------------------
# Union de todos os eventos
# ---------------------------------------------------------------------------

YunaEvent = TokenEvent | AudioEvent | InterruptEvent | EmotionEvent | PersistEvent