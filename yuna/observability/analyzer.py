"""Analyzers em tempo real — detectam padrões cognitivos e emocionais.
# type: ignore[misc]

Rodam como handlers do bus. Não bloqueiam. Emitem novos eventos
quando detectam padrões relevantes.
"""

from __future__ import annotations
from yuna.observability.events import YunaEvent

import time
from collections import deque
from typing import Dict, Deque

import yuna.observability.bus as bus


class CognitiveAnalyzer:
    """Detecta padrões cognitivos e emocionais em tempo real."""

    def __init__(self) -> None:
        """Inicializa o analisador cognitivo com buffers de estado internos."""
        # Histórico de eventos recentes para detecção de padrões
        self._recent_events: Deque[Dict] = deque(maxlen=50)
        self._interruption_chain: int = 0
        self._last_interrupt_time: float = 0
        self._emotion_history: Deque[Dict] = deque(maxlen=10)
        self._response_history: Deque[str] = deque(maxlen=5)
        self._last_social_state: Dict = {}

    def handle(self, event: YunaEvent) -> None:
        """Handler principal — analisa cada evento."""
        self._recent_events.append(event)
        evt_type = event.get("event", "")
        data = event.get("data", {})

        # Fase 1 — INTERRUPT_CHAIN
        if evt_type == "INTERRUPTION":
            now = time.time()
            if now - self._last_interrupt_time < 10.0:
                self._interruption_chain += 1
            else:
                self._interruption_chain = 1
            self._last_interrupt_time = now

            if self._interruption_chain >= 3:
                bus.emit("INTERRUPT_CHAIN", "analyzer", {
                    "chain_length": self._interruption_chain,
                    "window_seconds": 10,
                    "note": "usuário interrompeu 3+ vezes em 10 segundos",
                })

        # Fase 1 — SOCIAL_STATE_SHIFT
        elif evt_type == "SOCIAL_STATE_COMPUTED":
            new_state = data.get("social_state", {})
            if self._last_social_state:
                shifts = {}
                for key in new_state:
                    old = self._last_social_state.get(key, 0.5)
                    new = new_state.get(key, 0.5)
                    delta = abs(new - old)
                    if delta > 0.15:  # mudança significativa
                        shifts[key] = {
                            "before": round(old, 3),
                            "after": round(new, 3),
                            "delta": round(delta, 3),
                        }
                if shifts:
                    bus.emit("SOCIAL_STATE_SHIFT", "analyzer", {
                        "shifts": shifts,
                        "note": f"{len(shifts)} eixo(s) com mudança > 0.15",
                    })
            self._last_social_state = new_state

        # Fase 1 — RESPONSE_GENERATED com metadados
        elif evt_type == "ASSISTANT_RESPONSE":
            text = data.get("text", "")
            self._response_history.append(text)
            word_count = len(text.split())

            # Detecta self-reference (Fase 3)
            self_refs = ["eu sou", "eu acho", "eu não sei", "eu gosto",
                        "me sinto", "tô sentindo", "eu fui criada",
                        "guilherme me", "minha memória"]
            found_refs = [r for r in self_refs if r in text.lower()]
            if found_refs:
                bus.emit("SELF_REFERENCE", "analyzer", {
                    "text": text,
                    "references_found": found_refs,
                })

            bus.emit("RESPONSE_GENERATED", "analyzer", {
                "word_count": word_count,
                "char_count": len(text),
                "latency_ms": data.get("latency_ms", 0),
                "has_question": "?" in text,
                "has_hesitation": any(h in text for h in ["hmm", "hm", "...", "não sei"]),
            })

        # Fase 2 — LLM_METRICS
        elif evt_type == "LLM_LATENCY":
            bus.emit("LLM_METRICS", "analyzer", {
                "latency_ms": data.get("ms", 0),
                "provider": data.get("provider", "unknown"),
                "classification": _classify_latency(data.get("ms", 0)),
            })

        # Fase 3 — LOOP_DETECTION
        elif evt_type == "ASSISTANT_RESPONSE":
            text = data.get("text", "")
            if len(self._response_history) >= 3:
                recent = list(self._response_history)[-3:]
                # Detecta respostas muito similares
                if _detect_repetition(recent):
                    bus.emit("LOOP_DETECTION", "analyzer", {
                        "recent_responses": recent,
                        "note": "padrão repetitivo detectado nas últimas 3 respostas",
                    })

        # Fase 3 — EMOTIONAL_CONTRADICTION
        elif evt_type == "EMOTION_SHIFT":
            emotions_after = data.get("after", {})
            last_response = list(self._response_history)[-1] if self._response_history else ""
            contradiction = _detect_emotional_contradiction(emotions_after, last_response)
            if contradiction:
                bus.emit("EMOTIONAL_CONTRADICTION", "analyzer", {
                    "emotion_state": emotions_after,
                    "response_text": last_response,
                    "contradiction": contradiction,
                })

        # Fase 1 — MEMORY_SAVED com contexto
        elif evt_type == "MEMORY_RECALL":
            memories_found = data.get("memories_found", 0)
            if memories_found == 0:
                bus.emit("MEMORY_SAVED", "analyzer", {
                    "note": "recall vazio — primeira vez nesse contexto",
                    "query": data.get("query", ""),
                })


def _classify_latency(ms: float) -> str:
    if ms < 1000:
        return "fast"
    elif ms < 3000:
        return "normal"
    elif ms < 6000:
        return "slow"
    else:
        return "very_slow"


def _detect_repetition(responses: list) -> bool:
    """Detecta se as respostas são muito similares entre si."""
    if len(responses) < 2:
        return False
    # Compara palavras únicas entre respostas
    for i in range(len(responses) - 1):
        words_a = set(responses[i].lower().split())
        words_b = set(responses[i + 1].lower().split())
        if not words_a or not words_b:
            continue
        overlap = len(words_a & words_b) / min(len(words_a), len(words_b))
        if overlap > 0.7:
            return True
    return False


def _detect_emotional_contradiction(emotions: Dict, text: str) -> str | None:
    """Detecta se o texto contradiz o estado emocional."""
    text_lower = text.lower()
    tension = emotions.get("tension", 0.5)
    joy = emotions.get("joy", 0.5)

    # Tensão alta mas texto positivo
    if tension > 0.7 and any(w in text_lower for w in ["ótimo", "legal", "adorei", "perfeito"]):
        return "tensão alta mas resposta positiva"

    # Joy alto mas texto negativo
    if joy > 0.7 and any(w in text_lower for w in ["não quero", "que saco", "deixa"]):
        return "alegria alta mas resposta negativa"

    return None


# Singleton
analyzer = CognitiveAnalyzer()