"""Nó IDENTITY_UPDATE — extrai aprendizados com validação."""

from __future__ import annotations

from typing import Dict, Any

from yuna.services import llm
from yuna.cognition.identity import save_identity_candidate
from yuna.cognition.filters import (
    classify_identity_fragment,
    would_cause_drift,
    _contains_technical_leak,
)

_EXTRACTION_SYSTEM = """Você é um extrator de identidade da Yuna.
Analise a conversa e extraia fragmentos que definem quem a Yuna é.

Extraia APENAS se encontrar algo claro sobre:
- Uma preferência genuína da Yuna
- Uma expressão ou gíria que ela usou naturalmente
- Uma opinião forte que ela expressou
- Um fato sobre ela que emergiu na conversa

Responda APENAS com fragmentos, um por linha. Máximo 3.
Se não encontrou nada relevante, responda: NADA"""


def _classify(fragment: str) -> str:
    f = fragment.lower()
    if any(w in f for w in ["gosta", "curte", "prefere", "adora", "odeia"]):
        return "preference"
    if any(w in f for w in ["usou", "expressão", "gíria", "disse"]):
        return "language"
    if any(w in f for w in ["acha", "opinião", "acredita"]):
        return "opinion"
    return "general"


def identity_update(state: Dict[str, Any]) -> Dict[str, Any]:
    user_input = state.get("user_input", "")
    response = state.get("response", "")

    if not user_input or not response:
        return {}

    prompt = f"Usuário disse: {user_input}\nYuna respondeu: {response}"

    try:
        result = llm.invoke(prompt, system=_EXTRACTION_SYSTEM)

        if not result or result.strip().upper() == "NADA":
            return {}

        lines = [line.strip() for line in result.strip().split("\n") if line.strip()]

        for line in lines[:3]:
            if len(line) <= 10 or "NADA" in line.upper():
                continue

            # Identity Lock — bloqueia drift de identidade
            if would_cause_drift(line):
                continue

            # Memory Validator — valida contexto
            decision = classify_identity_fragment(line, user_input)
            if decision == "ignore":
                continue

            if _contains_technical_leak(line):
                continue

            category = _classify(line)
            save_identity_candidate(line, category)

    except Exception as e:
        print(f"\n  [IDENTITY] erro: {e}")

    return {}
