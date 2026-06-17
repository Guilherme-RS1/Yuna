"""Respostas ultra-rápidas para inputs triviais.

Evita o pipeline cognitivo completo para confirmações simples,
mantendo o ritmo de conversa natural.
"""

from __future__ import annotations

import random

_BACKCHANNEL_MAP = {
    frozenset(["aham", "uhm", "hm", "hum", "ahan"]): ["tô ouvindo", "vai", "hmm"],
    frozenset(["entendi", "ok", "certo", "blz", "beleza"]): ["boa", "certo"],
    frozenset(["bora", "pode", "sim", "isso", "exato"]): ["bora", "certo"],
    frozenset(["não", "nao", "nope", "nã"]): ["tá"],
    frozenset(["obrigado", "valeu", "thanks"]): ["nada", ""],
}


def is_backchannel(text: str) -> bool:
    words = set(text.lower().strip().split())
    if len(words) > 3:
        return False
    for key_set in _BACKCHANNEL_MAP:
        if words & key_set:
            return True
    return False


def get_response(text: str) -> str | None:
    words = set(text.lower().strip().split())
    for key_set, responses in _BACKCHANNEL_MAP.items():
        if words & key_set:
            options = [r for r in responses if r]
            return random.choice(options) if options else None
    return None