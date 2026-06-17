"""Parser semântico para comandos de revisão fonética.

Este módulo centraliza todo o entendimento de intenções do usuário durante a
revisão fonética. Ele fornece:

* ``ReviewIntent`` – enum tipado com as intenções possíveis.
* ``normalize_text`` – normaliza a string removendo pontuação, acentos e
  espaços extras.
* Conjuntos de vocabulários robustos para aprovação, rejeição e repetição.
* ``parse_review_intent`` – converte o texto do usuário em ``ReviewIntent``.

Todo o código de matching baseado em substring foi removido do ``main.py`` e
substituído por esta camada de parsing, garantindo tolerância semântica e
evitando falsos positivos.
"""

from __future__ import annotations

import enum
import re
import unicodedata
from typing import Set

__all__ = ["ReviewIntent", "normalize_text", "parse_review_intent"]


class ReviewIntent(str, enum.Enum):
    """Intenções reconhecidas na revisão fonética."""

    APPROVE = "approve"
    REJECT = "reject"
    REPEAT = "repeat"
    UNKNOWN = "unknown"


def _strip_accents(text: str) -> str:
    """Remove acentos usando normalização Unicode (NFKD)."""
    return (
        unicodedata.normalize("NFKD", text)
        .encode("ascii", "ignore")
        .decode("ascii")
    )


def normalize_text(text: str) -> str:
    """Normaliza texto para comparação semântica.

    - Converte para minúsculas.
    - Remove pontuação.
    - Normaliza acentos.
    - Colapsa espaços múltiplos.
    """
    # Lowercase
    txt = text.lower()
    # Remove punctuation (keep alphanumerics and spaces)
    txt = re.sub(r"[^a-z0-9\s]", " ", txt)
    # Normalize accents
    txt = _strip_accents(txt)
    # Collapse whitespace
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


# Vocabulários semânticos (conjuntos de strings já normalizadas)
_APPROVE_VOCAB: Set[str] = {
    "confirma",
    "confirmar",
    "confirmo",
    "sim",
    "aceita",
    "aceitar",
    "aceito",
    "aprova",
    "aprovado",
    "ok",
    "okay",
    "beleza",
    "isso",
    "isso ai",
    "pode",
    "pode ser",
    "perfeito",
}

_REJECT_VOCAB: Set[str] = {
    "rejeita",
    "rejeitar",
    "nao",
    "não",
    "errado",
    "ruim",
    "negativo",
    "recusa",
}

_REPEAT_VOCAB: Set[str] = {
    "repetir",
    "repete",
    "repita",
    "repeti",
    "repiti",
    "repetir de novo",
    "novamente",
    "de novo",
    "de novo",
    "outra",
    "gera outra",
    "gerar outra",
    "outra sugestao",
    "hippie",
    "hippie tie",
    "hippetje",
    "hipeti",
    "hipiti",
}

_REPEAT_FUZZY_MARKERS: Set[str] = {
    "repet",
    "repit",
    "hipp",
    "hipet",
    "hipit",
}


def parse_review_intent(decision: str) -> ReviewIntent:
    """Analisa a decisão do usuário e devolve a intenção correspondente.

    Se a decisão não corresponder a nenhum vocabulário conhecido, retorna
    ``ReviewIntent.UNKNOWN``.
    """
    normalized = normalize_text(decision)
    if not normalized:
        return ReviewIntent.UNKNOWN

    if normalized in _APPROVE_VOCAB:
        return ReviewIntent.APPROVE
    if normalized in _REJECT_VOCAB:
        return ReviewIntent.REJECT
    if normalized in _REPEAT_VOCAB:
        return ReviewIntent.REPEAT
    if any(marker in normalized for marker in _REPEAT_FUZZY_MARKERS):
        return ReviewIntent.REPEAT
    return ReviewIntent.UNKNOWN
