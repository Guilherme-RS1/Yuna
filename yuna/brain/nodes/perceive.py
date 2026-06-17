"""Nó PERCEIVE – limpa a entrada do usuário e inicia o estado da rodada.

Este nó recebe um dicionário de estado contendo a chave ``user_input``
com o texto bruto fornecido pelo usuário. Ele normaliza espaços e
quebras de linha, retornando um novo dicionário que será passado ao
próximo nó.
"""

from __future__ import annotations

from typing import Dict, Any


def perceive(state: Dict[str, Any]) -> Dict[str, Any]:
    """Processa a entrada do usuário.

    Parameters
    ----------
    state:
        Dicionário contendo ``user_input`` (texto bruto) e possivelmente
        outros campos.

    Returns
    -------
    dict
        Estado atualizado com ``user_input`` limpo e ``metadata`` vazio.
    """

    raw = state.get("user_input", "")
    cleaned = " ".join(raw.strip().split())
    return {
        **state,
        "user_input": cleaned,
    }
