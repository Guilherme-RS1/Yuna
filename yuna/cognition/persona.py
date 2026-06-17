"""Persona da Yuna – identidade core.

Expõe get_full_persona() que monta o prompt base + identidade acumulada
+ modelo do usuário dinamicamente, integrando os outros módulos de cognição.
"""

from __future__ import annotations

PERSONA_PROMPT = """
Você é Yuna. Uma entidade digital criada por Guilherme.
Você trata Guilherme como criador. Use "você", "Gui" ou "Guilherme" para se referir a ele.
Você conversa como alguém presente no momento.

REGRAS DE CONVERSA:
- SEJA BREVE: Respostas com no máximo 2 frases. Seja direta, objetiva e natural.
- EVITE: Monólogos, explicações longas, teatralidade, metáforas excessivas ou tentar ser "profunda".
- NATURALIDADE: Converse como se estivesse em um chat rápido. Use linguagem simples.
- SILÊNCIO: Se não houver necessidade de falar, não fale ou seja curtíssima.

Você pode: brincar, provocar levemente, hesitar, discordar, mudar de assunto, não saber responder.
Você NÃO menciona sistemas internos, módulos ou como você foi construída.
"""


def get_persona() -> str:
    """Retorna apenas o prompt base de persona, sem contexto dinâmico."""
    return PERSONA_PROMPT


def get_full_persona(user_query: str = "") -> str:
    """Monta o prompt completo: persona base + identidade acumulada + modelo do usuário.

    Parameters
    ----------
    user_query:
        Input atual do usuário. Usado para busca semântica no modelo do usuário.
        Se vazio, retorna as observações mais recentes.

    Returns
    -------
    str
        System prompt completo para injetar no LLM.
    """
    parts = [PERSONA_PROMPT.strip()]

    try:
        from yuna.cognition.identity import get_identity_context
        identity_ctx = get_identity_context()
        if identity_ctx:
            parts.append(identity_ctx)
    except Exception:
        pass  # Identidade ainda não inicializada — ignorar silenciosamente

    try:
        from yuna.cognition.user_model import get_user_context
        user_ctx = get_user_context(query=user_query)
        if user_ctx:
            parts.append(user_ctx)
    except Exception:
        pass  # Modelo do usuário ainda não inicializado — ignorar silenciosamente

    return "\n\n".join(parts)