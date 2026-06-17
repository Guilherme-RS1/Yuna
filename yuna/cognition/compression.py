"""Cognitive Compression — resume histórico quando sessão fica longa.

Evita contexto excessivo que causa confusão e repetição em sessões longas.
Ativado automaticamente quando o buffer ultrapassa N mensagens.

Fallback: se a compressão via LLM falhar, trunca as mensagens antigas
diretamente para garantir que o buffer nunca cresça sem controle.
"""

from __future__ import annotations

from yuna.memory.buffer import buffer
from yuna.services.llm import invoke

_COMPRESSION_THRESHOLD = 20  # mensagens antes de comprimir
_KEEP_RECENT = 6              # mensagens recentes preservadas intactas

_COMPRESSION_SYSTEM = """Você é um compressor de contexto conversacional.
Resuma o histórico de conversa abaixo em 3-5 frases concisas.
Preserve: tópicos discutidos, tom emocional, fatos mencionados pelo usuário.
Descarte: repetições, detalhes irrelevantes, mensagens triviais.
Responda APENAS com o resumo. Nada mais."""


def should_compress() -> bool:
    """Retorna True se o buffer está longo o suficiente para comprimir."""
    return len(buffer.get_all()) >= _COMPRESSION_THRESHOLD


def compress_if_needed() -> str:
    """Comprime o histórico se necessário. Retorna resumo ou string vazia.

    Se a compressão via LLM falhar ou produzir resultado inválido,
    aplica truncagem direta como fallback para manter o buffer controlado.
    """
    if not should_compress():
        return ""

    all_messages = buffer.get_all()
    messages_to_compress = all_messages[:-_KEEP_RECENT]

    if len(messages_to_compress) < 6:
        return ""

    # Tenta compressão via LLM
    summary = _try_llm_compression(messages_to_compress)
    if summary:
        return f"RESUMO DA CONVERSA ANTERIOR:\n{summary}"

    # Fallback: truncagem direta — remove mensagens antigas sem resumir
    _apply_hard_truncation(all_messages)
    print("  [COMPRESSION] fallback: truncagem direta aplicada")
    return ""


def _try_llm_compression(messages: list) -> str:
    """Tenta gerar resumo via LLM. Retorna string vazia se falhar."""
    conversation = "\n".join(
        f"{m['role'].upper()}: {m['content']}"
        for m in messages
    )
    try:
        summary = invoke(conversation, system=_COMPRESSION_SYSTEM)
        if summary and len(summary.strip()) > 20:
            return summary.strip()
    except Exception as e:
        print(f"\n  [COMPRESSION] erro no LLM: {e}")
    return ""


def _apply_hard_truncation(all_messages: list) -> None:
    """Remove mensagens antigas do buffer, preservando apenas as recentes."""
    recent = all_messages[-_KEEP_RECENT:]
    buffer.clear()
    for msg in recent:
        buffer.add(msg["role"], msg["content"])