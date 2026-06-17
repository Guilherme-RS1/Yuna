"""Orquestrador do sistema fonético — ponto de entrada único."""

from __future__ import annotations

from yuna.services.phonetic.dictionary import apply, track
from yuna.services.phonetic.review import (
    get_next_pending,
    approve,
    reject,
    format_review_message,
)


def process_for_tts(text: str) -> str:
    """Aplica dicionário fonético ao texto antes do TTS."""
    return apply(text)


def process_for_tracking(text: str) -> None:
    """Rastreia palavras do texto para aprendizado incremental.
    
    Deve ser chamado após cada resposta — não bloqueia o TTS.
    """
    track(text)


def handle_review_command(user_input: str) -> str | None:
    """Processa comandos de revisão fonética durante a conversa.

    Returns
    -------
    str | None
        Resposta para mostrar ao usuário, ou None se não era comando.
    """
    text = user_input.lower().strip()

    # Comando para iniciar revisão
    if any(cmd in text for cmd in ["revisar fonética", "revisar fonetica",
                                    "fonética pendente", "fonetica pendente"]):
        # Verifica se há itens pendentes antes de desempacotar
        pending_item = get_next_pending()
        if pending_item:
            word, suggestion = pending_item
            return format_review_message(word, suggestion)
        return "sem palavras pendentes pra revisar."

    return None


def handle_review_response(
    user_input: str,
    word_in_review: str,
    suggestion: str,
) -> str:
    text = user_input.lower().strip()

    if text in ("confirma", "1"):
        pronunciation = approve(word_in_review)
        return f"✅ salvo: '{word_in_review}' → '{pronunciation}'"

    elif text in ("rejeita", "2"):
        reject(word_in_review)
        return f"❌ '{word_in_review}' ignorada."

    else:
        # Opção 3 — pronúncia manual
        pronunciation = approve(word_in_review, override=user_input.strip())
        return f"✅ salvo: '{word_in_review}' → '{pronunciation}'"