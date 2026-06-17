"""Interface de revisão fonética em tempo real durante a conversa."""

from __future__ import annotations

from yuna.services.phonetic.dictionary import (
    load_pending,
    load_dict,
    save_dict,
    save_pending,
)


def has_pending() -> bool:
    return bool(load_pending())


def get_next_pending() -> tuple[str, str] | None:
    pending = load_pending()
    for word, data in pending.items():
        if data.get("status") == "pendente":
            return word, data["sugestao"]
    return None


def approve(word: str, override: str | None = None) -> str:
    pending = load_pending()
    phonetic = load_dict()

    entry = pending.get(word, {})
    pronunciation = override if override else entry.get("sugestao", word)

    phonetic[word] = pronunciation
    save_dict(phonetic)

    del pending[word]
    save_pending(pending)

    return pronunciation


def reject(word: str) -> None:
    pending = load_pending()
    if word in pending:
        del pending[word]
        save_pending(pending)


def format_review_message(word: str, suggestion: str) -> str:
    return (
        f"\n{'─' * 40}\n"
        f"  📝 REVISÃO FONÉTICA\n"
        f"{'─' * 40}\n"
        f"  Palavra:    {word}\n"
        f"  Pronúncia:  {suggestion}\n"
        f"{'─' * 40}\n"
        f"  VOZ:  'confirma' ou 'rejeita'\n"
        f"  TEXT: [1] confirma  [2] rejeita  [3] pronúncia manual\n"
        f"{'─' * 40}\n"
    )