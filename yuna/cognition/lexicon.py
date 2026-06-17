"""Lexico vivo da Yuna.

Este modulo guarda palavras, apelidos e girias que surgem na convivencia.
Ele nao tenta transformar qualquer palavra desconhecida em regra de fala:
aprende melhor quando o usuario define o termo explicitamente e usa o termo de
novo no futuro.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

_LEXICON_PATH = Path("data/lexicon.json")
_TERM = r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9_-]{2,30}"
_MAX_DEFINITION_CHARS = 180


def observe_language(user_input: str, response: str = "") -> int:
    """Observa um turno e salva definicoes explicitas de palavras novas."""
    del response
    entries = _load()
    learned = 0
    for term, definition in _extract_definitions(user_input):
        if _save_entry(entries, term, definition, source="explicit_user_definition"):
            learned += 1
    if learned:
        _save(entries)
    return learned


def get_lexicon_context(query: str, limit: int = 4) -> str:
    """Retorna termos conhecidos que aparecem na fala atual."""
    query_lower = query.lower()
    matches: list[dict[str, Any]] = []
    for entry in _load().values():
        term = str(entry.get("term") or "")
        if not term:
            continue
        if re.search(rf"\b{re.escape(term.lower())}\b", query_lower):
            matches.append(entry)

    matches.sort(key=lambda item: (float(item.get("confidence", 0.0)), int(item.get("last_seen", 0))), reverse=True)
    matches = matches[:limit]
    if not matches:
        return ""

    lines = ["LEXICO VIVO:"]
    for entry in matches:
        term = entry.get("term", "")
        definition = entry.get("definition", "")
        confidence = float(entry.get("confidence", 0.0))
        lines.append(f"- {term}: {definition} (confianca {confidence:.2f})")
    return "\n".join(lines)


def _extract_definitions(text: str) -> list[tuple[str, str]]:
    normalized = " ".join(str(text or "").split())
    if not normalized:
        return []

    patterns = [
        rf"(?:quando eu falar|quando eu disser)\s+[\"']?(?P<term>{_TERM})[\"']?\s+(?:quero dizer|significa|quer dizer)\s+(?P<definition>[^.!?]+)",
        rf"[\"']?(?P<term>{_TERM})[\"']?\s+(?:significa|quer dizer)\s+(?P<definition>[^.!?]+)",
        rf"[\"']?(?P<term>{_TERM})[\"']?\s+(?:eh|é)\s+tipo\s+(?P<definition>[^.!?]+)",
        rf"vou chamar\s+(?P<definition>[^.!?]+?)\s+de\s+[\"']?(?P<term>{_TERM})[\"']?",
    ]

    found: list[tuple[str, str]] = []
    for pattern in patterns:
        for match in re.finditer(pattern, normalized, flags=re.IGNORECASE):
            term = _clean_term(match.group("term"))
            definition = _clean_definition(match.group("definition"))
            if _is_valid_term(term) and definition:
                found.append((term, definition))
    return found


def _save_entry(entries: dict[str, dict[str, Any]], term: str, definition: str, source: str) -> bool:
    key = term.lower()
    now = int(time.time())
    existing = entries.get(key)
    if existing:
        existing["last_seen"] = now
        existing["seen_count"] = int(existing.get("seen_count", 1)) + 1
        if definition.lower() not in str(existing.get("definition", "")).lower():
            existing["definition"] = definition
        existing["confidence"] = min(1.0, float(existing.get("confidence", 0.55)) + 0.1)
        return True

    entries[key] = {
        "term": term,
        "definition": definition,
        "source": source,
        "confidence": 0.65,
        "seen_count": 1,
        "created_at": now,
        "last_seen": now,
    }
    return True


def _clean_term(term: str) -> str:
    return str(term or "").strip(" \"'.,;:!?").lower()


def _clean_definition(definition: str) -> str:
    cleaned = " ".join(str(definition or "").strip().split())
    return cleaned[:_MAX_DEFINITION_CHARS].strip(" ,;:")


def _is_valid_term(term: str) -> bool:
    if not term or len(term) < 3:
        return False
    blocked = {
        "quando",
        "significa",
        "quer",
        "dizer",
        "tipo",
        "chamar",
        "isso",
        "esse",
        "essa",
    }
    return term.lower() not in blocked


def _load() -> dict[str, dict[str, Any]]:
    if not _LEXICON_PATH.exists():
        return {}
    try:
        data = json.loads(_LEXICON_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if isinstance(data, dict):
        return data
    return {}


def _save(entries: dict[str, dict[str, Any]]) -> None:
    _LEXICON_PATH.parent.mkdir(parents=True, exist_ok=True)
    _LEXICON_PATH.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
