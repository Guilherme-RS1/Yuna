"""Identidade viva da Yuna, construida organicamente pelas interacoes.

Este modulo guarda tracos estaveis de identidade e linguagem. Fragmentos novos
passam por uma etapa de candidato para evitar que piadas, OCR, observacoes
visuais ou respostas ruins virem identidade fixa depois de um unico turno.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction

_client = chromadb.PersistentClient(path="./data/chroma_db")

_embedding_fn = OllamaEmbeddingFunction(
    url="http://localhost:11434/api/embeddings",
    model_name="nomic-embed-text",
)

_identity_collection = _client.get_or_create_collection(
    name="yuna_identity",
    embedding_function=_embedding_fn,
)

_IDENTITY_CANDIDATES_PATH = Path("data/identity_candidates.json")
_PROMPT_WORTHY_CATEGORIES = {"preference", "opinion", "self_discovery"}
_CANDIDATE_THRESHOLDS = {
    "language": 3,
    "preference": 2,
    "opinion": 2,
    "self_discovery": 2,
    "general": 3,
}


def get_identity_context() -> str:
    """Retorna apenas identidade estavel e util para o prompt."""
    total = _identity_collection.count()
    if total == 0:
        return ""

    results = _identity_collection.get(
        limit=min(80, total),
        include=["documents", "metadatas"],
    )
    if not results or not results.get("documents"):
        return ""

    docs_with_meta = list(zip(
        results["documents"],
        results["metadatas"],
    ))
    docs_with_meta.sort(key=lambda x: x[1].get("timestamp", 0), reverse=True)

    fragments = [
        doc
        for doc, meta in docs_with_meta
        if _is_prompt_worthy_identity(doc, meta)
    ][:8]
    if not fragments:
        return ""

    return "O QUE VOCE JA SABE SOBRE SI MESMA:\n" + "\n".join(f"- {f}" for f in fragments)


def save_identity_fragment(fragment: str, category: str = "general") -> None:
    """Salva um fragmento de identidade ja aprovado."""
    fragment = _clean_fragment(fragment)
    if not fragment:
        return

    total = _identity_collection.count()
    if total > 0:
        try:
            results = _identity_collection.query(
                query_texts=[fragment],
                n_results=1,
            )
            distances = results.get("distances", [[]])[0]
            if distances and distances[0] < 0.15:
                return
        except Exception:
            pass

    _identity_collection.add(
        documents=[fragment],
        ids=[str(uuid.uuid4())],
        metadatas=[{
            "timestamp": int(time.time()),
            "category": category,
        }],
    )


def save_identity_candidate(fragment: str, category: str = "general") -> bool:
    """Registra um candidato e promove apenas depois de reforco suficiente."""
    fragment = _clean_fragment(fragment)
    if not fragment:
        return False

    category = category or "general"
    key = _candidate_key(fragment)
    data = _load_candidates()
    entry = data.get(key, {
        "fragment": fragment,
        "category": category,
        "count": 0,
        "first_seen": int(time.time()),
        "last_seen": 0,
    })
    entry["count"] = int(entry.get("count", 0)) + 1
    entry["last_seen"] = int(time.time())
    entry["fragment"] = fragment
    entry["category"] = category
    data[key] = entry

    threshold = _CANDIDATE_THRESHOLDS.get(category, 3)
    if entry["count"] >= threshold:
        save_identity_fragment(fragment, category)
        del data[key]
        _save_candidates(data)
        return True

    _save_candidates(data)
    return False


def _is_prompt_worthy_identity(fragment: str, metadata: dict | None) -> bool:
    category = str((metadata or {}).get("category") or "general")
    text = _clean_fragment(fragment)
    lower = text.lower()

    if not text or len(text.split()) < 3:
        return False
    if _looks_like_transient_context(lower):
        return False
    if category == "language":
        return False
    if category in {"preference", "opinion"}:
        return _looks_like_self_identity(lower)
    if category == "self_discovery":
        return True
    if category == "general":
        return _looks_like_self_identity(lower)
    return False


def _looks_like_self_identity(text: str) -> bool:
    if "gíria" in text or "giria" in text:
        return False
    if (" usa " in f" {text} " or "usou " in text) and any(word in text for word in ("irmão", "irmao", "mano")):
        return False
    subject_markers = ("yuna", " ela ", "sou ", "eu ")
    if not any(marker in f" {text} " for marker in subject_markers):
        return False
    markers = (
        "yuna ",
        "gosta de",
        "nao gosta de",
        "não gosta de",
        "prefere",
        "usa ",
        "costuma ",
        "demonstrou ",
        "se sente ",
    )
    return any(marker in text for marker in markers)


def _looks_like_transient_context(text: str) -> bool:
    transient_markers = (
        "tela",
        "janela",
        "zoom",
        "bloco de notas",
        "visual studio",
        "powershell",
        "legenda",
        "video",
        "vídeo",
        "cachorro",
        "gta",
        "minecraft",
        "erro",
        "rate limit",
        "buffer",
        "taxa",
    )
    return any(marker in text for marker in transient_markers)


def _clean_fragment(fragment: str) -> str:
    return " ".join(str(fragment or "").strip().split())


def _candidate_key(fragment: str) -> str:
    normalized = _clean_fragment(fragment).lower()
    return re.sub(r"[^a-z0-9À-ÿ]+", " ", normalized).strip()


def _load_candidates() -> dict:
    if not _IDENTITY_CANDIDATES_PATH.exists():
        return {}
    try:
        return json.loads(_IDENTITY_CANDIDATES_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_candidates(data: dict) -> None:
    _IDENTITY_CANDIDATES_PATH.parent.mkdir(parents=True, exist_ok=True)
    _IDENTITY_CANDIDATES_PATH.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
