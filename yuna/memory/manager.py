"""Memória semântica da Yuna — ChromaDB + camadas por tipo."""

from __future__ import annotations

import time
import uuid
from typing import List, Dict

import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction

_client = chromadb.PersistentClient(path="./data/chroma_db")

_embedding_fn = OllamaEmbeddingFunction(
    url="http://localhost:11434/api/embeddings",
    model_name="nomic-embed-text",
)

# Coleção principal — conversas consolidadas
_collection = _client.get_or_create_collection(
    name="yuna_memory",
    embedding_function=_embedding_fn,
)


def save_memory(
    user_input: str,
    response: str,
    memory_type: str = "conversation",
    salience: float = 0.5,
) -> None:
    """Salva memória semântica consolidada.

    Parameters
    ----------
    memory_type:
        'conversation' | 'fact' | 'emotional' | 'preference'
    salience:
        Importância — influencia prioridade no recall.
    """
    doc = f"Usuário: {user_input}\nYuna: {response}"
    _collection.add(
        documents=[doc],
        ids=[str(uuid.uuid4())],
        metadatas=[{
            "timestamp": int(time.time()),
            "memory_type": memory_type,
            "salience": salience,
        }],
    )


def search_memory(
    query: str,
    limit: int = 4,
    memory_type: str | None = None,
) -> List[str]:
    """Busca memórias por similaridade semântica.

    Prioriza memórias com maior salience quando há empate.
    """
    total = _collection.count()
    if total == 0:
        return []

    queries = [query]
    words = query.split()
    if len(words) > 6:
        short_query = " ".join(words[:3] + words[-3:])
        queries.append(short_query)

    seen: set[str] = set()
    results_with_meta: list[tuple[str, float]] = []

    where_filter = {"memory_type": memory_type} if memory_type else None

    for q in queries:
        try:
            kwargs: Dict = {
                "query_texts": [q],
                "n_results": min(limit * 2, total),
                "include": ["documents", "metadatas", "distances"],
            }
            if where_filter:
                kwargs["where"] = where_filter

            r = _collection.query(**kwargs)
            docs = r.get("documents", [[]])[0]
            metas = r.get("metadatas", [[]])[0]
            distances = r.get("distances", [[]])[0]

            for doc, meta, dist in zip(docs, metas, distances):
                if doc not in seen:
                    seen.add(doc)
                    salience = meta.get("salience", 0.5)
                    # Score = similaridade + bonus de salience
                    score = (1 - dist) + salience * 0.2
                    results_with_meta.append((doc, score))

        except Exception:
            continue

    # Ordena por score — mais relevante e saliente primeiro
    results_with_meta.sort(key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in results_with_meta[:limit]]


def get_memory_stats() -> Dict:
    """Retorna estatísticas da memória semântica."""
    total = _collection.count()
    return {
        "total_memories": total,
        "collection": "yuna_memory",
    }