"""Modelo relacional do usuário — percepção psicológica persistente.

A Yuna constrói gradualmente uma compreensão de quem é o usuário:
padrões de comportamento, preferências, estilo de interação.
Isso é diferente de memória de fatos — é percepção de pessoa.
"""

from __future__ import annotations

import uuid
import time
import yuna.observability.bus as obs
from typing import List, Dict

import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction

_client = chromadb.PersistentClient(path="./data/chroma_db")

_embedding_fn = OllamaEmbeddingFunction(
    url="http://localhost:11434/api/embeddings",
    model_name="nomic-embed-text",
)

# Coleção separada — modelo do usuário, não histórico de conversa
_user_collection = _client.get_or_create_collection(
    name="yuna_user_model",
    embedding_function=_embedding_fn,
)


def save_observation(observation: str, category: str = "behavior") -> None:
    """Salva uma observação sobre o usuário.

    Parameters
    ----------
    observation:
        Percepção sobre o usuário em linguagem natural.
        Ex: "usuário tende a interromper quando fica animado"
    category:
        Tipo: behavior, preference, communication_style,
              emotional_pattern, interest
    """
    # Evita duplicatas por similaridade
    total = _user_collection.count()
    if total > 0:
        try:
            results = _user_collection.query(
                query_texts=[observation],
                n_results=1,
            )
            distances = results.get("distances", [[]])[0]
            if distances and distances[0] < 0.12:
                return  # muito similar — ignora
        except Exception:
            pass

    _user_collection.add(
        documents=[observation],
        ids=[str(uuid.uuid4())],
        metadatas=[{
            "timestamp": int(time.time()),
            "category": category,
        }],
    )
    
    obs.emit("USER_MODEL_UPDATE", "user_model", {
        "observation": observation,
        "category": category,
        "total_observations": _user_collection.count(),
    })


def get_user_context(query: str = "", limit: int = 6) -> str:
    """Retorna percepções relevantes sobre o usuário.

    Parameters
    ----------
    query:
        Contexto atual para busca semântica.
        Se vazio, retorna as mais recentes.
    """
    total = _user_collection.count()
    if total == 0:
        return ""

    try:
        if query:
            results = _user_collection.query(
                query_texts=[query],
                n_results=min(limit, total),
            )
            docs = results.get("documents", [[]])[0]
        else:
            results = _user_collection.get(
                limit=min(limit, total),
                include=["documents", "metadatas"],
            )
            docs_with_meta = list(zip(
                results["documents"],
                results["metadatas"],
            ))
            docs_with_meta.sort(
                key=lambda x: x[1].get("timestamp", 0),
                reverse=True,
            )
            docs = [d for d, _ in docs_with_meta[:limit]]

        if not docs:
            return ""

        observations = "\n".join(f"- {d}" for d in docs)
        return f"O QUE VOCÊ PERCEBEU SOBRE ESSA PESSOA:\n{observations}"

    except Exception as e:
        print(f"\n  [USER_MODEL] erro: {e}")
        return ""


def get_all_observations() -> List[Dict]:
    """Retorna todas as observações — usado pelo reflection engine."""
    total = _user_collection.count()
    if total == 0:
        return []
    try:
        results = _user_collection.get(
            limit=total,
            include=["documents", "metadatas"],
        )
        return [
            {"observation": doc, "metadata": meta}
            for doc, meta in zip(results["documents"], results["metadatas"])
        ]
    except Exception:
        return []