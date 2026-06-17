"""Nó RECALL — busca em camadas: semântica + episódica recente."""

from __future__ import annotations

from typing import Dict, Any

from yuna.memory.manager import search_memory
from yuna.memory.episodic import get_pending
from yuna.memory.buffer import buffer
from yuna.cognition.identity import get_identity_context
from yuna.cognition.user_model import get_user_context
from yuna.cognition.lexicon import get_lexicon_context
import yuna.observability.bus as obs


def recall(state: Dict[str, Any]) -> Dict[str, Any]:
    user_input = state.get("user_input", "")

    # Camada 1 — memória semântica consolidada
    memories = search_memory(user_input)

    # Expansão por contexto recente
    recent = buffer.get_last(2)
    if recent:
        recent_text = " ".join(m["content"] for m in recent)
        extra = search_memory(recent_text, limit=2)
        seen = set(memories)
        for m in extra:
            if m not in seen:
                memories.append(m)
                seen.add(m)

    # Camada 2 — episódios recentes de alta salience
    # (ainda não consolidados mas relevantes para o contexto imediato)
    recent_episodes = get_pending(limit=5)
    episode_context = []
    for ep in recent_episodes:
        if ep["salience"] >= 0.6:
            snippet = f"Usuário: {ep['user_input']}\nYuna: {ep['response']}"
            if snippet not in set(memories):
                episode_context.append(snippet)

    # Combina: semântica + episódica recente
    all_memories = memories[:3] + episode_context[:2]

    # Identidade e modelo do usuário
    identity_context = get_identity_context()
    user_context = get_user_context(query=user_input)
    lexicon_context = get_lexicon_context(user_input)

    metadata = state.get("metadata", {})
    metadata["memories"] = all_memories[:4]
    metadata["identity_context"] = identity_context
    metadata["user_context"] = user_context
    metadata["lexicon_context"] = lexicon_context

    obs.emit("MEMORY_RECALL", "recall", {
        "query": user_input[:100],
        "semantic_found": len(memories),
        "episodic_found": len(episode_context),
        "total_injected": len(all_memories[:4]),
        "user_context_found": bool(user_context),
        "identity_fragments": bool(identity_context),
        "lexicon_context_found": bool(lexicon_context),
    })

    return {"metadata": metadata}
