"""Nó PERSIST — salva no Episodic Buffer com salience calculada."""

from __future__ import annotations

import uuid
import yuna.observability.bus as obs

from typing import Dict, Any

from yuna.memory.episodic import add_episode, compute_salience
from yuna.memory.buffer import buffer
from yuna.cognition.lexicon import observe_language
from yuna.services.phonetic.manager import process_for_tracking


def persist(state: Dict[str, Any]) -> Dict[str, Any]:
    user_input = state.get("user_input", "")
    response = state.get("response", "")
    emotions = state.get("emotions_pack", {})
    metadata = state.get("metadata", {})
    intent = metadata.get("intent", "")
    focus = metadata.get("active_focus", "")

    buffer.add("user", user_input)
    buffer.add("assistant", response)

    # Calcula salience antes de decidir onde salvar
    salience = compute_salience(user_input, response, emotions)

    # Salva no Episodic Buffer — consolidação acontece em background
    episode_id = str(uuid.uuid4())
    add_episode(
        episode_id=episode_id,
        user_input=user_input,
        response=response,
        emotions=emotions,
        intent=intent,
        focus=focus,
        salience=salience,
    )

    process_for_tracking(f"{user_input} {response}")
    learned_terms = observe_language(user_input, response)

    obs.emit("MEMORY_SAVED", "persist", {
        "episode_id": episode_id,
        "salience": salience,
        "buffer_size": len(buffer.get_all()),
        "destination": "episodic",
        "lexicon_terms_learned": learned_terms,
    })

    return {}
