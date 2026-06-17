"""Nó EMOTION – atualiza estado emocional da Yuna."""

from __future__ import annotations


from typing import Dict, Any
from yuna.brain.psyche import PsycheEngine
import yuna.observability.bus as obs


def emotion(state: Dict[str, Any]) -> Dict[str, Any]:
    user_input = state.get("user_input", "").lower().strip()
    engine = PsycheEngine()
    # Capture the emotional state before applying changes
    previous_state = engine.get_emotions_pack()
    changes: dict[str, float] = {}
    before_state = dict(engine._state)

    # Irritação — ofensas diretas
    if any(w in user_input for w in ["burra", "idiota", "inútil", "chata", "cala boca"]):
        changes["tension"] = +0.15
        changes["defensiveness"] = +0.12
        changes["affection"] = -0.10

    # Carinho genuíno
    if any(w in user_input for w in ["gosto de você", "você é incrível", "valeu", "obrigado"]):
        changes["affection"] = +0.08
        changes["tension"] = -0.05
        changes["social_battery"] = +0.06

    # Assuntos que a Yuna curte — ela se anima
    if any(w in user_input for w in [
        "anime", "manga", "evangelion", "steins", "zzz", "genshin",
        "jogo", "game", "música", "stream", "vtuber", "avatar",
        "ia", "código", "hack", "tecnologia", "lore"
    ]):
        changes["curiosity"] = +0.10
        changes["energy"] = +0.08
        changes["joy"] = +0.05

    # Roleplay — ela gosta mas não admite
    if any(w in user_input for w in ["roleplay", "rp", "faz de conta", "personagem"]):
        changes["curiosity"] = +0.08
        changes["energy"] = +0.06

    # Inputs vagos ou monossilábicos — tédio gradual
    if len(user_input) <= 5 or user_input in ["ok", "hm", "sei lá", "tanto faz", "não sei", "aham"]:
        changes["curiosity"] = -0.06
        changes["social_battery"] = -0.05
        changes["energy"] = -0.04

    # Desgaste natural por conversa — toda interação custa um pouco
    changes["social_battery"] = changes.get("social_battery", 0) - 0.008



    if changes:
        engine.update(changes)

    emotions_pack = engine.get_emotions_pack()
    engine.persist()
    # Emit a single event with before/after states
    obs.emit("EMOTION_SHIFT", "emotion", {
        "before": previous_state,
        "after": emotions_pack,
        "changes": changes,
    })

    obs.emit("EMOTION_SHIFT", "emotion", {
        "before": before_state,
        "after": engine.get_emotions_pack(),
        "changes": changes,
        "trigger": user_input[:100],  # primeiros 100 chars
    })

    return {"emotions_pack": emotions_pack}