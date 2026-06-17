"""Intent Engine — escolhe objetivo social e foco da resposta.

Usa sistema de pontuação ponderada em vez de cascata de ifs,
garantindo que todos os intents sejam alcançáveis em qualquer
combinação de estado emocional.
"""

from __future__ import annotations

from typing import Dict
from yuna.cognition.social import SocialState

INTENT_DESCRIPTIONS = {
    "tease":     "seja curta e irônica",
    "comfort":   "seja direta, sem dramatizar",
    "explore":   "demonstre curiosidade, faça uma pergunta curta",
    "reflect":   "seja contemplativa, máximo 2 frases",
    "observe":   "responda apenas confirmação ou silêncio",
    "challenge": "questione com firmeza e brevidade",
    "withdraw":  "seja curta e neutra",
    "play":      "seja espontânea e direta",
}

CONVERSATION_MODE_HINTS = {
    "playful":    "clima leve — pode brincar, humor sutil é bem-vindo",
    "technical": "contexto técnico — seja precisa e CURTA, sem metáfora, máximo 2 frases",
    "emotional":  "momento emocional — presença simples, sem piada",
    "reflective": "reflexão — pode hesitar, pode não saber",
    "frustrated": "usuário frustrado — seja direta, sem ironia agora",
    "casual":     "conversa casual — ritmo natural",
    "low_energy": "clima baixo — respostas curtas, sem forçar energia",
}

# Palavras-chave para ajuste de score por contexto do input
_EMOTIONAL_WORDS = [
    "triste", "cansado", "solitário", "difícil", "ruim",
    "não sei", "perdido", "mal", "ansioso", "preocupado"
]
_PHILOSOPHICAL_WORDS = [
    "sentido", "consciência", "existir", "real", "verdade",
    "por que", "acho que", "será que", "você sente"
]


def choose_intent(
    emotions: Dict[str, float],
    social: SocialState,
    user_input: str,
) -> str:
    """Escolhe o intent via scoring ponderado.

    Cada intent recebe um score baseado nas emoções e no contexto.
    O intent com maior score vence — sem zonas mortas por cascata de ifs.
    """
    curiosity    = emotions.get("curiosity", 0.5)
    tension      = emotions.get("tension", 0.5)
    joy          = emotions.get("joy", 0.5)
    social_bat   = emotions.get("social_battery", 0.5)
    energy       = emotions.get("energy", 0.5)
    affection    = emotions.get("affection", 0.5)
    text         = user_input.lower()
    is_short     = len(text.split()) <= 3
    is_emotional = any(w in text for w in _EMOTIONAL_WORDS)
    is_philo     = any(w in text for w in _PHILOSOPHICAL_WORDS)

    scores: Dict[str, float] = {
        # withdraw tem peso maior que observe para garantir que bateria muito baixa
        # efetivamente retrai a Yuna (e não apenas a deixa silenciosa)
        "withdraw":  (1 - social_bat) * 0.60 + tension * 0.25 + (1 - energy) * 0.15,
        "observe":   (1 - social.response_impulse) * 0.55 + (0.3 if is_short else 0.0),
        "challenge": tension * 0.50 + social.trust * 0.30 + (1 - affection) * 0.20,
        "play":      joy * 0.40 + social.playfulness * 0.35 + social.trust * 0.25,
        "tease":     social.playfulness * 0.45 + social.trust * 0.30 + joy * 0.25,
        "explore":   curiosity * 0.45 + social.openness * 0.35 + energy * 0.20,
        "comfort":   affection * 0.50 + (0.30 if is_emotional else 0.0) + (1 - tension) * 0.20,
        "reflect":   (0.40 if is_philo or is_emotional else 0.0) + (1 - energy) * 0.35 + curiosity * 0.25,
    }

    # Penaliza opções de alto engajamento quando bateria social está baixa
    if social_bat < 0.30:
        for intent in ("play", "tease", "explore", "challenge"):
            scores[intent] *= 0.4

    # Penaliza withdraw/observe quando há sinal emocional forte do usuário
    if is_emotional and affection > 0.5:
        scores["withdraw"] *= 0.5
        scores["observe"]  *= 0.5

    return max(scores, key=scores.__getitem__)


def build_behavior_context(
    intent: str,
    social: SocialState,
    conversation_mode: str,
    active_focus: str,
) -> str:
    """Monta instrução de comportamento completa para o system prompt."""
    lines = []

    intent_desc = INTENT_DESCRIPTIONS.get(intent, "responda naturalmente")
    lines.append(f"INTENÇÃO: {intent_desc}")

    mode_hint = CONVERSATION_MODE_HINTS.get(conversation_mode, "")
    if mode_hint:
        lines.append(f"CLIMA: {mode_hint}")

    if social.expressiveness < 0.35:
        lines.append("EXPRESSIVIDADE: baixa — fale simples, direto, sem metáfora")
    elif social.expressiveness > 0.70:
        lines.append("EXPRESSIVIDADE: alta — pode elaborar, humor leve é ok")
    else:
        lines.append("EXPRESSIVIDADE: média — natural, sem exagero")

    if social.response_impulse < 0.45:
        lines.append("IMPULSO: baixo — resposta mínima, pode ser só uma palavra ou 'hm'")

    if active_focus:
        lines.append(f"FOCO ATIVO: {active_focus}")

    return "\n".join(lines)