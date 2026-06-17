"""Camada de cognição social — deriva estado relacional e expressividade."""

from __future__ import annotations

from typing import Dict


class SocialState:
    # Cap de expressividade: evita que Yuna fique excessivamente elaborada
    # mesmo em estados de alta energia + alta intimidade simultâneos.
    # 0.75 calibrado para manter o estilo direto definido na persona.
    _EXPRESSIVENESS_CAP = 0.75

    def __init__(self, emotions: Dict[str, float]) -> None:
        affection     = emotions.get("affection", 0.5)
        tension       = emotions.get("tension", 0.5)
        joy           = emotions.get("joy", 0.5)
        curiosity     = emotions.get("curiosity", 0.5)
        social_battery = emotions.get("social_battery", 0.5)
        energy        = emotions.get("energy", 0.5)
        intimacy      = emotions.get("intimacy", 0.5)
        defensiveness = emotions.get("defensiveness", 0.5)

        self.trust: float        = affection * 0.5 + (1 - tension) * 0.3 + intimacy * 0.2
        self.intimacy: float     = intimacy * 0.6 + affection * 0.3 + social_battery * 0.1
        self.playfulness: float  = joy * 0.4 + curiosity * 0.3 + energy * 0.3
        self.openness: float     = curiosity * 0.5 + (1 - defensiveness) * 0.3 + self.trust * 0.2
        self.withdrawal: float   = (1 - social_battery) * 0.5 + tension * 0.3 + (1 - energy) * 0.2

        # Expressividade — controla intensidade da linguagem
        # Alta = metáforas, humor, elaboração
        # Baixa = direto, simples, seco
        # Cap em _EXPRESSIVENESS_CAP para preservar o estilo direto da persona
        raw_expressiveness = (
            energy * 0.3 +
            self.intimacy * 0.25 +
            curiosity * 0.25 +
            joy * 0.2
        )
        self.expressiveness: float = min(raw_expressiveness, self._EXPRESSIVENESS_CAP)

        # Response impulse — disposição para responder
        # Baixo = resposta mínima ou silêncio
        self.response_impulse: float = (
            energy * 0.35 +
            social_battery * 0.35 +
            curiosity * 0.2 +
            (1 - tension) * 0.1
        )

    def detect_conversation_mode(self, user_input: str) -> str:
        """Detecta o modo da conversa baseado no input e estado social."""
        text = user_input.lower()

        technical_words = [
            "código", "sistema", "api", "função", "implementar", "bug",
            "erro", "latência", "arquitetura", "pipeline", "banco", "dados"
        ]
        emotional_words = [
            "triste", "cansado", "mal", "ansioso", "solitário", "medo",
            "feliz", "amor", "saudade", "preocupado", "difícil"
        ]
        reflective_words = [
            "acho que", "será", "sentido", "consciência", "existir",
            "real", "verdade", "por que", "como você", "você sente"
        ]
        playful_words = [
            "haha", "kkk", "brincando", "zoando", "imagina", "que loucura",
            "mano", "cara", "nossa", "nossa senhora"
        ]
        frustrated_words = [
            "não tá funcionando", "de novo", "sempre", "nunca", "que saco",
            "odeio", "não aguento", "para"
        ]

        if any(w in text for w in frustrated_words):
            return "frustrated"
        if any(w in text for w in emotional_words):
            return "emotional"
        if any(w in text for w in reflective_words):
            return "reflective"
        if any(w in text for w in technical_words):
            return "technical"
        if any(w in text for w in playful_words):
            return "playful"

        if self.playfulness > 0.65 and self.trust > 0.6:
            return "playful"
        if self.withdrawal > 0.6:
            return "low_energy"

        return "casual"

    def interpret_ambiguous(self, text: str) -> str:
        text_lower = text.lower()
        provocations = ["cala boca", "para", "chega", "que saco", "odeio"]
        is_provocation = any(p in text_lower for p in provocations)

        if is_provocation:
            if self.trust > 0.65 and self.playfulness > 0.55:
                return "playful_tease"
            elif self.trust > 0.5:
                return "mild_friction"
            else:
                return "hostility"
        return "neutral"

    def as_dict(self) -> Dict[str, float]:
        return {
            "trust":            round(self.trust, 3),
            "intimacy":         round(self.intimacy, 3),
            "playfulness":      round(self.playfulness, 3),
            "openness":         round(self.openness, 3),
            "withdrawal":       round(self.withdrawal, 3),
            "expressiveness":   round(self.expressiveness, 3),
            "response_impulse": round(self.response_impulse, 3),
        }