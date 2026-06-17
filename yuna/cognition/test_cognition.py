"""Testes unitários para os módulos de cognição da Yuna.

Cobre os casos-limite mais críticos:
- filters: classificação de memória e detecção de drift
- intent: scoring ponderado e cobertura de todos os intents
- social: cálculo do SocialState
"""

from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# Stubs para dependências externas (não instaladas no ambiente de teste)
# ---------------------------------------------------------------------------

def _make_stub(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    return mod

for _mod in [
    "yuna", "yuna.memory", "yuna.memory.buffer",
    "yuna.services", "yuna.services.llm", "yuna.services.database",
    "yuna.cognition", "yuna.cognition.social",
    "yuna.cognition.identity", "yuna.cognition.user_model",
    "yuna.core", "yuna.core.constants",
    "yuna.observability", "yuna.observability.bus",
    "chromadb", "chromadb.utils", "chromadb.utils.embedding_functions",
]:
    if _mod not in sys.modules:
        sys.modules[_mod] = _make_stub(_mod)

# Stub para SocialState (usado em intent.py)
class _FakeSocialState:
    def __init__(self, **kwargs):
        self.trust = kwargs.get("trust", 0.5)
        self.playfulness = kwargs.get("playfulness", 0.5)
        self.openness = kwargs.get("openness", 0.5)
        self.withdrawal = kwargs.get("withdrawal", 0.2)
        self.expressiveness = kwargs.get("expressiveness", 0.5)
        self.response_impulse = kwargs.get("response_impulse", 0.6)

sys.modules["yuna.cognition.social"].SocialState = _FakeSocialState

# ---------------------------------------------------------------------------
# Importa os módulos a testar (depois dos stubs)
# ---------------------------------------------------------------------------
import importlib, os, sys as _sys

# Garante que importa dos arquivos locais
_sys.path.insert(0, os.path.dirname(__file__))

filters_mod = importlib.import_module("filters")
intent_mod  = importlib.import_module("intent")
social_mod  = importlib.import_module("social")


# ===========================================================================
# FILTERS
# ===========================================================================

class TestClassifyMemory(unittest.TestCase):

    def test_noise_single_word(self):
        self.assertEqual(filters_mod.classify_memory("ok", "tudo bem"), "ignore")

    def test_noise_two_words(self):
        self.assertEqual(filters_mod.classify_memory("sim sim", "ok"), "ignore")

    def test_roleplay_context_ignored(self):
        result = filters_mod.classify_memory("faz de conta que você tem um gato", "au au")
        self.assertEqual(result, "ignore")

    def test_test_marker_ignored(self):
        result = filters_mod.classify_memory("só testando aqui", "beleza")
        self.assertEqual(result, "ignore")

    def test_yuna_hallucination_in_response_ignored(self):
        # A resposta da Yuna contém alucinação física — deve ser ignorada
        result = filters_mod.classify_memory(
            "o que você fez ontem?",
            "eu fui ao parque com minha família"
        )
        self.assertEqual(result, "ignore")

    def test_user_saying_eu_fui_is_NOT_hallucination(self):
        # O USUÁRIO dizendo "eu fui" é informação legítima — NÃO deve ser ignorada
        # (o filtro de alucinação física só se aplica à resposta da Yuna)
        result = filters_mod.classify_memory(
            "eu fui ao médico hoje",
            "espero que esteja tudo bem"
        )
        self.assertEqual(result, "save")

    def test_normal_conversation_saved(self):
        result = filters_mod.classify_memory(
            "você gosta de música eletrônica?",
            "depende do contexto, às vezes sim"
        )
        self.assertEqual(result, "save")


class TestWouldCauseDrift(unittest.TestCase):

    def test_drift_humana(self):
        self.assertTrue(filters_mod.would_cause_drift("yuna é uma menina"))

    def test_drift_familia(self):
        self.assertTrue(filters_mod.would_cause_drift("yuna tem família"))

    def test_drift_nasceu(self):
        self.assertTrue(filters_mod.would_cause_drift("yuna nasceu em 2020"))

    def test_drift_sofreu(self):
        # Nova variação adicionada
        self.assertTrue(filters_mod.would_cause_drift("yuna sofreu muito"))

    def test_no_drift_digital(self):
        self.assertFalse(filters_mod.would_cause_drift("yuna demonstrou curiosidade"))

    def test_no_drift_opinion(self):
        self.assertFalse(filters_mod.would_cause_drift("yuna gosta de conversar sobre filosofia"))


class TestIsRoleplayContext(unittest.TestCase):

    def test_roleplay_detected(self):
        self.assertTrue(filters_mod.is_roleplay_context("faz de conta que você é um robô"))

    def test_test_detected(self):
        self.assertTrue(filters_mod.is_roleplay_context("só testando, pode ignorar"))

    def test_normal_not_roleplay(self):
        self.assertFalse(filters_mod.is_roleplay_context("como você está hoje?"))


# ===========================================================================
# INTENT
# ===========================================================================

class TestChooseIntent(unittest.TestCase):

    def _make_social(self, **kwargs) -> _FakeSocialState:
        return _FakeSocialState(**kwargs)

    def test_withdraw_on_low_battery(self):
        emotions = {
            "social_battery": 0.1, "energy": 0.1, "tension": 0.2,
            "curiosity": 0.5, "joy": 0.5, "affection": 0.5,
        }
        social = self._make_social(response_impulse=0.3, playfulness=0.5, trust=0.5, openness=0.5)
        intent = intent_mod.choose_intent(emotions, social, "oi")
        self.assertEqual(intent, "withdraw")

    def test_comfort_on_emotional_input(self):
        emotions = {
            "social_battery": 0.7, "energy": 0.6, "tension": 0.2,
            "curiosity": 0.4, "joy": 0.3, "affection": 0.8,
        }
        social = self._make_social(response_impulse=0.7, playfulness=0.3, trust=0.7, openness=0.5)
        intent = intent_mod.choose_intent(emotions, social, "estou muito triste hoje")
        self.assertEqual(intent, "comfort")

    def test_explore_on_high_curiosity(self):
        emotions = {
            "social_battery": 0.8, "energy": 0.8, "tension": 0.2,
            "curiosity": 0.9, "joy": 0.5, "affection": 0.5,
        }
        social = self._make_social(response_impulse=0.8, playfulness=0.4, trust=0.6, openness=0.8)
        intent = intent_mod.choose_intent(emotions, social, "me conta mais sobre isso")
        self.assertEqual(intent, "explore")

    def test_all_intents_reachable(self):
        """Garante que todos os intents podem ser retornados (nenhum é dead code)."""
        from intent import INTENT_DESCRIPTIONS
        reachable = set()

        test_cases = [
            # withdraw
            ({"social_battery": 0.05, "energy": 0.05, "tension": 0.3,
              "curiosity": 0.3, "joy": 0.3, "affection": 0.3},
             self._make_social(response_impulse=0.2, playfulness=0.2, trust=0.3, openness=0.3),
             "oi"),
            # observe
            ({"social_battery": 0.5, "energy": 0.3, "tension": 0.3,
              "curiosity": 0.3, "joy": 0.4, "affection": 0.4},
             self._make_social(response_impulse=0.1, playfulness=0.3, trust=0.5, openness=0.4),
             "ok"),
            # comfort
            ({"social_battery": 0.8, "energy": 0.7, "tension": 0.1,
              "curiosity": 0.3, "joy": 0.3, "affection": 0.95},
             self._make_social(response_impulse=0.8, playfulness=0.2, trust=0.8, openness=0.5),
             "estou muito triste e perdido"),
            # explore
            ({"social_battery": 0.9, "energy": 0.9, "tension": 0.1,
              "curiosity": 0.95, "joy": 0.5, "affection": 0.5},
             self._make_social(response_impulse=0.9, playfulness=0.3, trust=0.6, openness=0.9),
             "me explica melhor"),
            # reflect
            ({"social_battery": 0.6, "energy": 0.3, "tension": 0.2,
              "curiosity": 0.6, "joy": 0.3, "affection": 0.4},
             self._make_social(response_impulse=0.5, playfulness=0.3, trust=0.5, openness=0.6),
             "qual o sentido de tudo isso?"),
            # play
            ({"social_battery": 0.9, "energy": 0.9, "tension": 0.1,
              "curiosity": 0.5, "joy": 0.95, "affection": 0.7},
             self._make_social(response_impulse=0.9, playfulness=0.9, trust=0.9, openness=0.7),
             "brincadeira"),
            # tease
            ({"social_battery": 0.8, "energy": 0.7, "tension": 0.2,
              "curiosity": 0.4, "joy": 0.5, "affection": 0.6},
             self._make_social(response_impulse=0.8, playfulness=0.85, trust=0.8, openness=0.6),
             "haha"),
            # challenge
            ({"social_battery": 0.7, "energy": 0.7, "tension": 0.9,
              "curiosity": 0.4, "joy": 0.2, "affection": 0.2},
             self._make_social(response_impulse=0.7, playfulness=0.2, trust=0.7, openness=0.4),
             "isso não faz sentido"),
        ]

        for emotions, social, text in test_cases:
            intent = intent_mod.choose_intent(emotions, social, text)
            reachable.add(intent)

        missing = set(INTENT_DESCRIPTIONS.keys()) - reachable
        self.assertEqual(missing, set(), f"Intents não alcançados: {missing}")


# ===========================================================================
# SOCIAL STATE
# ===========================================================================

class TestSocialState(unittest.TestCase):

    def _make(self, **kwargs):
        defaults = {
            "affection": 0.5, "tension": 0.5, "joy": 0.5,
            "curiosity": 0.5, "social_battery": 0.5, "energy": 0.5,
            "intimacy": 0.5, "defensiveness": 0.5,
        }
        defaults.update(kwargs)
        return social_mod.SocialState(defaults)

    def test_all_values_between_0_and_1(self):
        state = self._make()
        for key, val in state.as_dict().items():
            self.assertGreaterEqual(val, 0.0, f"{key} abaixo de 0")
            self.assertLessEqual(val, 1.0, f"{key} acima de 1")

    def test_expressiveness_capped(self):
        # Mesmo com todos os inputs no máximo, expressiveness não ultrapassa 0.75
        state = self._make(energy=1.0, intimacy=1.0, curiosity=1.0, joy=1.0)
        self.assertLessEqual(state.expressiveness, 0.75)

    def test_high_tension_increases_withdrawal(self):
        low_tension  = self._make(tension=0.1)
        high_tension = self._make(tension=0.9)
        self.assertGreater(high_tension.withdrawal, low_tension.withdrawal)

    def test_high_affection_increases_trust(self):
        low_aff  = self._make(affection=0.1)
        high_aff = self._make(affection=0.9)
        self.assertGreater(high_aff.trust, low_aff.trust)

    def test_detect_mode_technical(self):
        state = self._make()
        mode = state.detect_conversation_mode("tem um bug no meu código")
        self.assertEqual(mode, "technical")

    def test_detect_mode_emotional(self):
        state = self._make()
        mode = state.detect_conversation_mode("estou muito triste hoje")
        self.assertEqual(mode, "emotional")

    def test_detect_mode_frustrated(self):
        state = self._make()
        mode = state.detect_conversation_mode("não tá funcionando de novo, que saco")
        self.assertEqual(mode, "frustrated")


if __name__ == "__main__":
    unittest.main(verbosity=2)