"""Módulo de inteligência emocional da Yuna.

Implementa a classe :class:`PsycheEngine` que gerencia nove eixos
emocionais (joy, tension, intimacy, energy, affection, defensiveness,
curiosity, social_battery, confidence). Cada eixo varia entre ``0.0`` e
``1.0`` e tende ao *baseline* (valor de equilíbrio) através de um
processo de decaimento exponencial, conforme descrito no
``ARCHITECTURE.md``.

O motor de psicologia persiste seu estado dentro do ``GraphState`` –
campo opcional ``emotions`` – permitindo que outras partes do sistema
leiam e modifiquem o estado emocional de forma desacoplada.
"""

from __future__ import annotations

import math
import time
from typing import Dict, Mapping

from yuna.core.schemas import GraphState
from yuna.core.constants import (
    EMOTIONS,
    EMOTION_WEIGHTS,
    DECAY_RATES,
    BASELINE_EMOTION_VALUE,
)
from yuna.services.database import init_db, load_state, save_state

__all__ = ["PsycheEngine"]


def _clamp(value: float, min_value: float = 0.0, max_value: float = 1.0) -> float:
    """Garante que *value* permaneça dentro dos limites ``[min_value, max_value]``.

    A função é usada para manter as emoções dentro do intervalo válido.
    """

    return max(min_value, min(max_value, value))


class PsycheEngine:
    """Gerencia o estado emocional da Yuna.

    A classe mantém um dicionário interno ``_state`` contendo o valor
    atual de cada eixo emocional. O método :meth:`update` aplica mudanças
    (positivas ou negativas) ponderadas pelos ``EMOTION_WEIGHTS``. O
    método :meth:`decay` simula a homeostase, aproximando cada emoção do
    ``BASELINE_EMOTION_VALUE`` usando decaimento exponencial com as
    taxas definidas em ``DECAY_RATES``.

    O estado pode ser persistido em um ``GraphState`` através do método
    :meth:`persist`, que grava o dicionário de emoções no campo
    ``emotions``.
    """

    def __init__(self, graph_state: GraphState | None = None) -> None:
        """Inicializa o motor.

        O estado emocional é carregado do banco SQLite. Caso o banco ainda
        não exista, ``init_db`` cria a estrutura com valores de baseline.
        Em seguida, calcula‑se o tempo decorrido desde a última
        interação (``last_interaction_timestamp``) e aplica‑se o decaimento
        exponencial antes de qualquer outra atualização.
        """

        # Garantir que o banco esteja pronto.
        init_db()
        loaded = load_state()
        # Estado interno – cópia para evitar mutação inesperada.
        self._state: Dict[str, float] = dict(loaded["emotions"])
        # Timestamp interno da última atualização.
        self._last_timestamp: int = int(loaded["last_interaction_timestamp"])
        # Aplicar decaimento baseado no delta de tempo.
        now = int(time.time())
        delta_seconds = max(0, now - self._last_timestamp)
        if delta_seconds:
            self.decay(delta_seconds)
        # Atualizar timestamp interno para o momento atual.
        self._last_timestamp = now

    # ---------------------------------------------------------------------
    # API pública
    # ---------------------------------------------------------------------
    def update(self, changes: Mapping[str, float]) -> None:
        """Aplica alterações emocionais.

        ``changes`` mapeia o nome da emoção para um delta bruto. O delta
        é multiplicado pelo peso correspondente em ``EMOTION_WEIGHTS`` e
        então somado ao estado atual, sendo limitado ao intervalo ``[0, 1]``.
        """

        for emotion, delta in changes.items():
            if emotion not in EMOTIONS:
                # Ignora emoções desconhecidas para manter robustez.
                continue
            weight = EMOTION_WEIGHTS.get(emotion, 1.0)
            new_value = _clamp(self._state[emotion] + delta * weight)
            self._state[emotion] = new_value

    def apply_stimulus(self, stimulus: Mapping[str, float]) -> None:
        """Aplica estímulos emocionais já interpretados pelo sistema cognitivo."""

        self.update(stimulus)
        self._last_timestamp = int(time.time())

    def decay(self, seconds: float) -> None:
        """Aplica decaimento exponencial a todas as emoções.

        Cada emoção converge para ``BASELINE_EMOTION_VALUE`` de acordo
        com a taxa especificada em ``DECAY_RATES``. O cálculo usa a
        fórmula ``target + (current - target) * exp(-rate * t)``.
        """

        if seconds <= 0:
            return
        for emotion in EMOTIONS:
            rate = DECAY_RATES.get(emotion, 0.0)
            current = self._state[emotion]
            # Exponencialmente aproxima ao baseline.
            new_value = BASELINE_EMOTION_VALUE + (current - BASELINE_EMOTION_VALUE) * math.exp(-rate * seconds)
            self._state[emotion] = _clamp(new_value)

    def persist(self, graph_state: GraphState | None = None) -> None:
        """Persiste o estado emocional.

        Se ``graph_state`` for fornecido, o dicionário de emoções também é
        inserido nele (mantendo compatibilidade com a versão anterior).
        Em seguida, o estado completo é salvo no banco SQLite.
        """

        if graph_state is not None:
            graph_state["emotions_pack"] = dict(self._state)
        # Salvar no SQLite.
        save_state(self._state, self._last_timestamp)

    # ---------------------------------------------------------------------
    # Acesso ao estado interno (útil para testes e depuração)
    # ---------------------------------------------------------------------
    @property
    def state(self) -> Dict[str, float]:
        """Retorna uma cópia do estado emocional atual."""

        return dict(self._state)

    def get_emotions_pack(self) -> Dict[str, float]:
        """Retorna o dicionário de emoções pronto para ser usado como metadado.

        Este método será consumido pelo nó ``think`` para incluir o humor
        no ``metadata`` enviado ao LLM.
        """

        return self.state
