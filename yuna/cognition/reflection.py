"""Reflection Engine — consolida experiências ao fim de cada sessão.

Roda quando o usuário encerra a conversa.
Analisa o que aconteceu e extrai:
- experiências afetivas (momentos que importaram)
- padrões do usuário observados
- mudanças na relação
- identidade relevante da Yuna

Isso transforma conversas em memória emocional real.
"""

from __future__ import annotations

import yuna.observability.bus as obs

from typing import Dict

from yuna.memory.buffer import buffer
from yuna.cognition.identity import save_identity_candidate
from yuna.cognition.user_model import save_observation
from yuna.cognition.filters import classify_observation, classify_identity_fragment, would_cause_drift
from yuna.services.llm import invoke


_EXPERIENCE_SYSTEM = """Você é o sistema de reflexão da Yuna.
Analise a conversa e extraia experiências relevantes.

Retorne APENAS linhas no formato abaixo, uma por linha:
EXPERIENCE: <momento afetivo importante desta conversa>
USER: <padrão ou preferência observada sobre o usuário>
IDENTITY: <algo sobre a Yuna que emergiu nesta conversa>

Máximo 2 de cada tipo.
Se não encontrou nada relevante de um tipo, omita.
Seja específico e concreto. Nada genérico.

Exemplos válidos:
EXPERIENCE: conversa sobre consciência gerou curiosidade genuína
USER: usuário interrompe quando fica animado com o assunto
IDENTITY: Yuna demonstrou conforto ao discutir temas técnicos
USER: usuário valoriza respostas curtas e diretas
EXPERIENCE: momento de silêncio após "estou cansado" foi natural

Exemplos INVÁLIDOS:
EXPERIENCE: houve uma conversa (genérico demais)
USER: usuário fez perguntas (óbvio)
IDENTITY: Yuna é debachada (instrução, não emergência)"""


def run_reflection(emotions: Dict[str, float] | None = None) -> None:
    """Executa reflexão ao fim da sessão.

    Parameters
    ----------
    emotions:
        Estado emocional final da sessão.
    """
    messages = buffer.get_all()

    if len(messages) < 4:
        return

    conversation = "\n".join(
        f"{m['role'].upper()}: {m['content']}"
        for m in messages[-20:]
    )

    emotion_context = ""
    if emotions:
        dominant = max(emotions, key=emotions.__getitem__)
        emotion_context = f"\nEstado emocional dominante da sessão: {dominant} ({emotions[dominant]:.2f})"

    prompt = f"CONVERSA DA SESSÃO:{emotion_context}\n\n{conversation}"

    try:
        result = invoke(prompt, system=_EXPERIENCE_SYSTEM)

        if not result or result.strip().upper() == "NADA":
            return

        lines = [line.strip() for line in result.strip().split("\n") if line.strip()]

        experience_count = 0
        user_obs_count = 0
        identity_count = 0

        for line in lines:
            if line.startswith("EXPERIENCE:"):
                fragment = line.replace("EXPERIENCE:", "").strip()
                if fragment and len(fragment) > 10:
                    save_identity_candidate(fragment, category="experience")
                    experience_count += 1

            elif line.startswith("USER:"):
                observation = line.replace("USER:", "").strip()
                if observation and len(observation) > 10:
                    decision = classify_observation(observation)
                    if decision == "save":
                        save_observation(observation, category="behavior")
                        user_obs_count += 1

            elif line.startswith("IDENTITY:"):
                fragment = line.replace("IDENTITY:", "").strip()
                if fragment and len(fragment) > 10:
                    if not would_cause_drift(fragment):
                        decision = classify_identity_fragment(fragment)
                        if decision == "save":
                            save_identity_candidate(fragment, category="self_discovery")
                            identity_count += 1

        obs.emit("REFLECTION_RESULT", "reflection", {
            "experiences_extracted": experience_count,
            "user_observations": user_obs_count,
            "identity_fragments": identity_count,
            "session_messages": len(messages),
        })

    except Exception as e:
        print(f"\n  [REFLECTION] erro: {e}")


def summarize_relationship() -> str:
    """Gera resumo do relacionamento atual — usado em debug."""
    from yuna.cognition.user_model import get_all_observations
    observations = get_all_observations()

    if not observations:
        return "Nenhuma observação acumulada ainda."

    lines = [f"- {o['observation']}" for o in observations[:10]]
    return "MODELO DO USUÁRIO:\n" + "\n".join(lines)
