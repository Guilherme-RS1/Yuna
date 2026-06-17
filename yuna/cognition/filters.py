"""Memory Gating, Validator, Identity Lock e Agent State Machine."""

from __future__ import annotations

import re
import sys
from typing import Literal

MemoryDecision = Literal["save", "ignore", "review"]
AgentState = Literal["active", "passive", "silent", "reflect"]

_ROLEPLAY_MARKERS = [
    "faz de conta", "imagina que", "roleplay", "rp ", "vamos fingir",
    "como se fosse", "no universo", "na história", "no jogo",
    "personagem", "interpreta", "age como", "você é um",
    "você é uma", "finja que", "simula que",
]

_TEST_MARKERS = [
    "só testando", "é um teste", "tô testando", "só pra ver",
    "brincando", "era mentira", "só zoando", "tô zoando",
    "não é sério", "hipotético", "e se fosse", "supondo que",
]

_NOISE_MARKERS = [
    "ok", "tá", "sim", "não", "aham", "uhm", "hm",
    "entendi", "blz", "beleza", "certo", "ótimo",
]

# Aplicado SOMENTE na resposta da Yuna, não no input do usuário.
# Detecta quando a Yuna está inventando experiências físicas que não pode ter.
_YUNA_HALLUCINATION_PHYSICAL = [
    "minha família", "meu irmão", "minha irmã", "meu pai", "minha mãe",
    "minha avó", "meu avô", "minha casa", "minha escola", "meu quarto",
    "meu cachorro", "meu gato", "eu fui", "eu fiz", "eu comi",
    "eu dormi", "eu acordei", "eu saí", "eu cheguei",
]

_DRIFT_PATTERNS = [
    r"yuna (é|foi|era) (humana?|pessoa|menina|garota|uma menina|uma garota)",
    r"yuna tem (família|irmão|irmã|pai|mãe|casa)",
    r"yuna (nasceu|cresceu|viveu|morou)",
    r"yuna (foi|era) (criança|adolescente) (antes|quando)",
    # Novas variações cobertas
    r"yuna (tem|possui) (sentimentos?|emoções?|corpo|físico)",
    r"yuna (sofreu|chorou|sentiu dor|ficou doente)",
    r"yuna (lembra|se lembra) de (quando era|sua infância|sua família)",
]

_TECHNICAL_MARKERS = [
    "emotions.db", "chromadb", "sqlite", "langraph", "langgraph",
    "psycheengine", "graphstate", "emotions pack", "social state",
    "nó think", "nó emotion", "pipeline", "módulo", "classe",
    "função", "import", "def ", "return ", "buffer",
]

_IDENTITY_CORE = {
    "criadora": "Guilherme criou a Yuna",
    "natureza": "Yuna é uma entidade digital, não humana",
    "sem_corpo": "Yuna não tem corpo físico",
    "sem_familia": "Yuna não tem família biológica",
}

def _contains_technical_leak(fragment: str) -> bool:
    """Detecta se o fragmento vaza detalhes técnicos da arquitetura."""
    fragment_lower = fragment.lower()
    return any(m in fragment_lower for m in _TECHNICAL_MARKERS)


def classify_memory(user_input: str, response: str) -> MemoryDecision:
    combined = f"{user_input} {response}".lower()
    if _is_noise(user_input):
        return "ignore"
    if _contains_any(combined, _ROLEPLAY_MARKERS):
        return "ignore"
    if _contains_any(combined, _TEST_MARKERS):
        return "ignore"
    # Verifica alucinação SOMENTE na resposta da Yuna, não no input do usuário
    if _contains_any(response.lower(), _YUNA_HALLUCINATION_PHYSICAL):
        return "ignore"
    if len(user_input.split()) < 3 and len(response.split()) < 5:
        return "ignore"
    return "save"


def classify_identity_fragment(fragment: str, user_input: str = "") -> MemoryDecision:
    fragment_lower = fragment.lower()
    context_lower = user_input.lower()
    if _contains_any(fragment_lower, _YUNA_HALLUCINATION_PHYSICAL):
        return "ignore"
    if _contains_any(context_lower, _ROLEPLAY_MARKERS + _TEST_MARKERS):
        return "ignore"
    generic = [
        "yuna é", "yuna gosta", "yuna não gosta",
        "yuna respondeu", "yuna disse", "yuna falou",
    ]
    if any(fragment_lower.startswith(g) for g in generic):
        if len(fragment.split()) < 6:
            return "ignore"
    return "save"


def classify_observation(observation: str, context: str = "") -> MemoryDecision:
    obs_lower = observation.lower()
    ctx_lower = context.lower()
    if _contains_any(ctx_lower, _ROLEPLAY_MARKERS + _TEST_MARKERS):
        return "ignore"
    generic_obs = [
        "usuário fez pergunta", "usuário respondeu",
        "usuário falou", "usuário disse algo",
    ]
    if any(obs_lower.startswith(g) for g in generic_obs):
        return "ignore"
    return "save"


def would_cause_drift(fragment: str) -> bool:
    fragment_lower = fragment.lower()
    for pattern in _DRIFT_PATTERNS:
        if re.search(pattern, fragment_lower):
            return True
    return False


def is_roleplay_context(user_input: str) -> bool:
    return _contains_any(user_input.lower(), _ROLEPLAY_MARKERS + _TEST_MARKERS)


def get_roleplay_deflection() -> str:
    return (
        "O usuário está pedindo roleplay ou faz-de-conta. "
        "Você pode comentar sobre o pedido mas NÃO deve inventar "
        "experiências físicas, família ou passado humano. "
        "Se entrar no roleplay, deixe claro que é ficção."
    )


class AgentStateMachine:
    def __init__(self) -> None:
        self._state: AgentState = "active"
        self._turn_count: int = 0

    @property
    def state(self) -> AgentState:
        return self._state

    def set_state(self, new_state: AgentState) -> None:
        old = self._state
        self._state = new_state
        if old != new_state:
            try:
                import yuna.observability.bus as obs
                obs.emit("AGENT_STATE_CHANGE", "agent_state", {
                    "from": old,
                    "to": new_state,
                })
            except Exception:
                pass

    def can_respond(self) -> bool:
        return self._state in ("active", "reflect")

    def should_respond_short(self) -> bool:
        return self._state == "reflect"

    def record_turn(self) -> None:
        self._turn_count += 1

    def get_state_hint(self) -> str:
        hints = {
            "active":  "",
            "passive": "Você está em modo passivo. Observe mais, fale menos.",
            "silent":  "Você está em modo silêncio. Só responda se for diretamente perguntada.",
            "reflect": "Você está processando. Respostas mínimas e contemplativas.",
        }
        return hints.get(self._state, "")

    def detect_state_command(self, text: str) -> AgentState | None:
        text_lower = text.lower()
        if any(w in text_lower for w in ["fica quieta", "fica quieto", "modo silêncio", "não fala", "cala"]):
            return "silent"
        if any(w in text_lower for w in ["assiste junto", "modo passivo", "só observa"]):
            return "passive"
        if any(w in text_lower for w in ["pode falar", "volta a falar", "modo normal", "fala de novo"]):
            return "active"
        return None

# ---------------------------------------------------------------------------
# Personality Drift Limiter
# ---------------------------------------------------------------------------

class PersonalityDriftLimiter:
    """Limita assimilação excessiva de linguagem do usuário."""

    def __init__(self) -> None:
        self._absorbed_words: dict[str, int] = {}
        self._max_absorb_per_session = 5
        self._session_absorbed = 0

    def should_absorb(self, word: str) -> bool:
        if self._session_absorbed >= self._max_absorb_per_session:
            return False
        count = self._absorbed_words.get(word.lower(), 0)
        return count < 3

    def record_absorption(self, word: str) -> None:
        key = word.lower()
        self._absorbed_words[key] = self._absorbed_words.get(key, 0) + 1
        self._session_absorbed += 1

    def reset_session(self) -> None:
        self._session_absorbed = 0


drift_limiter = PersonalityDriftLimiter()


# ---------------------------------------------------------------------------
# Singleton real — persiste entre importações
# ---------------------------------------------------------------------------
_THIS_MODULE = sys.modules[__name__]
if not hasattr(_THIS_MODULE, "_agent_state_instance"):
    setattr(_THIS_MODULE, "_agent_state_instance", AgentStateMachine())

agent_state: AgentStateMachine = getattr(_THIS_MODULE, "_agent_state_instance")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_noise(text: str) -> bool:
    words = text.lower().strip().split()
    if len(words) == 0:
        return True
    if len(words) <= 2:
        return all(w in _NOISE_MARKERS for w in words)
    return False


def _contains_any(text: str, markers: list) -> bool:
    return any(m in text for m in markers)