"""Nó THINK — orquestrador não bloqueante."""

from __future__ import annotations

# ---------------------------------------------------------------------
# Standard library imports
# ---------------------------------------------------------------------
import time
import re
import threading
from typing import Dict, Any, Iterator

# (Removed stray numbered import block that caused syntax errors)

# ---------------------------------------------------------------------
# Local imports (Yuna services and utilities)
# ---------------------------------------------------------------------
import yuna.observability.bus as obs
from yuna.services import llm
from yuna.services.tts import speak_stream
from yuna.services.vad import tts_started, tts_stopped
from yuna.services.operational import operational
from yuna.memory.buffer import buffer
from yuna.cognition.social import SocialState
from yuna.cognition.intent import choose_intent, build_behavior_context
from yuna.cognition.filters import agent_state, is_roleplay_context, get_roleplay_deflection
from yuna.cognition.compression import compress_if_needed

# Internal caches for event‑driven data with metadata
_vision_cache: str = ""
_vision_cache_meta: dict = {}  # {timestamp, frame_hash}
_last_visual_signature: dict = {}
_web_cache: str = ""
_web_cache_meta: dict = {}
_last_web_request_by_query: dict[str, float] = {}
_grounding_cache: dict = {}
_cache_lock = threading.Lock()
_VISION_TTL_SECONDS = 20.0
_VISION_PASSIVE_TTL_SECONDS = 45.0
_VISION_PROMPT_LIMIT = 900
_VISION_PASSIVE_LIMIT = 280
_SITUATIONAL_ANCHOR_LIMIT = 700
_WEB_CONTEXT_LIMIT = 900
_WEB_REQUEST_DEDUPE_SECONDS = 240.0
_WEB_PENDING_REPLY_TTL_SECONDS = 12.0
_VISION_DETAIL_CHANGE_SCORE = 0.18
_SUSPICIOUS_STT_MIN_TOKEN_LEN = 7
_VISUAL_QUERY_MARKERS = (
    "tela", "vendo", "veja", "vê", "visual", "janela", "print", "screenshot",
    "botão", "botao", "onde está", "onde esta", "aparece", "mostra",
    "código", "codigo", "erro", "terminal", "video", "vídeo", "filme",
    "serie", "série", "jogo", "game", "hud", "menu",
)

_VISUAL_QUERY_MARKERS += (
    "pausado", "tocando", "documento", "assunto", "testes", "dizendo",
    "parece", "tipo de tela", "que tipo",
)

_COMMON_STT_WORDS = {
    "agora", "aqui", "ali", "acho", "bem", "cara", "comigo", "como", "consegue",
    "daqui", "desse", "dessa", "desses", "dessas", "dizer", "entao", "então",
    "esse", "essa", "isso", "jogar", "jogo", "mapa", "meu", "minha", "muito",
    "nao", "não", "para", "porque", "qual", "quando", "quase", "quer", "sabe",
    "sobre", "tela", "voce", "você", "vamos", "vendo", "video", "vídeo",
    "estou", "esta", "está", "tava", "fala", "falando", "coisa", "nome",
    "chefes", "morreu", "energia", "pouca", "hits", "bicho", "speedrun",
}

_WEB_QUERY_MARKERS = (
    "hoje",
    "agora",
    "atual",
    "ultimo",
    "último",
    "recente",
    "noticia",
    "notícia",
    "pesquisa",
    "pesquisar",
    "procura",
    "procurar",
    "busca",
    "buscar",
    "quem ganhou",
    "quem é",
    "quem e",
    "o que aconteceu",
    "quando lançou",
    "quando lanca",
    "quando lança",
    "preco",
    "preço",
)

_WEB_PENDING_REPLIES = (
    "Tô conferindo isso rapidinho; ainda não vou cravar sem a busca.",
    "Deixa eu checar antes de afirmar, porque isso pode ter mudado.",
    "Vou olhar na internet primeiro; melhor não chutar esse dado.",
)


def _event_handler(evt: dict) -> None:
    """Update internal caches based on events emitted on the bus.

    Listens for ``VISION_DATA_UPDATED`` and ``GROUNDING_RESULT_READY`` events.
    """
    event_type = evt.get("event")
    data = evt.get("data", {}) or {}
    if event_type == obs.VISION_DATA_UPDATED:
        description = data.get("description", "")
        visual_state = data.get("visual_state", {})
        global _vision_cache, _vision_cache_meta, _last_visual_signature
        if isinstance(visual_state, dict):
            with _cache_lock:
                current_visual_state = dict(visual_state)
                scene_changed, scene_change_reason = _detect_visual_scene_change(
                    _last_visual_signature,
                    current_visual_state,
                )
                current_visual_state["scene_changed"] = scene_changed
                current_visual_state["scene_change_reason"] = scene_change_reason
                _last_visual_signature = _visual_signature(current_visual_state)
                _vision_cache = _format_visual_state_for_prompt(current_visual_state)
                _vision_cache_meta = {
                    "timestamp": data.get("timestamp"),
                    "frame_hash": data.get("frame_hash"),
                    "visual_state": current_visual_state,
                    "updated_at": time.time(),
                }
        elif isinstance(description, str):
            with _cache_lock:
                _vision_cache = description[:_VISION_PROMPT_LIMIT]
                _vision_cache_meta = {
                    "timestamp": data.get("timestamp"),
                    "frame_hash": data.get("frame_hash"),
                    "visual_state": {},
                    "updated_at": time.time(),
                }
    elif event_type == obs.GROUNDING_RESULT_READY:
        global _grounding_cache
        with _cache_lock:
            _grounding_cache = data
    elif event_type == obs.WEB_SEARCH_UPDATED:
        global _web_cache, _web_cache_meta
        if isinstance(data, dict):
            with _cache_lock:
                _web_cache = _format_web_context_for_prompt(data)
                _web_cache_meta = {
                    "updated_at": time.time(),
                    "web_state": data,
                    "ttl_seconds": float(data.get("ttl_seconds") or 900),
                }

# Register the handler when the module is imported
obs.register_handler(_event_handler)

# Helper functions to retrieve cached data
def _build_vision_context_for_prompt(user_input: str, conversation_mode: str, active_focus: str) -> str:
    """Monta contexto visual com politica de injecao passiva.

    A Yuna recebe um sinal visual curto para consciencia situacional, mas so
    recebe detalhes quando o usuario pede, quando ha mudanca forte ou quando o
    foco da conversa combina com a atividade visual.
    """
    with _cache_lock:
        if not _vision_cache:
            return ""
        age = time.time() - float(_vision_cache_meta.get("updated_at", 0.0))
        visual_state = dict(_vision_cache_meta.get("visual_state") or {})
        cached_text = _vision_cache

    explicit = _is_visual_query(user_input)
    allowed_age = _VISION_PASSIVE_TTL_SECONDS if explicit else _VISION_TTL_SECONDS
    if age > allowed_age:
        if explicit:
            return _truncate_prompt_block(
                "PERCEPCAO VISUAL DESATUALIZADA:\n"
                f"- Ultima atualizacao: ha {age:.0f}s\n"
                "- Use isso com cautela e deixe claro se a informacao pode ter mudado.\n"
                f"{cached_text}",
                _VISION_PROMPT_LIMIT,
            )
        return ""

    detail_reason = _vision_detail_reason(
        visual_state=visual_state,
        user_input=user_input,
        conversation_mode=conversation_mode,
        active_focus=active_focus,
        explicit=explicit,
    )
    if detail_reason:
        return _truncate_prompt_block(
            "PERCEPCAO VISUAL ATUAL:\n"
            f"{cached_text}"
            "\nNOTA: use isso como percepcao presente. Memoria recente pode comparar, mas nao substitui o que esta visivel agora.",
            _VISION_PROMPT_LIMIT,
        )

    if age <= _VISION_PASSIVE_TTL_SECONDS:
        passive = _format_passive_visual_hint(visual_state)
        if passive:
            return passive
    return ""


def _build_situational_anchor_context(user_input: str) -> str:
    """Monta uma ancora curta baseada na tela atual, sem apagar memoria."""
    with _cache_lock:
        if not _vision_cache_meta:
            return ""
        age = time.time() - float(_vision_cache_meta.get("updated_at", 0.0))
        visual_state = dict(_vision_cache_meta.get("visual_state") or {})

    if age > _VISION_PASSIVE_TTL_SECONDS or not visual_state:
        return ""

    activity = str(visual_state.get("activity") or "").lower()
    active_app = str(visual_state.get("active_app") or "").strip()
    window_title = str(visual_state.get("window_title") or "").strip()
    important_text = _string_list(visual_state.get("important_text"))[:4]

    if not _should_emit_situational_anchor(activity, active_app, window_title, important_text, user_input):
        return ""

    topic = _infer_visual_topic(window_title, important_text)
    lines = ["ANCORA SITUACIONAL ATUAL:"]
    if active_app or window_title:
        parts = []
        if activity:
            parts.append(f"atividade={activity}")
        if active_app:
            parts.append(f"app={_truncate_prompt_value(active_app, 70)}")
        if window_title:
            parts.append(f"janela={_truncate_prompt_value(window_title, 150)}")
        lines.append("- " + "; ".join(parts))
    if topic:
        lines.append(f"- assunto provavel pela tela/titulo: {_truncate_prompt_value(topic, 180)}")

    if _looks_like_suspicious_stt(user_input, visual_state):
        lines.append("POSSIVEL STT INSTAVEL:")
        lines.append("- A fala do usuario parece conter termo estranho ou desconexo com a situacao atual.")
        lines.append("- Se nao fizer sentido com a tela/conversa, pergunte curto antes de responder.")

    if important_text:
        lines.append(f"- texto visivel: {'; '.join(important_text)}")
    lines.append("- Trate isto como contexto do que esta acontecendo agora; memoria antiga so serve como comparacao.")

    return _truncate_prompt_block("\n".join(lines), _SITUATIONAL_ANCHOR_LIMIT)


def _build_web_context_for_prompt(user_input: str, situational_anchor: str) -> str:
    with _cache_lock:
        if not _web_cache:
            return ""
        age = time.time() - float(_web_cache_meta.get("updated_at", 0.0))
        ttl = float(_web_cache_meta.get("ttl_seconds", 900))
        cached_text = _web_cache
        web_state = dict(_web_cache_meta.get("web_state") or {})
    if age > ttl:
        return ""
    if not _web_context_matches_turn(web_state, user_input, situational_anchor, age):
        return ""
    return cached_text


def _maybe_request_web_context(user_input: str, situational_anchor: str) -> bool:
    query, reason = _build_web_query(user_input, situational_anchor)
    if not query:
        return False
    normalized = " ".join(query.lower().split())
    now = time.time()
    with _cache_lock:
        last = _last_web_request_by_query.get(normalized, 0.0)
        if now - last < _WEB_REQUEST_DEDUPE_SECONDS:
            return now - last < _WEB_PENDING_REPLY_TTL_SECONDS
        _last_web_request_by_query[normalized] = now
    obs.emit(
        obs.WEB_SEARCH_REQUESTED,
        "think",
        {
            "query": query,
            "reason": reason,
            "user_input": user_input[:160],
        },
    )
    return True


def _build_web_query(user_input: str, situational_anchor: str) -> tuple[str, str]:
    text = user_input.lower()
    if _is_explicit_web_query(text):
        return _clean_web_query(user_input), "pergunta do usuario exige contexto atual ou pesquisa"

    if not situational_anchor:
        return "", ""

    topic_match = re.search(r"assunto provavel pela tela/titulo:\s*(.+)", situational_anchor)
    topic = ""
    if topic_match:
        topic = topic_match.group(1).split("\n", 1)[0].strip()

    if not topic:
        return "", ""

    if _is_visual_query(user_input) or _has_temporal_visual_reference(text) or _looks_like_contextual_followup(text):
        return _clean_web_query(f"{topic} {user_input}"), "pergunta ligada ao contexto visual atual"

    return "", ""


def _is_explicit_web_query(text: str) -> bool:
    return any(marker in text for marker in _WEB_QUERY_MARKERS)


def _looks_like_contextual_followup(text: str) -> bool:
    markers = (
        "qual",
        "quem",
        "onde",
        "por que",
        "porque",
        "nome",
        "sabe",
        "explica",
        "sobre",
        "isso",
        "esse",
        "essa",
        "ele",
        "ela",
    )
    return any(marker in text for marker in markers)


def _clean_web_query(query: str) -> str:
    cleaned = " ".join(str(query or "").split())
    cleaned = re.sub(r"\b(yuna|iona|gui|guilherme)\b[:,]?", "", cleaned, flags=re.IGNORECASE)
    return " ".join(cleaned.split())[:220]


def _web_context_matches_turn(
    web_state: dict[str, Any],
    user_input: str,
    situational_anchor: str,
    age: float,
) -> bool:
    text = user_input.lower()
    if _is_explicit_web_query(text):
        return True
    if age <= 90 and _looks_like_contextual_followup(text):
        return True

    query_tokens = set(_content_tokens(str(web_state.get("query") or "")))
    turn_tokens = set(_content_tokens(f"{user_input} {situational_anchor}"))
    if query_tokens and turn_tokens and query_tokens & turn_tokens:
        return True
    return False


def _should_defer_for_web(user_input: str, web_context: str, web_requested: bool) -> bool:
    if web_context or not web_requested:
        return False
    text = user_input.lower()
    if not _is_explicit_web_query(text):
        return False
    if _is_visual_query(user_input) and not _requires_current_factual_answer(text):
        return False
    return True


def _requires_current_factual_answer(text: str) -> bool:
    factual_markers = (
        "hoje",
        "agora",
        "atual",
        "atualmente",
        "ultimo",
        "último",
        "recente",
        "quem ganhou",
        "quem é",
        "quem e",
        "ceo",
        "preco",
        "preço",
        "noticia",
        "notícia",
        "confere",
        "pesquisa",
        "procura",
        "busca",
    )
    return any(marker in text for marker in factual_markers)


def _pending_web_reply(user_input: str) -> str:
    index = abs(hash(user_input)) % len(_WEB_PENDING_REPLIES)
    return _WEB_PENDING_REPLIES[index]


def _get_grounding_result() -> str:
    """Return the latest grounding result from the internal cache.

    If no result is cached, returns an empty string.
    """
    with _cache_lock:
        if not _grounding_cache:
            return ""
        label = _grounding_cache.get("label")
        x = _grounding_cache.get("x")
        y = _grounding_cache.get("y")
    if label is not None and x is not None and y is not None:
        return f"{label} está em [{x}, {y}]"
    return ""


def _format_web_context_for_prompt(web_state: dict[str, Any]) -> str:
    query = str(web_state.get("query") or "").strip()
    reason = str(web_state.get("reason") or "").strip()
    summary = str(web_state.get("summary") or "").strip()
    provider = str(web_state.get("provider") or "web").strip()
    confidence = _safe_float(web_state.get("confidence"), 0.0)
    updated_at = str(web_state.get("updated_at") or "").strip()
    sources = web_state.get("sources")

    lines = ["CONTEXTO WEB ATUAL:"]
    if query:
        lines.append(f"- busca={_truncate_prompt_value(query, 160)}")
    if reason:
        lines.append(f"- motivo={_truncate_prompt_value(reason, 120)}")
    if summary:
        lines.append(f"- resumo={_truncate_prompt_value(summary, 520)}")
    if isinstance(sources, list) and sources:
        source_lines = []
        for source in sources[:3]:
            if not isinstance(source, dict):
                continue
            title = _truncate_prompt_value(str(source.get("title") or ""), 80)
            url = _truncate_prompt_value(str(source.get("url") or ""), 120)
            if title and url:
                source_lines.append(f"{title} ({url})")
        if source_lines:
            lines.append(f"- fontes={'; '.join(source_lines)}")
    lines.append(f"- provider={provider}; confianca={confidence:.2f}; atualizado={updated_at}")
    lines.append("- Use como contexto factual recente; nao transforme em memoria de personalidade.")
    return _truncate_prompt_block("\n".join(lines), _WEB_CONTEXT_LIMIT)

def _format_visual_state_for_prompt(visual_state: dict[str, Any]) -> str:
    """Formata o estado visual estruturado para um bloco curto de prompt."""
    lines: list[str] = []
    activity = str(visual_state.get("activity") or "unknown")
    active_app = str(visual_state.get("active_app") or "").strip()
    window_title = str(visual_state.get("window_title") or "").strip()
    summary = str(visual_state.get("summary") or "").strip()
    eagle_summary = str(visual_state.get("eagle_summary") or "").strip()
    eagle_activity = str(visual_state.get("eagle_activity") or "").strip()
    confidence = _safe_float(visual_state.get("confidence"), 0.0)
    change_score = _safe_float(visual_state.get("change_score"), 0.0)

    lines.append("AGORA VEJO:")
    now_parts = [f"atividade={activity}"]
    if active_app:
        now_parts.append(f"app={_truncate_prompt_value(active_app, 80)}")
    if window_title:
        now_parts.append(f"janela={_truncate_prompt_value(window_title, 120)}")
    lines.append("- " + "; ".join(now_parts))

    if summary:
        lines.append(f"- {_truncate_prompt_value(summary, 300)}")

    scene_changed = bool(visual_state.get("scene_changed"))
    scene_change_reason = _string_list(visual_state.get("scene_change_reason"))[:3]
    if scene_changed:
        lines.append("MUDANCA DE CENA: sim")
        lines.append("- A tela atual substitui a anterior como evidencia visual.")
        if scene_change_reason:
            lines.append(f"- Motivo: {'; '.join(scene_change_reason)}")

    important_text = _string_list(visual_state.get("important_text"))[:6]
    if important_text:
        lines.append("TEXTO VISIVEL:")
        lines.append(f"- {'; '.join(important_text)}")

    recent_changes = _string_list(visual_state.get("recent_changes"))[:4]

    if eagle_summary and eagle_activity == activity:
        lines.append("POSSO INFERIR:")
        lines.append(f"- {_truncate_prompt_value(eagle_summary, 300)}")

    if recent_changes:
        lines.append("LEMBRANCA/COMPARACAO:")
        lines.append(f"- {'; '.join(recent_changes)}")

    lines.append(f"CONFIANCA: {confidence:.2f}; MUDANCA: {change_score:.2f}")
    return _truncate_prompt_block("\n".join(lines), _VISION_PROMPT_LIMIT)


def _format_passive_visual_hint(visual_state: dict[str, Any]) -> str:
    activity = str(visual_state.get("activity") or "unknown")
    active_app = str(visual_state.get("active_app") or "").strip()
    summary = str(visual_state.get("summary") or "").strip()
    recent_changes = _string_list(visual_state.get("recent_changes"))[:2]

    lines = [
        "PERCEPCAO VISUAL PASSIVA:",
        "- Nao mencione isso a menos que seja naturalmente relevante.",
        f"- Atividade: {activity}",
    ]
    if active_app:
        lines.append(f"- App: {_truncate_prompt_value(active_app, 70)}")
    if summary:
        lines.append(f"- Sinal: {_truncate_prompt_value(summary, 130)}")
    if recent_changes:
        lines.append(f"- Mudancas: {'; '.join(recent_changes)}")
    return _truncate_prompt_block("\n".join(lines), _VISION_PASSIVE_LIMIT)


def _vision_detail_reason(
    *,
    visual_state: dict[str, Any],
    user_input: str,
    conversation_mode: str,
    active_focus: str,
    explicit: bool,
) -> str:
    if explicit:
        return "usuario perguntou ou apontou para algo visual"

    activity = str(visual_state.get("activity") or "").lower()
    change_score = _safe_float(visual_state.get("change_score"), 0.0)
    recent_changes = _string_list(visual_state.get("recent_changes"))
    eagle_summary = str(visual_state.get("eagle_summary") or "").strip()
    eagle_activity = str(visual_state.get("eagle_activity") or "").lower()
    user_lower = user_input.lower()

    if change_score >= _VISION_DETAIL_CHANGE_SCORE and recent_changes and _has_temporal_visual_reference(user_lower):
        return "mudanca visual relevante"
    if (
        eagle_summary
        and eagle_activity == activity
        and any(word in user_lower for word in ("isso", "aquilo", "agora", "aconteceu"))
    ):
        return "visao profunda recente pode resolver referencia ambigua"
    if conversation_mode == "technical" and activity in {"coding", "terminal"}:
        return "conversa tecnica alinhada com tela de codigo ou terminal"
    if active_focus == "jogo" and activity == "game":
        return "foco ativo de jogo alinhado com a tela"
    if active_focus == "técnico" and activity in {"coding", "terminal"}:
        return "foco tecnico alinhado com a tela"
    return ""


def _is_visual_query(user_input: str) -> bool:
    text = user_input.lower()
    return any(marker in text for marker in _VISUAL_QUERY_MARKERS)


def _has_temporal_visual_reference(text: str) -> bool:
    markers = (
        "isso",
        "aquilo",
        "agora",
        "aconteceu",
        "mudou",
        "troquei",
        "apareceu",
        "sumiu",
        "olha",
        "repara",
    )
    return any(marker in text for marker in markers)


def _detect_visual_scene_change(previous: dict[str, str], current: dict[str, Any]) -> tuple[bool, list[str]]:
    if not previous:
        return False, []

    current_signature = _visual_signature(current)
    reasons: list[str] = []
    if previous.get("activity") != current_signature.get("activity"):
        reasons.append("atividade mudou")
    if previous.get("active_app") != current_signature.get("active_app"):
        reasons.append("app mudou")
    if previous.get("window_title") != current_signature.get("window_title"):
        reasons.append("janela mudou")

    return bool(reasons), reasons


def _visual_signature(visual_state: dict[str, Any]) -> dict[str, str]:
    return {
        "activity": str(visual_state.get("activity") or "").strip().lower(),
        "active_app": str(visual_state.get("active_app") or "").strip().lower(),
        "window_title": str(visual_state.get("window_title") or "").strip().lower(),
    }


def _should_emit_situational_anchor(
    activity: str,
    active_app: str,
    window_title: str,
    important_text: list[str],
    user_input: str,
) -> bool:
    combined = " ".join([activity, active_app, window_title, *important_text]).lower()
    if activity in {"video", "game", "browser"}:
        return True
    if any(marker in combined for marker in ("youtube", "twitch", "netflix", "video", "speedrun", "live")):
        return True
    return _has_temporal_visual_reference(user_input.lower()) or _is_visual_query(user_input)


def _infer_visual_topic(window_title: str, important_text: list[str]) -> str:
    candidates = [window_title, *important_text]
    for candidate in candidates:
        topic = _clean_video_title(candidate)
        if topic:
            return topic
    return ""


def _clean_video_title(text: str) -> str:
    cleaned = " ".join(str(text or "").split())
    if not cleaned:
        return ""

    suffixes = (
        " - YouTube",
        " - Google Chrome",
        " - Brave",
        " - Microsoft Edge",
        " - Mozilla Firefox",
    )
    for suffix in suffixes:
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].strip()

    if " - " in cleaned:
        left, right = cleaned.split(" - ", 1)
        if any(marker in right.lower() for marker in ("youtube", "google chrome", "brave", "edge", "firefox")):
            cleaned = left.strip()

    return cleaned


def _looks_like_suspicious_stt(user_input: str, visual_state: dict[str, Any]) -> bool:
    text = user_input.lower().strip()
    if not text:
        return False

    activity = str(visual_state.get("activity") or "").lower()
    window_title = str(visual_state.get("window_title") or "").lower()
    important_text = " ".join(_string_list(visual_state.get("important_text"))).lower()
    anchor_tokens = set(_content_tokens(f"{window_title} {important_text}"))
    tokens = _content_tokens(text)
    if not tokens:
        return False

    rare_tokens = [
        token
        for token in tokens
        if len(token) >= _SUSPICIOUS_STT_MIN_TOKEN_LEN
        and token not in anchor_tokens
        and token not in _COMMON_STT_WORDS
    ]
    anchor_overlap = bool(anchor_tokens & set(tokens))

    if activity in {"video", "browser", "game"} and rare_tokens and not anchor_overlap:
        return True
    if len(rare_tokens) >= 2:
        return True
    if re.search(r"\b[a-z]{4,}\s+a\s+[a-z]{4,}\s+(down|up|shit|shot)\b", text):
        return True
    return False


def _content_tokens(text: str) -> list[str]:
    normalized = text.lower()
    normalized = re.sub(r"[^a-z0-9à-ÿ\s]", " ", normalized)
    tokens = [token for token in normalized.split() if len(token) >= 3]
    return [token for token in tokens if token not in _COMMON_STT_WORDS]


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    cleaned: list[str] = []
    for item in value:
        text = _truncate_prompt_value(str(item), 140)
        if text:
            cleaned.append(text)
    return cleaned


def _safe_float(value: Any, default: float) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(numeric, 1.0))


def _truncate_prompt_value(value: str, max_chars: int) -> str:
    normalized = " ".join(value.split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 3].rstrip() + "..."


def _truncate_prompt_block(value: str, max_chars: int) -> str:
    if len(value) <= max_chars:
        return value
    return value[: max_chars - 3].rstrip() + "..."


def think(state: Dict[str, Any]) -> Dict[str, Any]:
    user_input = state.get("user_input", "")

    # Agent State Machine
    state_command = agent_state.detect_state_command(user_input)
    if state_command:
        agent_state.set_state(state_command)

    agent_state.record_turn()

    if not agent_state.can_respond():
        return {"response": ""}

    state_hint = agent_state.get_state_hint()

    emotions = state.get("emotions_pack", {})
    metadata = state.get("metadata", {})
    persona = metadata.get("persona", "")
    memories = metadata.get("memories", [])
    identity_context = metadata.get("identity_context", "")
    user_context = metadata.get("user_context", "")
    lexicon_context = metadata.get("lexicon_context", "")
    mode = metadata.get("mode", "text")  # noqa: F841
    interrupt_context = metadata.get("interrupt_context", {})
    # ---------------------------------------------------------------------
    # Inicializa system com a persona no topo para evitar UnboundLocalError
    # ---------------------------------------------------------------------
    system = persona
    # ---------------------------------------------------------------------
    
    # ---------------------------------------------------------------------
    # Detecção de pergunta de localização (ex.: "onde está o botão X?")
    # ---------------------------------------------------------------------
    location_match = re.search(r"onde está\s+([^?\n]+)", user_input.lower())
    if location_match:
        # Extrai o rótulo solicitado, removendo pontuação final.
        label = location_match.group(1).strip().rstrip('?.!')
        # Emitir evento para solicitar grounding ao serviço responsável.
        # O serviço GroundingService escuta este evento e processa a consulta.
        try:
            obs.emit(event_type=obs.REQUEST_GROUNDING, source="think", data={"label": label})
        except Exception as exc:  # pragma: no cover
            # Falha ao acionar o grounding não deve interromper o fluxo.
            obs.emit("GROUNDING_QUERY_ERROR", "think", {"error": str(exc), "label": label})

    # ---------------------------------------------------------------------
    # Integração do resultado de grounding (modo águia)
    # ---------------------------------------------------------------------
    grounding_info = _get_grounding_result()
    if grounding_info:
        # Se houver resultado de grounding, responde diretamente sem envolver o LLM.
        print(f"[GROUNDING] Resposta direta: {grounding_info}")
        return {"response": grounding_info}

    # Visão multimodal: extrai o contexto visual dos metadados, limita o
    # tamanho e o anexa ao prompt do LLM. Também emite eventos de
    # observabilidade para depuração e auditoria.
    # ---------------------------------------------------------------------
    
    # Cognitive Compression — se sessão longa, injeta resumo
    compression_summary = compress_if_needed()
    if compression_summary:
        system += f"\n\n{compression_summary}"

    operational_hint = operational.get_awareness_hint()
    social = SocialState(emotions)
    conversation_mode = social.detect_conversation_mode(user_input)
    buffer.update_mode(conversation_mode)
    active_focus = _extract_focus(user_input, buffer.active_focus)
    buffer.update_focus(active_focus)
    intent = choose_intent(emotions, social, user_input)
    behavior_context = build_behavior_context(intent, social, conversation_mode, active_focus)
    vision_context = _build_vision_context_for_prompt(user_input, conversation_mode, active_focus)
    situational_anchor = _build_situational_anchor_context(user_input)
    web_requested = _maybe_request_web_context(user_input, situational_anchor)
    web_context = _build_web_context_for_prompt(user_input, situational_anchor)
    suspicious_stt = "POSSIVEL STT INSTAVEL:" in situational_anchor
    if _should_defer_for_web(user_input, web_context, web_requested):
        reply = _pending_web_reply(user_input)
        obs.emit(
            "WEB_SEARCH_SKIPPED",
            "think",
            {
                "query": user_input[:160],
                "reason": "resposta factual adiada ate contexto web entrar no prompt",
            },
        )
        return {"response": reply}

    # Detecta roleplay
    roleplay_hint = ""
    if is_roleplay_context(user_input):
        roleplay_hint = get_roleplay_deflection()
        obs.emit("ROLEPLAY_DETECTED", "think", {"user_input": user_input[:100]})

    obs.emit("SOCIAL_STATE_COMPUTED", "think", {
        "social_state": social.as_dict(),
        "intent": intent,
        "conversation_mode": conversation_mode,
    })

    obs.emit("THINKING_TRACE", "think", {
        "intent": intent,
        "conversation_mode": conversation_mode,
        "active_focus": active_focus,
        "expressiveness": social.expressiveness,
        "response_impulse": social.response_impulse,
        "memories_used": len(memories),
        "identity_context_present": bool(identity_context),
        "user_context_present": bool(user_context),
        "roleplay_detected": bool(roleplay_hint),
    })

    obs.emit("INTENT_CHOSEN", "think", {
        "intent": intent,
        "conversation_mode": conversation_mode,
        "social_state": social.as_dict(),
    })

    memory_text = ""
    if memories:
        mem_list = "\n".join(f"- {m}" for m in memories)
        memory_text = f"\n\nCONTEXTO ANTERIOR:\n{mem_list}"

    interrupt_hint = ""
    if interrupt_context.get("spoken_so_far"):
        interrupt_hint = (
            f'\n\nVOCÊ FOI INTERROMPIDA. '
            f'Havia dito: "{interrupt_context["spoken_so_far"]}"'
        )

    if identity_context:
        system += f"\n\n{identity_context}"
    if user_context:
        system += f"\n\n{user_context}"
    if lexicon_context:
        system += f"\n\n{lexicon_context}"
    if situational_anchor:
        system += f"\n\n{situational_anchor}"
    if web_context:
        system += f"\n\n{web_context}"
    if vision_context:
        system += f"\n\n{vision_context}"

    system += f"\n\n{behavior_context}"

    if state_hint:
        system += f"\n\n{state_hint}"
    if roleplay_hint:
        system += f"\n\nATENÇÃO: {roleplay_hint}"
    if operational_hint:
        system += f"\n\n{operational_hint}"
    if interrupt_hint:
        system += interrupt_hint
    if memory_text and not suspicious_stt:
        system += memory_text

    history = buffer.get_last(6)
    history_text = ""
    if history:
        lines = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history)
        history_text = f"\n\n[CONVERSA RECENTE:\n{lines}]\n\n"

    visual_prompt_text = ""
    if vision_context.startswith("PERCEPCAO VISUAL ATUAL"):
        visual_prompt_text = f"[{vision_context}]\n\n"
    if situational_anchor:
        visual_prompt_text = f"[{situational_anchor}]\n\n{visual_prompt_text}"
    if web_context:
        visual_prompt_text = f"[{web_context}]\n\n{visual_prompt_text}"

    prompt = f"{history_text}{visual_prompt_text}Usuário: {user_input}"
    
    # 1. Marca o tempo inicial ANTES de chamar o LLM
    t = time.perf_counter()  # noqa: F841
    # Emite metadados, nao o prompt bruto, para evitar logs gigantes e vazamento de contexto.
    obs.emit(
        "VISION_PROMPT_INJECTED",
        "think",
        {
            "has_visual_context": bool(vision_context),
            "has_situational_anchor": bool(situational_anchor),
            "has_web_context": bool(web_context),
            "suspicious_stt": suspicious_stt,
            "visual_context_chars": len(vision_context),
            "system_chars": len(system),
        },
    )
    raw_stream = llm.stream(prompt, system=system)  # noqa: F841

    # 2. Criamos um interceptador para medir o tempo exato do 1º Token
    def _track_first_token_time(stream: Iterator[str]) -> Iterator[str]:  # noqa: F821
        """Intercepta o primeiro token para medir latência exata.

        Recebe um ``Iterator[str]`` do stream bruto e devolve o mesmo iterator,
        emitindo eventos de tempo assim que o primeiro token é recebido.
        """
        first = True
        for chunk in stream:
            if first:
                elapsed = time.perf_counter() - t  # noqa: F821
                print(f"\n  ⏱ {elapsed:.2f}s\n")  # Imprime no instante exato que ela vai começar
                obs.emit("THINK_TIME", "think", {"ms": elapsed * 1000})
                obs.emit("LLM_LATENCY", "think", {"ms": elapsed * 1000})
                first = False
            yield chunk

    # 3. Envelopa o stream
    token_stream = _track_first_token_time(raw_stream)  # noqa: F821

    if mode == "voice":
        tts_started()
        full_response = speak_stream(token_stream, emotions=emotions) or ""
        tts_stopped()
        # Grava latência operacional global (que afeta os hints da Yuna)
        operational.record_latency((time.perf_counter() - t) * 1000)
    else:
        full_response = ""
        for chunk in token_stream:
            print(chunk, end="", flush=True)
            full_response += chunk
        operational.record_latency((time.perf_counter() - t) * 1000)

    # Nota: Removemos o print(elapsed) que ficava aqui embaixo
    # porque agora ele é impresso lá em cima no _track_first_token_time!

    return {"response": full_response}



def _extract_focus(user_input: str, current_focus: str) -> str:
    text = user_input.lower()
    topic_map = {
        "avatar": ["avatar", "3d", "vtuber", "warudo", "modelo"],
        "voz": ["voz", "tts", "falar", "áudio", "som"],
        "memória": ["lembra", "memória", "esqueceu", "sabe que"],
        "técnico": ["código", "sistema", "api", "bug", "implementar"],
        "emocional": ["sentir", "emoção", "triste", "feliz", "cansado"],
        "jogo": ["jogo", "game", "gta", "zzz", "lol", "jogar"],
    }
    for topic, keywords in topic_map.items():
        if any(kw in text for kw in keywords):
            return topic
    return current_focus
