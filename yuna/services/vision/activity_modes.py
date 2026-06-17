"""Modos especializados para resumir atividades visuais."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ActivityModeResult:
    """Resumo compacto ajustado ao tipo de atividade."""

    summary: str
    important_text: list[str]
    recent_changes: list[str]


_ERROR_HINTS = (
    "traceback",
    "error",
    "exception",
    "failed",
    "failure",
    "modulenotfounderror",
    "syntaxerror",
    "typeerror",
    "valueerror",
    "assertionerror",
    "ruff",
    "pytest",
)
_CODE_HINTS = (
    "def ",
    "class ",
    "import ",
    "from ",
    "return ",
    "async ",
    "await ",
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".json",
    ".yaml",
)
_VIDEO_HINTS = (
    "youtube",
    "netflix",
    "prime video",
    "disney+",
    "crunchyroll",
    "episodio",
    "episode",
    "temporada",
    "season",
    "legenda",
    "subtitles",
    "pause",
    "play",
)
_GAME_HINTS = (
    "hp",
    "health",
    "vida",
    "ammo",
    "municao",
    "mission",
    "missao",
    "quest",
    "objective",
    "objetivo",
    "inventory",
    "inventario",
    "map",
    "level",
    "score",
    "checkpoint",
    "respawn",
)


def apply_activity_mode(
    *,
    activity: str,
    window_title: str,
    text_items: list[str],
    recent_changes: list[str],
    change_score: float,
    max_summary_chars: int,
    max_text_items: int,
) -> ActivityModeResult:
    """Aplica uma politica de resumo especifica para a atividade detectada."""
    normalized = activity.strip().lower()
    if normalized in {"coding", "terminal"}:
        return _coding_mode(
            activity=normalized,
            window_title=window_title,
            text_items=text_items,
            recent_changes=recent_changes,
            max_summary_chars=max_summary_chars,
            max_text_items=max_text_items,
        )
    if normalized == "video":
        return _video_mode(
            window_title=window_title,
            text_items=text_items,
            recent_changes=recent_changes,
            change_score=change_score,
            max_summary_chars=max_summary_chars,
            max_text_items=max_text_items,
        )
    if normalized == "game":
        return _game_mode(
            window_title=window_title,
            text_items=text_items,
            recent_changes=recent_changes,
            change_score=change_score,
            max_summary_chars=max_summary_chars,
            max_text_items=max_text_items,
        )
    return _generic_mode(
        activity=normalized or "desktop",
        window_title=window_title,
        text_items=text_items,
        recent_changes=recent_changes,
        max_summary_chars=max_summary_chars,
        max_text_items=max_text_items,
    )


def _coding_mode(
    *,
    activity: str,
    window_title: str,
    text_items: list[str],
    recent_changes: list[str],
    max_summary_chars: int,
    max_text_items: int,
) -> ActivityModeResult:
    errors = _matching_items(text_items, _ERROR_HINTS)
    code = _matching_items(text_items, _CODE_HINTS)
    selected = _dedupe([*errors, *code, *text_items])[:max_text_items]
    chunks = _base_chunks(window_title, f"Modo {activity}: priorizando editor, terminal, erros e simbolos.")
    if errors:
        chunks.append(f"Erro/sinal tecnico visivel: {'; '.join(errors[:3])}.")
    elif code:
        chunks.append(f"Trechos de codigo visiveis: {'; '.join(code[:4])}.")
    elif selected:
        chunks.append(f"Texto tecnico visivel: {'; '.join(selected[:4])}.")
    changes = list(recent_changes)
    if errors:
        changes.insert(0, "erro ou diagnostico tecnico visivel")
    return ActivityModeResult(
        summary=_truncate(" ".join(chunks), max_summary_chars),
        important_text=selected,
        recent_changes=_dedupe(changes)[:4],
    )


def _video_mode(
    *,
    window_title: str,
    text_items: list[str],
    recent_changes: list[str],
    change_score: float,
    max_summary_chars: int,
    max_text_items: int,
) -> ActivityModeResult:
    video_text = _matching_items(text_items, _VIDEO_HINTS)
    subtitle_like = [item for item in text_items if item not in video_text and len(item.split()) >= 3]
    selected = _dedupe([*video_text, *subtitle_like, *text_items])[:max_text_items]
    chunks = _base_chunks(window_title, "Modo video: priorizando titulo, legenda, player e mudanca de cena.")
    if subtitle_like:
        chunks.append(f"Possivel legenda/dialogo: {'; '.join(subtitle_like[:2])}.")
    elif video_text:
        chunks.append(f"Sinais de player/conteudo: {'; '.join(video_text[:3])}.")
    changes = list(recent_changes)
    if change_score >= 0.12:
        changes.insert(0, "possivel mudanca de cena ou player")
    return ActivityModeResult(
        summary=_truncate(" ".join(chunks), max_summary_chars),
        important_text=selected,
        recent_changes=_dedupe(changes)[:4],
    )


def _game_mode(
    *,
    window_title: str,
    text_items: list[str],
    recent_changes: list[str],
    change_score: float,
    max_summary_chars: int,
    max_text_items: int,
) -> ActivityModeResult:
    hud = _matching_items(text_items, _GAME_HINTS)
    selected = _dedupe([*hud, *text_items])[:max_text_items]
    chunks = _base_chunks(window_title, "Modo jogo: priorizando HUD, objetivo, menu, mapa e inventario.")
    if hud:
        chunks.append(f"HUD/objetivo visivel: {'; '.join(hud[:4])}.")
    elif selected:
        chunks.append(f"Texto de jogo visivel: {'; '.join(selected[:4])}.")
    changes = list(recent_changes)
    if change_score >= 0.15:
        changes.insert(0, "acao ou tela de jogo mudou")
    return ActivityModeResult(
        summary=_truncate(" ".join(chunks), max_summary_chars),
        important_text=selected,
        recent_changes=_dedupe(changes)[:4],
    )


def _generic_mode(
    *,
    activity: str,
    window_title: str,
    text_items: list[str],
    recent_changes: list[str],
    max_summary_chars: int,
    max_text_items: int,
) -> ActivityModeResult:
    selected = _dedupe(text_items)[:max_text_items]
    chunks = _base_chunks(window_title, f"Atividade provavel: {activity}.")
    if selected:
        chunks.append(f"Texto visivel relevante: {'; '.join(selected[:5])}.")
    return ActivityModeResult(
        summary=_truncate(" ".join(chunks), max_summary_chars),
        important_text=selected,
        recent_changes=_dedupe(recent_changes)[:4],
    )


def _base_chunks(window_title: str, mode_line: str) -> list[str]:
    chunks: list[str] = []
    if window_title:
        chunks.append(f"Janela ativa: {window_title}.")
    chunks.append(mode_line)
    return chunks


def _matching_items(text_items: list[str], hints: tuple[str, ...]) -> list[str]:
    matches: list[str] = []
    for item in text_items:
        lowered = item.lower()
        if any(hint in lowered for hint in hints):
            matches.append(item)
    return _dedupe(matches)


def _dedupe(items: list[str]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = " ".join(str(item).split())
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(text)
    return cleaned


def _truncate(text: str, max_chars: int) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 3].rstrip() + "..."
