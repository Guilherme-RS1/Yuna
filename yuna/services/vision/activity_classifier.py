"""Classificacao leve da atividade visual atual.

O classificador usa scoring por sinais baratos: processo ativo, titulo da
janela e OCR resumido. Ele nao chama LLM nem modelos visuais.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ActivityResult:
    """Resultado da classificacao de atividade."""

    activity: str
    confidence: float
    reason: str
    scores: dict[str, float]


_ACTIVITIES = ("coding", "video", "game", "browser", "terminal", "document", "desktop")

_PROCESS_HINTS: dict[str, tuple[str, ...]] = {
    "coding": (
        "code.exe",
        "cursor.exe",
        "pycharm",
        "webstorm",
        "devenv.exe",
        "sublime_text",
        "idea64.exe",
        "notepad++.exe",
    ),
    "terminal": ("windowsterminal.exe", "powershell.exe", "cmd.exe", "pwsh.exe", "wezterm", "alacritty"),
    "browser": ("chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe"),
    "video": ("vlc.exe", "mpv.exe", "wmplayer.exe", "potplayer", "obs64.exe", "stremio.exe"),
    "desktop": ("explorer.exe", "shellexperiencehost.exe"),
    "game": (
        "steam.exe",
        "epicgameslauncher.exe",
        "riotclientservices.exe",
        "battle.net.exe",
        "valorant",
        "leagueclient",
        "gta",
        "minecraft",
        "roblox",
    ),
}

_TITLE_HINTS: dict[str, tuple[str, ...]] = {
    "coding": (
        "visual studio code",
        "vs code",
        "cursor",
        "pycharm",
        "webstorm",
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".yaml",
        ".json",
        ".md",
        "problems",
        "debug console",
        "extension host",
    ),
    "terminal": ("powershell", "command prompt", "cmd.exe", "terminal", "prompt", "shell"),
    "browser": ("google chrome", "microsoft edge", "mozilla firefox", "brave", "browser"),
    "video": (
        "youtube",
        "netflix",
        "prime video",
        "disney+",
        "max",
        "crunchyroll",
        "vlc",
        "media player",
        "filme",
        "serie",
        "twitch",
        "stremio",
        "hbo",
        "globoplay",
    ),
    "game": (
        "steam",
        "epic games",
        "battle.net",
        "riot",
        "xbox",
        "playnite",
        "valorant",
        "league of legends",
        "minecraft",
        "gta",
    ),
    "document": ("word", "excel", "powerpoint", "pdf", "notepad", "obsidian", "notion", ".docx", ".pdf"),
    "desktop": ("desktop", "area de trabalho", "área de trabalho"),
}

_TEXT_HINTS: dict[str, tuple[str, ...]] = {
    "coding": (
        "traceback",
        "modulenotfounderror",
        "syntaxerror",
        "import ",
        "def ",
        "class ",
        "function",
        "pytest",
        "ruff",
        "exception",
        "stack trace",
        "terminal",
        "problems",
        "debug console",
        "launch.json",
    ),
    "terminal": ("ps ", "c:\\", "error:", "warning:", "exit code", "command not found", "usage:"),
    "video": (
        "pause",
        "play",
        "episodio",
        "episode",
        "temporada",
        "season",
        "legenda",
        "subtitles",
        "assistir",
        "watch",
        "skip intro",
        "pular abertura",
    ),
    "game": (
        "health",
        "hp",
        "ammo",
        "mission",
        "quest",
        "inventory",
        "map",
        "level",
        "score",
        "respawn",
        "checkpoint",
        "inventario",
        "missao",
        "vida",
        "municao",
        "objetivo",
        "derrota",
        "vitoria",
        "pause menu",
        "settings",
    ),
    "browser": ("http://", "https://", "www.", ".com", "search", "pesquisar"),
    "document": ("pagina", "page", "documento", "paragraph", "planilha", "slide"),
}


def classify_activity(
    window_title: str,
    visible_text: str,
    active_process: str = "",
) -> ActivityResult:
    """Classifica a atividade atual com scoring conservador."""
    title = window_title.lower()
    text = visible_text.lower()
    process = active_process.lower()
    scores = {activity: 0.0 for activity in _ACTIVITIES}
    reasons: list[str] = []

    _apply_scores(scores, reasons, "processo", process, _PROCESS_HINTS, 3.0)
    _apply_scores(scores, reasons, "titulo", title, _TITLE_HINTS, 2.0)
    _apply_scores(scores, reasons, "texto", text, _TEXT_HINTS, 1.0)
    _apply_context_adjustments(scores, reasons, title, text)

    if text.strip():
        scores["document"] += 0.3
    if not window_title.strip() and not visible_text.strip() and not active_process.strip():
        scores["desktop"] += 0.5

    activity, score = max(scores.items(), key=lambda item: item[1])
    if score <= 0.0:
        return ActivityResult("desktop", 0.45, "sem sinais suficientes", scores)

    runner_up = _runner_up_score(scores, activity)
    confidence = _confidence(score, runner_up)
    reason = "; ".join(reasons[:4]) or "sinais fracos"
    return ActivityResult(activity, confidence, reason, scores)


def _apply_scores(
    scores: dict[str, float],
    reasons: list[str],
    source: str,
    haystack: str,
    hints_by_activity: dict[str, tuple[str, ...]],
    weight: float,
) -> None:
    if not haystack:
        return
    for activity, hints in hints_by_activity.items():
        matches = [hint for hint in hints if hint in haystack]
        if not matches:
            continue
        scores[activity] += weight + min(len(matches) - 1, 3) * (weight * 0.35)
        reasons.append(f"{source}:{activity}={matches[0]}")


def _runner_up_score(scores: dict[str, float], winner: str) -> float:
    return max((score for activity, score in scores.items() if activity != winner), default=0.0)


def _apply_context_adjustments(
    scores: dict[str, float],
    reasons: list[str],
    title: str,
    text: str,
) -> None:
    if _has_any(title, _TITLE_HINTS["video"]):
        scores["video"] += 3.0
        reasons.append("ajuste:conteudo_video_no_titulo")
    if _has_any(text, _TEXT_HINTS["game"]) and scores["game"] > 0:
        scores["game"] += 1.5
        reasons.append("ajuste:hud_jogo")
    if _has_any(text, _TEXT_HINTS["coding"]) and scores["coding"] > 0:
        scores["coding"] += 1.0
        reasons.append("ajuste:texto_tecnico")
    if "explorer.exe" in title or title.strip() == "desktop":
        scores["desktop"] += 1.0
        reasons.append("ajuste:desktop")


def _has_any(haystack: str, hints: tuple[str, ...]) -> bool:
    return any(hint in haystack for hint in hints)


def _confidence(score: float, runner_up: float) -> float:
    margin = max(score - runner_up, 0.0)
    raw = 0.45 + min(score / 6.0, 0.35) + min(margin / 4.0, 0.2)
    return max(0.45, min(raw, 0.95))
