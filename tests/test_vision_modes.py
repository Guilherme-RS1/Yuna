from yuna.services.vision.activity_classifier import classify_activity
from yuna.services.vision.activity_modes import apply_activity_mode


def _mode_summary(title: str, process: str, text_items: list[str]) -> tuple[str, list[str], list[str]]:
    activity = classify_activity(title, "\n".join(text_items), process)
    mode = apply_activity_mode(
        activity=activity.activity,
        window_title=title,
        text_items=text_items,
        recent_changes=["texto visivel mudou"],
        change_score=0.2,
        max_summary_chars=420,
        max_text_items=8,
    )
    return mode.summary, mode.important_text, mode.recent_changes


def test_coding_mode_prioritizes_errors_and_code() -> None:
    summary, important, changes = _mode_summary(
        "vision_daemon.py - YUNA - Visual Studio Code",
        "Code.exe",
        ["def _tick", "Traceback", "ModuleNotFoundError: langgraph"],
    )

    assert "Modo coding" in summary
    assert "Traceback" in important
    assert "ModuleNotFoundError: langgraph" in important
    assert "erro ou diagnostico tecnico visivel" in changes


def test_video_mode_prioritizes_subtitle_and_player() -> None:
    summary, important, changes = _mode_summary(
        "YouTube - Brave",
        "brave.exe",
        ["Skip intro", "I never told you the truth", "Season 2 Episode 4"],
    )

    assert "Modo video" in summary
    assert "I never told you the truth" in important
    assert "possivel mudanca de cena ou player" in changes


def test_game_mode_prioritizes_hud_and_objective() -> None:
    summary, important, changes = _mode_summary(
        "Minecraft",
        "minecraft.exe",
        ["HP 80", "Objective: find shelter", "Inventory", "Map"],
    )

    assert "Modo jogo" in summary
    assert "Objective: find shelter" in important
    assert "acao ou tela de jogo mudou" in changes


def test_desktop_notification_stays_desktop() -> None:
    activity = classify_activity(
        "Desktop",
        "Desktop\nBackup completed\nNo errors found",
        "explorer.exe",
    )

    assert activity.activity == "desktop"
