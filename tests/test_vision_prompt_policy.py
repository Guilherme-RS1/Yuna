import time

import yuna.observability.bus as obs
from yuna.brain.nodes import think as think_node


def _set_visual_state(visual_state: dict) -> None:
    with think_node._cache_lock:
        think_node._vision_cache = think_node._format_visual_state_for_prompt(visual_state)
        think_node._vision_cache_meta = {
            "updated_at": time.time(),
            "visual_state": visual_state,
            "timestamp": "test",
            "frame_hash": visual_state.get("frame_hash", "test"),
        }


def _emit_visual_state(visual_state: dict) -> None:
    think_node._event_handler(
        {
            "event": obs.VISION_DATA_UPDATED,
            "data": {
                "visual_state": visual_state,
                "timestamp": "test",
                "frame_hash": visual_state.get("frame_hash", "test"),
            },
        }
    )


def test_casual_turn_gets_passive_visual_context() -> None:
    _set_visual_state(
        {
            "activity": "video",
            "active_app": "chrome.exe",
            "window_title": "YouTube",
            "summary": "Video aberto.",
            "important_text": ["I never told you the truth"],
            "recent_changes": ["possivel mudanca de cena"],
            "confidence": 0.9,
            "change_score": 0.6,
        }
    )

    context = think_node._build_vision_context_for_prompt("e ai, como voce ta?", "casual", "")

    assert context.startswith("PERCEPCAO VISUAL PASSIVA")
    assert "Motivo da inclusao" not in context


def test_explicit_visual_question_gets_detailed_context() -> None:
    _set_visual_state(
        {
            "activity": "game",
            "active_app": "minecraft.exe",
            "window_title": "Minecraft",
            "summary": "HUD de jogo visivel.",
            "important_text": ["Objective: find shelter"],
            "recent_changes": ["acao ou tela de jogo mudou"],
            "confidence": 0.9,
            "change_score": 0.6,
        }
    )

    context = think_node._build_vision_context_for_prompt(
        "o que da pra entender do jogo pela tela?",
        "casual",
        "jogo",
    )

    assert context.startswith("PERCEPCAO VISUAL ATUAL")
    assert "AGORA VEJO:" in context
    assert "TEXTO VISIVEL:" in context
    assert "Objective: find shelter" in context


def test_scene_change_marker_prioritizes_current_visual_evidence() -> None:
    with think_node._cache_lock:
        think_node._vision_cache = ""
        think_node._vision_cache_meta = {}
        think_node._last_visual_signature = {}

    _emit_visual_state(
        {
            "activity": "game",
            "active_app": "game.exe",
            "window_title": "Inventory - Adventure Game",
            "summary": "Inventario aberto.",
            "important_text": ["Iron Sword", "Health Potion x3"],
            "recent_changes": ["imagem controlada injetada"],
            "confidence": 0.9,
            "change_score": 0.6,
        }
    )
    _emit_visual_state(
        {
            "activity": "browser",
            "active_app": "chrome.exe",
            "window_title": "Gemini API docs - Google Chrome",
            "summary": "Pagina de documentacao aberta.",
            "important_text": ["Gemini API", "Image understanding"],
            "recent_changes": ["imagem controlada injetada"],
            "confidence": 0.9,
            "change_score": 0.7,
        }
    )

    context = think_node._build_vision_context_for_prompt(
        "Isso parece ser o que?",
        "casual",
        "",
    )

    assert "MUDANCA DE CENA: sim" in context
    assert "A tela atual substitui a anterior como evidencia visual." in context
    assert "Gemini API" in context
    assert "Iron Sword" not in context


def test_situational_anchor_uses_youtube_title_as_current_context() -> None:
    with think_node._cache_lock:
        think_node._vision_cache = ""
        think_node._vision_cache_meta = {}
        think_node._last_visual_signature = {}

    _emit_visual_state(
        {
            "activity": "video",
            "active_app": "chrome.exe",
            "window_title": "ZENI LIVE - Super Metroid Any% World Record Grind (Practice & Runs) - YouTube",
            "summary": "Video do YouTube aberto.",
            "important_text": ["ZENI LIVE", "Super Metroid Any% World Record Grind"],
            "recent_changes": ["possivel mudanca de cena ou player"],
            "confidence": 0.9,
            "change_score": 0.2,
        }
    )

    anchor = think_node._build_situational_anchor_context("você sabe o nome dos chefes?")

    assert "ANCORA SITUACIONAL ATUAL" in anchor
    assert "Super Metroid Any% World Record Grind" in anchor
    assert "memoria antiga so serve como comparacao" in anchor


def test_situational_anchor_flags_suspicious_stt_against_current_video() -> None:
    with think_node._cache_lock:
        think_node._vision_cache = ""
        think_node._vision_cache_meta = {}
        think_node._last_visual_signature = {}

    _emit_visual_state(
        {
            "activity": "video",
            "active_app": "chrome.exe",
            "window_title": "ZENI LIVE - Super Metroid Any% World Record Grind (Practice & Runs) - YouTube",
            "summary": "Video do YouTube aberto.",
            "important_text": ["Super Metroid Any%"],
            "recent_changes": [],
            "confidence": 0.9,
            "change_score": 0.1,
        }
    )

    anchor = think_node._build_situational_anchor_context("vamos jogar um sapiazinho aqui né?")

    assert "POSSIVEL STT INSTAVEL" in anchor
    assert "pergunte curto antes de responder" in anchor
