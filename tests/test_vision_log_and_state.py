from yuna.observability import logger
from yuna.services.vision.visual_state import VisualState


def test_logger_drops_repeated_eagle_in_progress_skip() -> None:
    event = {
        "timestamp": 1.0,
        "session_id": "s",
        "event": "VISION_EAGLE_SKIPPED",
        "source": "test",
        "data": {"reason": "chamada de aguia ainda em andamento", "activity": "coding"},
    }

    assert logger._should_persist_event(event) is False


def test_logger_throttles_repeated_visual_snapshots() -> None:
    logger._last_logged_by_key.clear()
    event = {
        "timestamp": 1.0,
        "session_id": "s",
        "event": "VISION_DATA_UPDATED",
        "source": "test",
        "data": {
            "visual_state": {
                "activity": "video",
                "window_title": "YouTube",
                "frame_hash": "a",
                "eagle_updated_at": "",
            }
        },
    }
    same_context_new_frame = {
        **event,
        "data": {
            "visual_state": {
                "activity": "video",
                "window_title": "YouTube",
                "frame_hash": "b",
                "eagle_updated_at": "",
            }
        },
    }

    assert logger._should_persist_event(event) is True
    assert logger._should_persist_event(same_context_new_frame) is False


def test_visual_state_clears_eagle_summary_on_activity_change() -> None:
    state = VisualState()
    state.update_myopic(
        activity="coding",
        active_app="Code.exe",
        window_title="file.py - VS Code",
        summary="coding",
        important_text=[],
        recent_changes=[],
        confidence=0.8,
        frame_hash="a",
        capture_backend="mss",
        change_score=0.2,
    )
    state.update_eagle(summary="codigo aberto", confidence=0.9, activity="coding")
    video = state.update_myopic(
        activity="video",
        active_app="chrome.exe",
        window_title="YouTube",
        summary="video",
        important_text=[],
        recent_changes=[],
        confidence=0.7,
        frame_hash="b",
        capture_backend="mss",
        change_score=0.3,
    )

    assert video.eagle_summary == ""
    assert video.eagle_activity == ""
