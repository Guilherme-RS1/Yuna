from __future__ import annotations

from yuna.services.phonetic.parser import ReviewIntent, parse_review_intent
from yuna.services.tts import _should_flush_tts_chunk


def test_phonetic_review_repeat_accepts_stt_mishears() -> None:
    assert parse_review_intent("repetir.") is ReviewIntent.REPEAT
    assert parse_review_intent("hippie") is ReviewIntent.REPEAT
    assert parse_review_intent("hippie-tie") is ReviewIntent.REPEAT
    assert parse_review_intent("hippetje") is ReviewIntent.REPEAT


def test_tts_chunking_does_not_flush_mid_phrase_at_old_threshold() -> None:
    text = "isso aqui ainda esta no meio da frase e nao deveria cortar a fala"

    assert len(text) >= 65
    assert _should_flush_tts_chunk(text, len(text)) is False


def test_tts_chunking_flushes_at_natural_boundaries() -> None:
    assert _should_flush_tts_chunk("beleza, ", 100) is True
    assert _should_flush_tts_chunk("fechou.", 7) is True
