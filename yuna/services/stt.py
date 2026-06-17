"""STT via Groq Whisper com filtro de confiança corrigido."""

from __future__ import annotations

import io
import time
import numpy as np
import soundfile as sf
from groq import Groq

from yuna.core.config import get_env

_groq_client = Groq(api_key=get_env("GROQ_API_KEY"))
_MODEL = "whisper-large-v3-turbo"

# Calibrado para -1.05: Impede que variações acústicas normais de conversação
# ou pequenos ruídos de chaveamento do driver sd.InputStream descartem falas reais.
_CONFIDENCE_THRESHOLD = -1.05


def transcribe(audio: np.ndarray, sample_rate: int = 16000) -> str:
    """Transcreve o array de áudio float32 enviando via buffer de memória WAV."""
    if len(audio) == 0 or len(audio) / sample_rate < 0.5:
        return ""

    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV")
    buf.seek(0)
    buf.name = "audio.wav"

    try:
        t = time.perf_counter()
        result = _groq_client.audio.transcriptions.create(
            file=buf,
            model=_MODEL,
            language="pt",
            response_format="verbose_json",
        )
        elapsed = (time.perf_counter() - t) * 1000
        text = result.text.strip() if hasattr(result, "text") else ""

        confidence = -1.0
        if hasattr(result, "segments") and result.segments:
            confidence = sum(
                s.get("avg_logprob", -1.0) for s in result.segments
            ) / len(result.segments)

        try:
            import yuna.observability.bus as obs
            obs.emit("STT_METRICS", "stt", {
                "latency_ms": elapsed,
                "audio_duration_seconds": len(audio) / sample_rate,
                "text_length": len(text),
                "confidence": confidence,
                "model": _MODEL,
                "transcript": text,
            })
        except Exception as e:
            print(f"[OBS_ERROR] Falha ao emitir métricas de STT: {e}")

        if confidence < _CONFIDENCE_THRESHOLD:
            try:
                obs.emit("STT_FILTERED", "stt", {
                    "reason": "low_confidence",
                    "confidence": confidence,
                    "transcript": text,
                })
            except Exception:
                pass
            return ""

        return text

    except Exception as e:
        print(f"\n  [STT] erro: {e}")
        return ""


def transcribe_partial(audio: np.ndarray, sample_rate: int = 16000) -> str:
    return transcribe(audio, sample_rate)


def transcribe_rolling(
    audio_buffer: np.ndarray,
    sample_rate: int = 16000,
    window_seconds: float = 2.0,
) -> str:
    """Transcreve a janela mais recente do buffer sem esperar silêncio.

    Usada para transcrição parcial durante fala contínua. Retorna string vazia
    se o buffer for curto demais para produzir resultado confiável.

    Parameters
    ----------
    audio_buffer:
        Buffer de áudio acumulado até o momento (float32, mono).
    sample_rate:
        Taxa de amostragem em Hz.
    window_seconds:
        Tamanho da janela a ser transcrita (segundos mais recentes).
    """
    min_samples = int(window_seconds * sample_rate)
    if len(audio_buffer) < min_samples:
        return ""
    window = audio_buffer[-min_samples:]
    return transcribe(window, sample_rate)