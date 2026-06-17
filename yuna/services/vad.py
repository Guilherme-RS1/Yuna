"""VAD com dual-threshold e gating condicional de barge-in para supressão de eco."""

from __future__ import annotations

import threading
import time
import numpy as np
import sounddevice as sd
import torch
from silero_vad import load_silero_vad
import collections

from yuna.services import tts as tts_service

_SAMPLE_RATE = 16000
_CHUNK_DURATION = 0.032
_CHUNK_SAMPLES = int(_SAMPLE_RATE * _CHUNK_DURATION)
_SILENCE_THRESHOLD = 1.2
_MIN_SPEECH_DURATION = 0.4

# Calibração full-duplex: threshold reduzido para capturar fala real durante TTS
# sem aumentar falsos positivos em ambientes com ruído moderado.
_SPEECH_THRESHOLD = 0.55          # Limite de confiança para captura comum
_BARGE_IN_ENERGY_MIN = 0.06       # Energia RMS mínima exigida durante reprodução
_BARGE_IN_THRESHOLD = 0.65        # Confiança probabilística estrita do VAD
_BARGE_IN_MIN_FRAMES = 3          # ~200ms acumulados de fala real contínua
_BARGE_IN_COOLDOWN = 1.2          # Tempo de espera entre interrupções sequenciais
# Threshold intermediário: mais permissivo que barge-in puro, usado para
# capturar fala normal enquanto TTS está ativo (evita gating total do mic).
_DURING_TTS_SPEECH_THRESHOLD: float = 0.55

_model = load_silero_vad()
_model.eval()

_tts_active = threading.Event()
_last_barge_in: float = 0.0

def tts_started() -> None:
    """Sinaliza que a Yuna começou a falar (Ativa barreira acústica estrita)."""
    _tts_active.set()

def tts_stopped() -> None:
    """Sinaliza o término da reprodução da voz (Retorna para os thresholds sensíveis)."""
    _tts_active.clear()

# Pre‑roll configuration: keep the last 500 ms of audio before speech start
_PRE_ROLL_MS = 500
_PRE_ROLL_FRAMES = max(1, int((_PRE_ROLL_MS / 1000) / _CHUNK_DURATION))

# Partial transcription configuration
_PARTIAL_TRANSCRIPTION_TRIGGER_SECONDS: float = 2.0
_PARTIAL_TRANSCRIPTION_WINDOW_SECONDS: float = 2.0

def listen(silence_limit_seconds: float = _SILENCE_THRESHOLD) -> np.ndarray | None:
    """
    Escuta o canal de áudio nativo capturando intenções de fala.
    Aplica gating lógico se o TTS estiver ativo para mitigar self-listening.
    """
    global _last_barge_in
    
    silence_limit = int(silence_limit_seconds / _CHUNK_DURATION)
    min_speech_frames = int(_MIN_SPEECH_DURATION / _CHUNK_DURATION)

    # Circular buffer that always holds the most recent audio frames
    pre_buffer: collections.deque[np.ndarray] = collections.deque(maxlen=_PRE_ROLL_FRAMES)
    audio_buffer: list[np.ndarray] = []
    speaking = False
    speech_frames = 0
    silence_frames = 0
    barge_in_frames = 0
    _partial_emitted: bool = False

    try:
        import yuna.observability.bus as obs
    except Exception:
        from types import ModuleType
        from typing import Optional
        obs: Optional[ModuleType] = None

    try:
        # Abre o canal em modo input com buffer casado com o chunk do Silero
        with sd.InputStream(samplerate=_SAMPLE_RATE, channels=1, dtype="float32", blocksize=_CHUNK_SAMPLES) as stream:
            while True:
                chunk, overflowed = stream.read(_CHUNK_SAMPLES)
                if overflowed:
                    continue
                
                chunk = chunk.ravel()
                
                # Cálculo de Energia RMS da janela de captura
                energy = float(np.sqrt(np.mean(chunk**2)))
                
                # Predição probabilística do Silero VAD
                with torch.no_grad():
                    tensor_chunk = torch.from_numpy(chunk)
                    prob = float(_model(tensor_chunk, _SAMPLE_RATE).item())

                now = time.time()

                # Avaliação de Barge-In (Se Yuna estiver falando)
                if _tts_active.is_set():
                    if prob >= _BARGE_IN_THRESHOLD and energy >= _BARGE_IN_ENERGY_MIN:
                        barge_in_frames += 1
                        if barge_in_frames >= _BARGE_IN_MIN_FRAMES:
                            if now - _last_barge_in > _BARGE_IN_COOLDOWN:
                                _last_barge_in = now
                                # Suppress visual noise during phonetic review
                                from yuna.services.phonetic.state import get_mode, OperationalMode
                                if get_mode() != OperationalMode.PHONETIC_REVIEW:
                                    print("⚡ interrompido   ", end="\r")
                                try:
                                    if obs:
                                        obs.emit("BARGE_IN_CONFIRMED", "vad", {
                                            "probability": round(prob, 3),
                                            "energy": round(energy, 4),
                                        })
                                except Exception:
                                    pass
                                
                                # Força o corte imediato das threads e fila do som
                                tts_service.set_interrupt()
                    else:
                        if prob < _BARGE_IN_THRESHOLD:
                            barge_in_frames = 0
                else:
                    barge_in_frames = 0

                # GATING CRÍTICO: Se o TTS está rodando, a captura de fala normal (is_speech)
                # DEVE obedecer aos limites estritos de barge-in, bloqueando vazamentos leves.
                if _tts_active.is_set():
                    is_speech = (prob >= _DURING_TTS_SPEECH_THRESHOLD) and (energy >= _BARGE_IN_ENERGY_MIN)
                else:
                    is_speech = prob >= _SPEECH_THRESHOLD

                # Máquina de Estado de Gravação PCM
                # Store the chunk in the pre‑roll buffer regardless of speech state
                pre_buffer.append(chunk)

                if is_speech:
                    if not speaking:
                        # Speech just started – prepend pre‑roll frames
                        speaking = True
                        _partial_emitted = False
                        # Emit speech start event with preroll info
                        try:
                            import yuna.observability.bus as obs
                            preroll_ms = max(0, (len(pre_buffer) - 1) * _CHUNK_DURATION * 1000)
                            obs.emit("SPEECH_START", "vad", {"preroll_duration_ms": preroll_ms})
                        except Exception:
                            pass
                        # Include the pre‑roll audio (already contains current chunk)
                        audio_buffer.extend(pre_buffer)
                        # Skip adding the current chunk again (already in audio_buffer)
                    else:
                        audio_buffer.append(chunk)
                    speech_frames += 1
                    silence_frames = 0

                    # Emit partial transcription if enough audio accumulated
                    if not _partial_emitted and len(audio_buffer) * _CHUNK_DURATION >= _PARTIAL_TRANSCRIPTION_TRIGGER_SECONDS:
                        _partial_emitted = True
                        try:
                            from yuna.services import stt as stt_module
                            partial_text = stt_module.transcribe_rolling(
                                np.concatenate(audio_buffer),
                                sample_rate=_SAMPLE_RATE,
                                window_seconds=_PARTIAL_TRANSCRIPTION_WINDOW_SECONDS,
                            )
                            if partial_text and obs:
                                obs.emit("STT_PARTIAL", "vad", {"text": partial_text})
                        except Exception:
                            pass
                elif speaking:
                    audio_buffer.append(chunk)
                    silence_frames += 1
                    if silence_frames >= silence_limit:
                        # Emit speech end event before exiting
                        try:
                            import yuna.observability.bus as obs
                            final_ms = len(audio_buffer) * _CHUNK_DURATION * 1000
                            obs.emit("SPEECH_END", "vad", {"final_audio_duration_ms": final_ms, "frames_prepended": len(pre_buffer)})
                        except Exception:
                            pass
                        break
                        
    except Exception as e:
        if "stop" not in str(e).lower() and "pointer" not in str(e).lower():
            print(f"\n  [VAD] erro na captura: {e}")
        return None

    if speech_frames < min_speech_frames:
        return None

    return np.concatenate(audio_buffer)