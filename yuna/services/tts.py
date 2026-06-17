"""Serviço TTS via Azure Neural — voz adolescente natural para Yuna."""

from __future__ import annotations

import threading
import time
import re
from queue import Queue, Empty
from typing import Iterator, Any

import numpy as np
import sounddevice as sd

try:
    import azure.cognitiveservices.speech as speechsdk
except ImportError:  # pragma: no cover
    class _DummyResultReason:
        """Constantes de resultado simuladas para o SDK Azure TTS."""
        SynthesizingAudioCompleted: str = "SynthesizingAudioCompleted"
        Canceled: str = "Canceled"

    class _DummyResult:
        """Resultado simulado da síntese de áudio."""
        def __init__(self, reason: str, audio_data: bytes = b"") -> None:
            self.reason = reason
            self.audio_data = audio_data

    class _DummyCancellationDetails:
        """Detalhes de cancelamento simulados."""
        def __init__(self, error_details: str = "Azure SDK not installed") -> None:
            self.error_details = error_details

    class _DummySynthesizer:
        """Synthesizer dummy que aceita quaisquer argumentos."""
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def speak_ssml(self, ssml: str) -> _DummyResult:
            """Simula a síntese de áudio retornando um resultado de sucesso."""
            return _DummyResult(_DummyResultReason.SynthesizingAudioCompleted, b"")

    class _DummySpeechConfig:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def set_speech_synthesis_output_format(self, *args: Any, **kwargs: Any) -> None:
            pass

    class _DummySpeechSDK:
        SpeechConfig = _DummySpeechConfig
        SpeechSynthesizer = _DummySynthesizer
        ResultReason = _DummyResultReason
        SpeechSynthesisCancellationDetails = _DummyCancellationDetails

    speechsdk = _DummySpeechSDK()

from yuna.core.config import get_env
from yuna.services.phonetic.manager import process_for_tts

# --- Configuração Harmonizada com o Hardware do Projeto ---
_VOICE = "pt-BR-YaraNeural"
_SAMPLE_RATE = 16000  # UNIFICADO: 16kHz impede conflito de clock com o VAD Full-Duplex
_MAX_STYLE_DEGREE = 0.72
_SOFT_CHARS_TO_FLUSH = 95
_MAX_CHARS_TO_FLUSH = 155

_interrupt_event = threading.Event()
_interrupt_context: dict = {}
_last_interrupt_time = 0.0

_speech_config: speechsdk.SpeechConfig | None = None
_speech_lock = threading.Lock()


def _get_speech_config() -> speechsdk.SpeechConfig:
    """Retorna SpeechConfig singleton."""
    global _speech_config
    with _speech_lock:
        if _speech_config is not None:
            return _speech_config

        key = get_env("AZURE_TTS_KEY")
        region = get_env("AZURE_TTS_REGION")

        if not key or not region:
            raise RuntimeError("Chaves AZURE_TTS_KEY ou AZURE_TTS_REGION não encontradas no ambiente.")

        config = speechsdk.SpeechConfig(subscription=key, region=region)
        # Tenta definir o formato de saída de áudio. Em alguns ambientes (por
        # exemplo, quando o SDK real não está totalmente disponível) o
        # atributo ``SpeechSynthesisOutputFormat`` pode não existir. Quando
        # presente, usamos o formato de 16 kHz mono PCM; caso contrário, deixamos
        # o SDK usar seu valor padrão.
        fmt_cls = getattr(speechsdk, "SpeechSynthesisOutputFormat", None)
        if fmt_cls is not None:
            try:
                config.set_speech_synthesis_output_format(
                    fmt_cls.Raw16Khz16BitMonoPcm
                )
            except Exception:
                # Falha silenciosa – o TTS ainda funcionará com o formato padrão.
                pass
        _speech_config = config
        return config


_synth_pool: list[speechsdk.SpeechSynthesizer] = []
_synth_pool_lock = threading.Lock()
_MAX_SYNTH_POOL = 3


def _get_synthesizer() -> speechsdk.SpeechSynthesizer:
    """Pega ou cria synthesizer do pool (Thread-Safe)."""
    with _synth_pool_lock:
        if _synth_pool:
            return _synth_pool.pop()
    return speechsdk.SpeechSynthesizer(
        speech_config=_get_speech_config(),
        audio_config=None,
    )


def _return_synthesizer(synth: speechsdk.SpeechSynthesizer) -> None:
    """Devolve synthesizer ao pool de reciclagem de recursos."""
    with _synth_pool_lock:
        if len(_synth_pool) < _MAX_SYNTH_POOL:
            _synth_pool.append(synth)


def _emotions_to_ssml_style(emotions: dict) -> tuple[str, float]:
    """Mapeamento prosódico das emoções da Yuna."""
    tension = emotions.get("tension", 0.5)
    affection = emotions.get("affection", 0.5)
    joy = emotions.get("joy", 0.5)
    curiosity = emotions.get("curiosity", 0.5)
    energy = emotions.get("energy", 0.5)
    social_battery = emotions.get("social_battery", 0.5)

    if tension >= 0.78:
        return "angry", 0.58
    if affection >= 0.72:
        return "friendly", 0.70
    if joy >= 0.72:
        return "cheerful", 0.62
    if curiosity >= 0.70:
        return "cheerful", 0.56
    if energy >= 0.75:
        return "friendly", 0.60
    if social_battery <= 0.28 or energy <= 0.28:
        return "sad", 0.58
    return "general", 1.0



def _build_ssml(text: str, style: str, styledegree: float) -> str:
    """Monta documento estruturado SSML."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    
    if style == "general":
        return f"""
<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="pt-BR">
    <voice name="{_VOICE}">
        <prosody rate="+8%" pitch="+5%">{text}</prosody>
    </voice>
</speak>
""".strip()


def set_interrupt() -> None:
    """Corta a reprodução física de áudio instantaneamente."""
    global _last_interrupt_time
    _last_interrupt_time = time.time()
    _interrupt_event.set()
    try:
        sd.stop()
    except Exception:
        pass


def clear_interrupt() -> None:
    _interrupt_event.clear()


def is_interrupted() -> bool:
    return _interrupt_event.is_set()


def get_interrupt_context() -> dict:
    return dict(_interrupt_context)


def clear_interrupt_context() -> None:
    """Limpa o dicionário de contexto (Chamado pelo main.py)."""
    _interrupt_context.clear()


def _playback_worker(audio_queue: Queue) -> None:
    """Worker em thread persistente para gerenciar barramento de som."""
    try:
        import yuna.observability.bus as obs
        obs.emit("PLAYBACK_STARTED", "tts", {})
    except Exception:
        pass

    next_chunk_id = 0
    pending_audio: dict[int, tuple[np.ndarray, int]] = {}
    total_chunks: int | None = None

    try:
        while True:
            while next_chunk_id in pending_audio and not _interrupt_event.is_set():
                audio_np, sr = pending_audio.pop(next_chunk_id)
                try:
                    sd.play(audio_np, samplerate=sr, blocking=True)
                except Exception as e:
                    print(f"\n  [PLAYBACK] erro: {e}")
                next_chunk_id += 1

            if total_chunks is not None and next_chunk_id >= total_chunks:
                break

            try:
                item = audio_queue.get(timeout=1.0)
            except Empty:
                if total_chunks is not None and next_chunk_id < total_chunks:
                    next_chunk_id += 1
                    continue
                continue

            if item is None:
                break

            if _interrupt_event.is_set():
                try:
                    sd.stop()
                except Exception:
                    pass
                while not audio_queue.empty():
                    try:
                        audio_queue.get_nowait()
                    except Exception:
                        break
                try:
                    import yuna.observability.bus as obs
                    obs.emit("PLAYBACK_STOPPED", "tts", {"reason": "interrupt"})
                except Exception:
                    pass
                break

            kind = item[0]
            if kind == "audio":
                _, chunk_id, audio_np, sr = item
                pending_audio[int(chunk_id)] = (audio_np, sr)
            elif kind == "end":
                _, total_chunks = item
    finally:
        try:
            sd.stop()
        except Exception:
            pass
        try:
            import yuna.observability.bus as obs
            obs.emit("PLAYBACK_FINISHED", "tts", {})
        except Exception:
            pass


def _synthesize_sentence(chunk_id: int, text: str, style: str, styledegree: float, audio_queue: Queue) -> None:
    """Executa a chamada HTTP síncrona na nuvem da Azure."""
    if not text.strip() or _interrupt_event.is_set():
        return

    synth = _get_synthesizer()
    try:
        ssml = _build_ssml(text=text, style=style, styledegree=styledegree)
        result = synth.speak_ssml(ssml)

        if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
            pcm_bytes = result.audio_data
            if not pcm_bytes:
                return
            samples = np.frombuffer(pcm_bytes, dtype=np.int16)
            if len(samples) == 0:
                return
            audio_float = samples.astype(np.float32) / 32768.0
            audio_queue.put(("audio", chunk_id, audio_float, _SAMPLE_RATE))
        elif result.reason == speechsdk.ResultReason.Canceled:
            details = speechsdk.SpeechSynthesisCancellationDetails(result)
            print(f"\n  [TTS] erro Azure: {details.error_details}")
    except Exception as e:
        print(f"\n  [TTS] erro: {e}")
    finally:
        _return_synthesizer(synth)


def _clean_for_tts(text: str) -> str:
    """Remove marcações textuais cruas."""
    text = re.sub(r'\*{1,3}([^*]+)\*{1,3}', r'\1', text)
    text = re.sub(r'#{1,6}\s*', '', text)
    text = re.sub(r'`[^`]+`', '', text)
    text = re.sub(r'\*[^*]*\*', '', text)
    text = re.sub(r'\([^)]{1,30}\)', '', text)
    text = re.sub(r'[^\x00-\x7FÀ-ÿ\s\.,!?;:\-\'\"()]', '', text)

    replacements = {
        r'\bhm\b': 'hum',
        r'\bhmm+\b': 'hummm',
        r'\bahh?\b': 'ah',
        r'\behh?\b': 'eh',
        r'\bkkk+\b': '',
        r'\brs+\b': '',
    }
    for pattern, replacement in replacements.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return re.sub(r'\s+', ' ', text).strip()


def _should_flush_tts_chunk(buffer: str, chars_since_flush: int) -> bool:
    stripped = buffer.rstrip()
    if not stripped:
        return False
    if stripped[-1:] in {".", "!", "?", "\n"}:
        return True
    if chars_since_flush >= _SOFT_CHARS_TO_FLUSH and stripped[-1:] in {",", ";", ":"}:
        return True
    if chars_since_flush >= _MAX_CHARS_TO_FLUSH and buffer[-1:].isspace():
        return True
    return False


def speak_stream(token_iterator: Iterator[str], emotions: dict | None = None) -> str:
    """Lê tokens em tempo real do LangGraph e despacha para enfileiramento PCM."""
    clear_interrupt()
    style, styledegree = "general", 1.0

    audio_queue: Queue = Queue(maxsize=12)
    playback_thread = threading.Thread(target=_playback_worker, args=(audio_queue,), daemon=True)
    playback_thread.start()
    time.sleep(0.05)

    sentence_buffer = ""
    full_response = ""
    futures = []
    chars_since_flush = 0
    next_chunk_id = 0

    for token in token_iterator:
        if _interrupt_event.is_set():
            _interrupt_context["spoken_so_far"] = full_response.strip()
            _interrupt_context["interrupted_at_char"] = len(full_response)
            break

        print(token, end="", flush=True)
        full_response += token
        sentence_buffer += token
        chars_since_flush += len(token)

        if _should_flush_tts_chunk(sentence_buffer, chars_since_flush):
            chunk_text = _clean_for_tts(sentence_buffer.strip())
            chunk_text = process_for_tts(chunk_text)

            if chunk_text:
                chunk_id = next_chunk_id
                next_chunk_id += 1
                t = threading.Thread(
                    target=_synthesize_sentence,
                    args=(chunk_id, chunk_text, style, styledegree, audio_queue),
                    daemon=True,
                )
                t.start()
                futures.append(t)
            sentence_buffer = ""
            chars_since_flush = 0

    if sentence_buffer.strip() and not _interrupt_event.is_set():
        chunk_text = _clean_for_tts(sentence_buffer.strip())
        chunk_text = process_for_tts(chunk_text)
        if chunk_text:
            chunk_id = next_chunk_id
            next_chunk_id += 1
            t = threading.Thread(
                target=_synthesize_sentence,
                args=(chunk_id, chunk_text, style, styledegree, audio_queue),
                daemon=True,
            )
            t.start()
            futures.append(t)

    for f in futures:
        f.join(timeout=20)

    audio_queue.put(("end", next_chunk_id))

    while not audio_queue.empty() and not _interrupt_event.is_set():
        time.sleep(0.05)

    playback_thread.join(timeout=30)

    try:
        import yuna.observability.bus as obs
        obs.emit("TTS_END", "tts", {"total_chars": len(full_response)})
    except Exception:
        pass

    return full_response


def speak(text: str, emotions: dict | None = None) -> None:
    """API de execução síncrona simples (Usada em revisões fonéticas)."""
    speak_stream(iter([text]), emotions)
