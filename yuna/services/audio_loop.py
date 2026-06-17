"""Loop de áudio com watchdog e recovery automático."""

from __future__ import annotations

import queue
import threading
import time

from yuna.services import vad, stt, standby as standby_service
from yuna.services.interrupts import is_interrupt

# Flag: quando True, desativa filtro de transcrições curtas
_review_mode = False

def set_review_mode(active: bool) -> None:
    """Ativa ou desativa o modo de revisão fonética.

    Quando ativo, o filtro que descarta transcrições curtas ou fillers
    (short_or_filler) é ignorado, permitindo que comandos como "confirma"
    ou "rejeita" sejam processados mesmo tendo menos de três tokens.
    """
    global _review_mode
    _review_mode = active

transcript_queue: queue.Queue[str] = queue.Queue()
current_partial: str = ""

_stop_event = threading.Event()
_loop_thread: threading.Thread | None = None
_watchdog_thread: threading.Thread | None = None
_last_activity: float = time.time()
_WATCHDOG_TIMEOUT = 30.0  # segundos sem atividade antes de recovery


def start() -> None:
    global _loop_thread, _watchdog_thread
    _stop_event.clear()
    _loop_thread = threading.Thread(
        target=_run,
        daemon=True,
        name="yuna-audio-loop",
    )
    _watchdog_thread = threading.Thread(
        target=_watchdog,
        daemon=True,
        name="yuna-audio-watchdog",
    )
    _loop_thread.start()
    _watchdog_thread.start()


def stop() -> None:
    _stop_event.set()


def _run() -> None:
    global _last_activity

    while not _stop_event.is_set():
        try:
            audio = vad.listen()
            _last_activity = time.time()

            if audio is None:
                continue

            # Slight pause to allow VAD processing to settle
            time.sleep(0.05)

            raw_text = stt.transcribe(audio)
            if not raw_text:
                continue

            # Normalização e filtragem de fillers / textos muito curtos
            cleaned = raw_text.strip().lower()
            filler_set = {"e aí", "e ai", "hum", "ah", "eh", "...", ".", ""}
            token_count = len(cleaned.split())

            # Palavras de interrupção nunca são descartadas, independente do tamanho
            _is_interrupt_phrase = is_interrupt(cleaned)

            # --- STANDBY CHECK (antes do filtro de fillers) ---
            # Wake words têm 1 token e seriam descartadas pelo filtro abaixo.
            # A verificação de standby DEVE ocorrer antes para garantir que
            # "volta", "acorda", "ativa" acordem a Yuna mesmo sendo curtas.
            if standby_service.is_standby():
                if standby_service.is_wake_word(cleaned):
                    standby_service.exit_standby()
                    try:
                        import yuna.observability.bus as obs
                        obs.emit("STANDBY_EXIT", "audio_loop", {"trigger": cleaned})
                    except Exception:
                        pass
                    # Envia sinal especial para a fila: main.py usa para emitir
                    # a confirmação de retorno da Yuna sem processar como turno.
                    transcript_queue.put("__WAKE__")
                else:
                    # Em standby e não é wake word: descarta silenciosamente
                    try:
                        import yuna.observability.bus as obs
                        obs.emit("STANDBY_BLOCKED", "audio_loop", {"text": cleaned})
                    except Exception:
                        pass
                continue

            # Quando não estamos em modo de revisão, aplica o filtro padrão de fillers e textos curtos
            if not _review_mode and not _is_interrupt_phrase and (cleaned in filler_set or token_count < 3):
                # Emit evento de descarte para observabilidade
                try:
                    import yuna.observability.bus as obs
                    obs.emit("TRANSCRIPT_DISCARDED", "audio_loop", {
                        "reason": "short_or_filler",
                        "text": cleaned,
                    })
                except Exception:
                    pass
                continue

            # Frases de standby: envia para a fila para que o main.py
            # chame tts.set_interrupt() e fale "tô quieta" antes de silenciar.
            # O main.py é o único responsável por chamar enter_standby().
            transcript_queue.put(cleaned)
            _last_activity = time.time()

        except Exception as e:
            if _stop_event.is_set():
                break
            err_str = str(e).lower()
            if "pointer" not in err_str and "stop" not in err_str:
                print(f"\n  [AUDIO_LOOP] erro: {e}")
            time.sleep(0.2)


def _watchdog() -> None:
    """Monitora atividade e reinicia o loop se necessário."""
    global _last_activity, _loop_thread

    while not _stop_event.is_set():
        time.sleep(5.0)

        if _stop_event.is_set():
            break

        # Verifica se o loop travou
        if _loop_thread and not _loop_thread.is_alive():
            print("\n  [WATCHDOG] audio_loop morreu — reiniciando...")
            try:
                import yuna.observability.bus as obs
                obs.emit("AUDIO_LOOP_RECOVERY", "watchdog", {
                    "reason": "thread_dead",
                })
            except Exception:
                pass

            _loop_thread = threading.Thread(
                target=_run,
                daemon=True,
                name="yuna-audio-loop",
            )
            _loop_thread.start()
            _last_activity = time.time()