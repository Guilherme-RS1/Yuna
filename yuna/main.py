"""Ponto de entrada da Yuna — full-duplex."""

from __future__ import annotations

import concurrent.futures
import queue
import threading
from typing import Any

import yuna.observability.bus as obs

from yuna.brain.graph import graph
from yuna.cognition.persona import get_persona
from yuna.services import audio_loop, backchanneling, tts, standby
from yuna.services.vision.vision_daemon import VisionDaemon
from yuna.services.web_context import WebContextService
from yuna.services.tts import get_interrupt_context, clear_interrupt_context
from yuna.services.vad import tts_started, tts_stopped
from yuna.services.phonetic.state import set_mode, OperationalMode
from yuna.services.audio_loop import set_review_mode
from yuna.services.phonetic.helpers import _wait_review_command
from yuna.services.phonetic.parser import parse_review_intent, ReviewIntent
from yuna.services.interrupts import is_interrupt
from yuna.services.phonetic.review import (
    has_pending, get_next_pending, approve, reject, format_review_message
)
from yuna.cognition.reflection import run_reflection
from yuna.observability.session import start_session, end_session

from yuna.memory.consolidator import consolidate_async

_EXIT_WORDS = ["tchau", "sair", "exit"]


def _is_clear_exit(text: str) -> bool:
    """Só fecha se o texto for predominantemente uma palavra de saída."""
    words = text.lower().strip().split()
    has_exit = any(w in _EXIT_WORDS for w in words)
    # Máximo 4 palavras para ser considerado comando de saída claro
    return has_exit and len(words) <= 4


def _handle_phonetic_review_voice() -> None:
    """Bloqueia e resolve revisões fonéticas por voz com tolerância a alucinações do STT.

    Ativa o ``review_mode`` no ``audio_loop`` para que comandos curtos como
    "confirma" ou "rejeita" não sejam descartados pelo filtro de fillers.
    """
    # Ativa modo de revisão fonética
    set_review_mode(True)
    try:
        while has_pending():
            result = get_next_pending()
            if not result:
                break
            word, suggestion = result
            current_suggestion = suggestion

            print(format_review_message(word, current_suggestion))
            # Signal that we are entering phonetic review mode for other services
            set_mode(OperationalMode.PHONETIC_REVIEW)

            print(f"  🔊 Yuna falando: '{current_suggestion}'")
            tts_started()
            tts.speak(current_suggestion)
            tts_stopped()

            print("  🎙 Fale 'confirma', 'rejeita' ou 'repetir'\n")

            while True:
                # Wait for a command from the main transcript queue with a safe timeout
                decision = _wait_review_command(audio_loop.transcript_queue, timeout=5.0)
                if decision is None:
                    # No command received; continue waiting
                    continue

                print(f"  Você disse: '{decision}'")

                intent = parse_review_intent(decision)

                if intent is ReviewIntent.APPROVE:
                    pronunciation = approve(word, override=current_suggestion)
                    print(f"  [FONÉTICA] ✅ salvo: '{word}' → '{pronunciation}'\n")
                    break

                if intent is ReviewIntent.REJECT:
                    reject(word)
                    print(f"  [FONÉTICA] ❌ '{word}' ignorada.\n")
                    break

                if intent is ReviewIntent.REPEAT:
                    print(f"  🔄 Gerando nova sugestão para '{word}'...")
                    from yuna.services.phonetic.generator import generate
                    current_suggestion = generate(word)
                    print(f"  Nova sugestão: '{current_suggestion}'")
                    print(f"  🔊 Yuna falando: '{current_suggestion}'")
                    tts.speak(current_suggestion)
                    print("  🎙 Fale 'confirma', 'rejeita' ou 'repetir'\n")
                    continue

                # UNKNOWN intent
                print("  ⚠️  Não entendi. Fale 'confirma', 'rejeita' ou 'repetir'.")
                tts_started()
                tts.speak("confirma, rejeita ou repetir?")
                tts_stopped()
        # End of while has_pending loop
    finally:
        # Garante que o modo de revisão seja desativado e o modo operacional volte ao normal
        set_review_mode(False)
        set_mode(OperationalMode.NORMAL)


def _handle_phonetic_review_text() -> None:
    """Bloqueia e resolve revisões fonéticas por texto."""
    while has_pending():
        result = get_next_pending()
        if not result:
            break
        word, suggestion = result
        current_suggestion = suggestion

        print(format_review_message(word, current_suggestion))
        print(f"  🔊 Yuna falando: '{current_suggestion}'")
        tts.speak(current_suggestion)

        while True:
            decision = input("  Sua decisão: ").strip().lower()
            if not decision:
                continue

            if decision in ("confirma", "1"):
                pronunciation = approve(word, override=current_suggestion)
                print(f"  [FONÉTICA] ✅ salvo: '{word}' → '{pronunciation}'\n")
                break
            elif decision in ("rejeita", "2"):
                reject(word)
                print(f"  [FONÉTICA] ❌ '{word}' ignorada.\n")
                break
            elif decision in ("repetir", "3"):
                from yuna.services.phonetic.generator import generate
                current_suggestion = generate(word)
                print(f"  Nova sugestão: '{current_suggestion}'")
def _process_turn(
    compiled: Any,
    text: str,
    persona: str,
    interrupt_ctx: dict,
) -> dict[str, Any]:
    """Executa um turno completo do grafo e retorna o resultado.

    Projetado para rodar em thread separada via ThreadPoolExecutor.
    Não levanta exceções — erros são retornados como dicionário vazio.
    """
    initial_state = {
        "user_input": text,
        "metadata": {
            "persona": persona,
            "mode": "voice",
            "interrupt_context": interrupt_ctx,
        },
    }
    obs.emit("USER_INPUT", "main", {"text": text, "mode": "voice"})
    print("Yuna: ", end="", flush=True)
    try:
        result = compiled.invoke(initial_state)
    except Exception as exc:
        obs.emit("TURN_ERROR", "main", {"error": str(exc)})
        return {}
    response_text = result.get("response", "")
    obs.emit("ASSISTANT_RESPONSE", "main", {"text": response_text, "latency_ms": 0})
    print()
    return result


def run_voice() -> None:
    """Execução principal do modo voz.

    Instancia e inicia o ``VisionDaemon`` para que o contexto visual seja
    atualizado em background. Garante que o daemon seja finalizado ao encerrar
    a sessão, evitando threads zumbis.
    """
    session_id = start_session()
    compiled = graph.compile()
    persona = get_persona()
    audio_loop.start()

    # Instancia e inicia o VisionDaemon (thread daemon) – desacoplado e resiliente.
    vision_daemon = VisionDaemon()
    vision_daemon.start()
    web_context = WebContextService()
    web_context.start()

    print(f"Yuna online. Session: {session_id}\n")

    try:
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="yuna-turn")
        current_future: concurrent.futures.Future[dict[str, Any]] | None = None
        last_emotions: dict[str, float] = {}

        while True:
            if has_pending():
                _handle_phonetic_review_voice()
                continue

            # Coleta resultado do turno anterior se finalizado
            if current_future is not None and current_future.done():
                try:
                    turn_result = current_future.result()
                    last_emotions = turn_result.get("emotions_pack", last_emotions)
                except Exception:
                    pass
                current_future = None

            try:
                text = audio_loop.transcript_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            except KeyboardInterrupt:
                print("\nYuna: Interrompido pelo usuário. Encerrando…")
                break

            if not text:
                continue

            if text == "__WAKE__":
                print("Yuna: Tô de volta.")
                tts_started()
                tts.speak("tô de volta.")
                tts_stopped()
                continue

            print(f"Você: {text}")

            if is_interrupt(text):
                tts.set_interrupt()
                obs.emit("INTERRUPTION", "main", {"trigger": text})
                # Cancela turno em curso se ainda estiver processando
                if current_future is not None and not current_future.done():
                    current_future.cancel()
                    current_future = None

                # Verifica se junto com a interrupção deve entrar em standby
                if standby.is_standby_trigger(text):
                    standby.enter_standby()
                    obs.emit("STANDBY_ENTER", "main", {"trigger": text})
                    # Fala uma confirmação curta antes de silenciar
                continue

            if _is_clear_exit(text):
                obs.emit("EXIT_COMMAND_DETECTED", "main", {"text": text, "confirmed": True})
                print("Yuna: Tchau.")
                audio_loop.stop()
                threading.Thread(
                    target=run_reflection, args=(last_emotions,), daemon=True
                ).start()
                consolidate_async(max_episodes=20)
                end_session(last_emotions)
                break

            if backchanneling.is_backchannel(text):
                response = backchanneling.get_response(text)
                if response:
                    print(f"Yuna: {response}")
                    obs.emit("BACKCHANNEL", "main", {"input": text, "response": response})
                    tts_started()
                    tts.speak(response)
                    tts_stopped()
                    continue

            # Se há turno em curso, interrompe o TTS e substitui pela nova fala
            if current_future is not None and not current_future.done():
                tts.set_interrupt()
                current_future.cancel()

            interrupt_ctx = get_interrupt_context()
            if interrupt_ctx:
                clear_interrupt_context()

            current_future = executor.submit(
                _process_turn, compiled, text, persona, interrupt_ctx
            )

    finally:
        executor.shutdown(wait=False)
        audio_loop.stop()
        web_context.stop()
        vision_daemon.stop()


def run_text() -> None:
    """Execução principal do modo texto.

    Também instancia o ``VisionDaemon`` para que o contexto visual seja
    atualizado mesmo em sessões de texto, garantindo consistência entre os
    modos. O daemon é finalizado no bloco ``finally`` para evitar threads
    zumbis.
    """
    compiled = graph.compile()
    persona = get_persona()
    last_emotions: dict[str, float] = {}
    # Inicia o VisionDaemon para sessões de texto.
    vision_daemon = VisionDaemon()
    vision_daemon.start()
    web_context = WebContextService()
    web_context.start()
    try:
        while True:
            if has_pending():
                _handle_phonetic_review_text()
                continue

            user_input = input("Você: ").strip()
            if not user_input:
                continue

            if _is_clear_exit(user_input):
                print("Yuna: Tchau.")
                audio_loop.stop()
                threading.Thread(target=run_reflection, args=(last_emotions,), daemon=True).start()
                consolidate_async(max_episodes=20)
                end_session(last_emotions)
                break

            if is_interrupt(user_input):
                tts.set_interrupt()
                continue

            obs.emit("USER_INPUT", "main", {"text": user_input, "mode": "text"})

            initial_state = {
                "user_input": user_input,
                "metadata": {
                    "persona": persona,
                    "mode": "text",
                },
            }

            print("Yuna: ", end="", flush=True)
            result = compiled.invoke(initial_state)
            last_emotions = result.get("emotions_pack", {})
            print()
    finally:
        # Garantir que o daemon de visão seja finalizado.
        web_context.stop()
        vision_daemon.stop()
if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "text"
    if mode == "voice":
        run_voice()
    else:
        run_text()
