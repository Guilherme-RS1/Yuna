"""Gerenciamento de estado de áudio para controle de turnos.

Este módulo centraliza o estado operacional da camada de áudio, permitindo
isolar a captura de fala (VAD) durante a reprodução de TTS e aplicar um
cool‑down após o término da fala sintetizada. O design segue o padrão
desacoplado descrito no ``ARCHITECTURE.md`` – nenhum componente de ``brain``
ou ``cognition`` depende diretamente deste módulo.
"""

from __future__ import annotations

import enum
import threading

__all__ = ["AudioMode", "set_mode", "get_mode", "start_cooldown", "is_cooldown_active"]


class AudioMode(str, enum.Enum):
    """Modos possíveis do pipeline de áudio.

    * ``IDLE`` – captura normal habilitada.
    * ``PLAYING`` – TTS está reproduzindo áudio.
    * ``COOLDOWN`` – período de espera após a reprodução antes de aceitar
      nova captura de fala.
    """

    IDLE = "idle"
    PLAYING = "playing"
    COOLDOWN = "cooldown"

_mode_lock = threading.Lock()
_current_mode: AudioMode = AudioMode.IDLE
_cooldown_timer: threading.Timer | None = None


def set_mode(mode: AudioMode) -> None:
    """Define o modo atual de forma thread‑safe."""
    with _mode_lock:
        global _current_mode
        _current_mode = mode


def get_mode() -> AudioMode:
    """Retorna o modo atual de forma thread‑safe."""
    with _mode_lock:
        return _current_mode


def start_cooldown(duration_ms: int = 1500) -> None:
    """Inicia o cooldown pós‑TTS.

    O modo passa para ``COOLDOWN`` e, após *duration_ms* milissegundos,
    volta automaticamente para ``IDLE``. Se já houver um timer ativo ele é
    cancelado antes de iniciar o novo.
    """
    def _end_cooldown() -> None:
        set_mode(AudioMode.IDLE)

    with _mode_lock:
        global _cooldown_timer
        if _cooldown_timer is not None:
            _cooldown_timer.cancel()
        set_mode(AudioMode.COOLDOWN)
        _cooldown_timer = threading.Timer(duration_ms / 1000.0, _end_cooldown)
        _cooldown_timer.start()


def is_cooldown_active() -> bool:
    """Indica se o cooldown está ativo no momento."""
    return get_mode() == AudioMode.COOLDOWN
