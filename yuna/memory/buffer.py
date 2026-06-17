"""Buffer de conversa da sessão atual."""

from __future__ import annotations

from typing import List, Dict


class ConversationBuffer:
    def __init__(self) -> None:
        self._messages: List[Dict[str, str]] = []
        self.active_focus: str = ""           # tema dominante atual
        self.conversation_mode: str = "casual" # modo detectado
        self.dominant_emotion: str = ""        # emoção dominante da sessão

    def add(self, role: str, content: str) -> None:
        self._messages.append({"role": role, "content": content})

    def update_focus(self, focus: str) -> None:
        """Atualiza o tema dominante da conversa."""
        if focus and focus != self.active_focus:
            self.active_focus = focus

    def update_mode(self, mode: str) -> None:
        self.conversation_mode = mode

    def get_all(self) -> List[Dict[str, str]]:
        return list(self._messages)

    def get_last(self, n: int = 6) -> List[Dict[str, str]]:
        return self._messages[-n:]

    def clear(self) -> None:
        self._messages.clear()
        self.active_focus = ""
        self.conversation_mode = "casual"
        self.dominant_emotion = ""


buffer = ConversationBuffer()