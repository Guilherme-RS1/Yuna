"""Serviço de acesso ao LLM da Yuna.

Hierarquia de fallback:
1. Mistral
2. Groq 70B
3. Groq 8B
4. OpenRouter
"""

from __future__ import annotations

from typing import Iterator, Any
import time

from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from yuna.core.config import get_env
import yuna.observability.bus as obs

_GROQ_70B = "llama-3.3-70b-versatile"
_GROQ_8B = "llama-3.1-8b-instant"
_OPENROUTER_MODEL = "meta-llama/llama-3.3-70b-instruct:free"
_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
_MISTRAL_MODEL = "mistral-small-latest"
_MISTRAL_BASE_URL = "https://api.mistral.ai/v1"

_RATE_LIMIT_KEYS = ["429", "rate limit", "credits", "quota", "exceeded", "esgotado"]


def _is_rate_limit(error: Exception) -> bool:
    return any(k in str(error).lower() for k in _RATE_LIMIT_KEYS)


def _build_messages(prompt: str, system: str) -> list[Any]:
    """Constrói a lista de mensagens para o LLM.

    Usa tipagem explícita para evitar que o mypy infira ``list`` genérico.
    """
    messages: list[Any] = []
    if system:
        messages.append(SystemMessage(content=system))
    messages.append(HumanMessage(content=prompt))
    return messages


def _stream_mistral(messages: list) -> Iterator[str]:
    """Stream response from Mistral provider."""

    start_time = time.time()
    full_response = ""

    client = ChatOpenAI(
        model=_MISTRAL_MODEL,
        api_key=get_env("MISTRAL_API_KEY"),
        base_url=_MISTRAL_BASE_URL,
        temperature=1.15,
        timeout=12,
    )

    for chunk in client.stream(messages):
        if hasattr(chunk, "content") and chunk.content:
            full_response += chunk.content
            yield chunk.content

    elapsed = time.time() - start_time

    # Provider respondeu
    obs.emit("LLM_METRICS", "llm", {
        "provider": "Mistral",
        "ms": elapsed * 1000,
        "tokens_estimated": len(full_response.split()),
    })


def _stream_openrouter(messages: list) -> Iterator[str]:
    client = ChatOpenAI(
        model=_OPENROUTER_MODEL,
        api_key=get_env("OPENROUTER_API_KEY"),
        base_url=_OPENROUTER_BASE_URL,
        temperature=0.9,
        timeout=8,
    )
    for chunk in client.stream(messages):
        if hasattr(chunk, "content") and chunk.content:
            yield chunk.content


def _stream_groq(messages: list, model: str) -> Iterator[str]:
    client = ChatGroq(
        model=model,
        api_key=get_env("GROQ_API_KEY") or "",  # type: ignore
        temperature=0.9,
        timeout=15,
    )
    messages_with_prefix = messages + [
        {"role": "assistant", "content": "*suspira* "}
    ]
    for chunk in client.stream(messages_with_prefix):
        if hasattr(chunk, "content") and chunk.content:
            # Garantir que o tipo retornado seja ``str``
            yield str(chunk.content)


def stream(prompt: str, system: str = "") -> Iterator[str]:
    """Streaming com fallback: Mistral → Groq 70B → Groq 8B → OpenRouter.

    Yields tokens incrementalmente — nunca bloqueia esperando resposta
    completa. Consumidores devem iterar e processar cada token.
    """
    messages = _build_messages(prompt, system)

    # Nível 1 — Mistral
    try:
        yielded = False
        for chunk in _stream_mistral(messages):
            yielded = True
            yield chunk
        if yielded:
            return

    except Exception as e:
        label = "esgotado" if _is_rate_limit(e) else f"erro: {e}"
        print(f"\n  [→ Groq 70B] Mistral {label}")

        # Quando fallback acontece
        obs.emit("PROVIDER_FALLBACK", "llm", {
            "from_provider": "Mistral",
            "to_provider": "Groq 70B",
            "reason": label,
        })

    # Nível 2 — Groq 70B
    try:
        yielded = False
        for chunk in _stream_groq(messages, _GROQ_70B):
            yielded = True
            yield chunk
        if yielded:
            return

    except Exception as e:
        label = "esgotado" if _is_rate_limit(e) else f"erro: {e}"
        print(f"\n  [→ Groq 8B] Groq 70B {label}")

        # Quando fallback acontece
        obs.emit("PROVIDER_FALLBACK", "llm", {
            "from_provider": "Groq 70B",
            "to_provider": "Groq 8B",
            "reason": label,
        })

    # Nível 3 — Groq 8B
    try:
        yielded = False
        for chunk in _stream_groq(messages, _GROQ_8B):
            yielded = True
            yield chunk
        if yielded:
            return

    except Exception as e:
        label = "esgotado" if _is_rate_limit(e) else f"erro: {e}"
        print(f"\n  [→ OpenRouter] Groq 8B {label}")

        # Quando fallback acontece
        obs.emit("PROVIDER_FALLBACK", "llm", {
            "from_provider": "Groq 8B",
            "to_provider": "OpenRouter",
            "reason": label,
        })

    # Nível 4 — OpenRouter
    try:
        for chunk in _stream_openrouter(messages):
            yield chunk

    except Exception as e:
        yield f"\n[OFFLINE] Todos os providers falharam: {e}"


def invoke(prompt: str, system: str = "") -> str:
    return "".join(stream(prompt, system))