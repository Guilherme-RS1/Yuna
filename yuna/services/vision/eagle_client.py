"""Cliente cloud opcional para a visao de aguia.

Suporta Gemini como provider principal e endpoints OpenAI-compatible para
Groq/OpenRouter. Falhas sao convertidas em ``EagleClientError`` para o daemon
decidir fallback, cooldown ou degradacao.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from io import BytesIO
from typing import Any

import httpx
from PIL import Image, ImageDraw

from yuna.core.config import get_env


class EagleClientError(RuntimeError):
    """Erro recuperavel de provider cloud."""


@dataclass(frozen=True)
class EagleResult:
    """Resultado normalizado da visao cloud."""

    provider: str
    summary: str
    confidence: float
    raw: dict[str, Any]


class EagleClient:
    """Executa analise visual profunda em provider cloud configurado."""

    def __init__(self, *, provider: str, model: str, endpoint: str, api_key_env: str) -> None:
        self.provider = provider
        self._model = model
        self._endpoint = endpoint
        self._api_key_env = api_key_env

    def analyze(self, image: Image.Image, *, activity: str, jpeg_quality: int = 80) -> EagleResult:
        """Analisa um frame e retorna resumo compacto."""
        return self.analyze_frames([image], activity=activity, jpeg_quality=jpeg_quality)

    def analyze_frames(
        self,
        images: list[Image.Image],
        *,
        activity: str,
        jpeg_quality: int = 80,
    ) -> EagleResult:
        """Analisa um frame ou mosaico de frames."""
        if not images:
            raise EagleClientError("nenhum frame para analisar")
        image = make_mosaic(images) if len(images) > 1 else images[0]
        if self.provider == "gemini":
            return self._analyze_gemini(image, activity=activity, jpeg_quality=jpeg_quality)
        if self.provider in {"groq", "openrouter"}:
            return self._analyze_openai_compatible(
                image,
                activity=activity,
                jpeg_quality=jpeg_quality,
            )
        raise EagleClientError(f"provider nao implementado: {self.provider}")

    def _analyze_gemini(self, image: Image.Image, *, activity: str, jpeg_quality: int) -> EagleResult:
        api_key = get_env(self._api_key_env)
        if not api_key:
            raise EagleClientError(f"chave ausente: {self._api_key_env}")
        image_b64 = _encode_jpeg(image, jpeg_quality)
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": _build_prompt(activity)},
                        {"inline_data": {"mime_type": "image/jpeg", "data": image_b64}},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.1, "response_mime_type": "application/json"},
        }
        url = self._endpoint.format(model=self._model)
        response = _post_json(
            url,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            payload=payload,
        )
        text = _extract_gemini_text(response)
        return _to_result(self.provider, _parse_json_text(text))

    def _analyze_openai_compatible(
        self,
        image: Image.Image,
        *,
        activity: str,
        jpeg_quality: int,
    ) -> EagleResult:
        api_key = get_env(self._api_key_env)
        if not api_key:
            raise EagleClientError(f"chave ausente: {self._api_key_env}")
        image_b64 = _encode_jpeg(image, jpeg_quality)
        payload = {
            "model": self._model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _build_prompt(activity)},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                        },
                    ],
                }
            ],
            "temperature": 0.1,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        if self.provider == "groq":
            payload["max_completion_tokens"] = 512
        else:
            payload["max_tokens"] = 512
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if self.provider == "openrouter":
            headers["HTTP-Referer"] = "https://localhost/yuna"
            headers["X-Title"] = "Yuna Vision"
        response = _post_json(self._endpoint, headers=headers, payload=payload)
        text = _extract_openai_text(response)
        return _to_result(self.provider, _parse_json_text(text))


def _post_json(url: str, *, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
    try:
        response = httpx.post(url, headers=headers, json=payload, timeout=20.0)
    except Exception as exc:
        raise EagleClientError(str(exc)) from exc
    if response.status_code == 429:
        raise EagleClientError("rate limit 429")
    if response.status_code >= 400:
        raise EagleClientError(f"erro cloud {response.status_code}: {response.text[:200]}")
    return response.json()


def make_mosaic(images: list[Image.Image], *, thumb_width: int = 426) -> Image.Image:
    """Cria um mosaico horizontal/grade simples para contexto temporal."""
    frames = [image.convert("RGB") for image in images]
    if len(frames) == 1:
        return frames[0]
    columns = min(3, len(frames))
    rows = (len(frames) + columns - 1) // columns
    thumbs: list[Image.Image] = []
    for frame in frames:
        ratio = thumb_width / max(frame.width, 1)
        size = (thumb_width, max(1, int(frame.height * ratio)))
        thumbs.append(frame.resize(size, Image.Resampling.LANCZOS))
    thumb_height = max(thumb.height for thumb in thumbs)
    mosaic = Image.new("RGB", (columns * thumb_width, rows * thumb_height), "black")
    draw = ImageDraw.Draw(mosaic)
    for index, thumb in enumerate(thumbs):
        x = (index % columns) * thumb_width
        y = (index // columns) * thumb_height
        mosaic.paste(thumb, (x, y))
        draw.text((x + 8, y + 8), f"frame {index + 1}", fill=(255, 255, 255))
    return mosaic


def _build_prompt(activity: str) -> str:
    return (
        "Analise a tela para uma assistente full-duplex. Responda apenas JSON compacto. "
        "Se houver mosaico, trate os frames em ordem temporal. "
        "Foque no que mudou, no que e util para conversa e no que a pessoa esta fazendo. "
        "Nao descreva detalhes irrelevantes. "
        f"Atividade estimada localmente: {activity}. "
        "Campos obrigatorios: scene_summary, important_text, user_context, risks_or_errors, confidence. "
        "Use listas curtas e confidence entre 0 e 1."
    )


def _encode_jpeg(image: Image.Image, quality: int) -> str:
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _extract_gemini_text(data: dict[str, Any]) -> str:
    candidates = data.get("candidates") or []
    if not candidates:
        return "{}"
    parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(str(part.get("text", "")) for part in parts)


def _extract_openai_text(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        return "{}"
    message = choices[0].get("message", {})
    content = message.get("content", "")
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return str(content)


def _parse_json_text(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.removeprefix("json").strip()
    try:
        parsed = json.loads(cleaned)
    except Exception:
        return {"scene_summary": cleaned[:420], "confidence": 0.45}
    if isinstance(parsed, dict):
        return _validate_payload(parsed)
    return {"scene_summary": str(parsed)[:420], "confidence": 0.45}


def _to_result(provider: str, parsed: dict[str, Any]) -> EagleResult:
    summary = _build_summary(parsed)
    confidence = _safe_confidence(parsed.get("confidence", 0.65))
    return EagleResult(provider=provider, summary=summary[:420], confidence=confidence, raw=parsed)


def _validate_payload(parsed: dict[str, Any]) -> dict[str, Any]:
    return {
        "scene_summary": _clean_text(parsed.get("scene_summary"), 420),
        "important_text": _clean_list(parsed.get("important_text"), 6),
        "important_objects": _clean_list(parsed.get("important_objects"), 8),
        "user_context": _clean_text(parsed.get("user_context"), 260),
        "risks_or_errors": _clean_list(parsed.get("risks_or_errors"), 5),
        "confidence": _safe_confidence(parsed.get("confidence", 0.65)),
    }


def _build_summary(parsed: dict[str, Any]) -> str:
    parts: list[str] = []
    scene_summary = _clean_text(parsed.get("scene_summary"), 260)
    user_context = _clean_text(parsed.get("user_context"), 200)
    risks = _clean_list(parsed.get("risks_or_errors"), 3)
    important_text = _clean_list(parsed.get("important_text"), 3)
    if scene_summary:
        parts.append(scene_summary)
    if user_context and user_context not in parts:
        parts.append(user_context)
    if important_text:
        parts.append("Texto: " + "; ".join(important_text))
    if risks:
        parts.append("Atencao: " + "; ".join(risks))
    return " ".join(parts).strip()


def _clean_text(value: Any, max_chars: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _clean_list(value: Any, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = _clean_text(item, 140)
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(text)
        if len(cleaned) >= limit:
            break
    return cleaned


def _safe_confidence(value: Any) -> float:
    try:
        confidence = float(value or 0.65)
    except (TypeError, ValueError):
        confidence = 0.65
    return max(0.0, min(confidence, 1.0))
