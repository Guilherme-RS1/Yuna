"""Contexto web assíncrono para grounding leve da Yuna."""

from __future__ import annotations

import datetime as _dt
import json
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import yaml

import yuna.observability.bus as obs
from yuna.core.config import get_env


@dataclass(frozen=True)
class WebSearchRequest:
    query: str
    reason: str
    source: str


class WebContextService:
    """Executa buscas web em background e publica contexto compacto por evento."""

    def __init__(self, config_path: Path = Path("config/web.yaml")) -> None:
        self._config_path = config_path
        self._stop_event = threading.Event()
        self._queue: queue.Queue[WebSearchRequest] = queue.Queue(maxsize=20)
        self._thread: threading.Thread | None = None
        self._last_query_at: dict[str, float] = {}
        self._cooldown_until = 0.0
        self._load_config()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        obs.register_handler(self._handle_event)
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="WebContextService", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._queue.put_nowait(WebSearchRequest(query="", reason="stop", source="system"))
        except queue.Full:
            pass
        if self._thread:
            self._thread.join(timeout=3.0)

    def _load_config(self) -> None:
        cfg: dict[str, Any] = {}
        if self._config_path.is_file():
            try:
                cfg = yaml.safe_load(self._config_path.read_text(encoding="utf-8")) or {}
            except Exception:
                cfg = {}

        search_cfg = cfg.get("search", {})
        exa_cfg = cfg.get("exa", {})
        brave_cfg = cfg.get("brave", {})
        cache_cfg = cfg.get("cache", {})

        self._enabled = bool(search_cfg.get("enabled", True))
        self._provider = str(search_cfg.get("provider", "exa")).strip().lower()
        self._daily_budget = int(search_cfg.get("daily_budget", 100))
        self._min_interval_seconds = float(search_cfg.get("min_interval_seconds", 20))
        self._dedupe_ttl_seconds = float(search_cfg.get("dedupe_ttl_seconds", 300))
        self._cooldown_seconds = float(search_cfg.get("cooldown_seconds", 900))
        self._max_results = max(1, min(int(search_cfg.get("max_results", 5)), 10))
        self._max_summary_chars = int(search_cfg.get("max_summary_chars", 900))
        self._usage_path = Path(str(search_cfg.get("usage_path", "data/web_budget.json")))

        exa_contents_cfg = exa_cfg.get("contents", {}) or {}
        self._exa_api_key_env = str(exa_cfg.get("api_key_env", "EXA_API_KEY"))
        self._exa_endpoint = str(exa_cfg.get("endpoint", "https://api.exa.ai/search"))
        self._exa_type = str(exa_cfg.get("type", "auto"))
        self._exa_include_text = bool(exa_contents_cfg.get("text", True))
        self._exa_include_highlights = bool(exa_contents_cfg.get("highlights", True))

        self._brave_api_key_env = str(brave_cfg.get("api_key_env", "BRAVE_SEARCH_API_KEY"))
        self._brave_endpoint = str(brave_cfg.get("endpoint", "https://api.search.brave.com/res/v1/web/search"))
        self._brave_country = str(brave_cfg.get("country", "br"))
        self._brave_language = str(brave_cfg.get("search_lang", "pt-br"))
        self._cache_ttl_seconds = float(cache_cfg.get("ttl_seconds", 900))

    def _handle_event(self, evt: dict) -> None:
        if evt.get("event") != obs.WEB_SEARCH_REQUESTED:
            return
        data = evt.get("data", {}) or {}
        query = " ".join(str(data.get("query") or "").split())
        if not query:
            return
        request = WebSearchRequest(
            query=query[:240],
            reason=str(data.get("reason") or "unspecified")[:160],
            source=str(evt.get("source") or "unknown"),
        )
        try:
            self._queue.put_nowait(request)
        except queue.Full:
            obs.emit(obs.WEB_SEARCH_SKIPPED, "web_context", {"query": request.query, "reason": "fila cheia"})

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                request = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if self._stop_event.is_set() or not request.query:
                continue
            self._process(request)

    def _process(self, request: WebSearchRequest) -> None:
        allowed, reason = self._can_search(request.query)
        if not allowed:
            obs.emit(obs.WEB_SEARCH_SKIPPED, "web_context", {"query": request.query, "reason": reason})
            return

        provider_key_env = self._provider_key_env()
        if not provider_key_env:
            obs.emit(
                obs.WEB_SEARCH_SKIPPED,
                "web_context",
                {"query": request.query, "reason": f"provider nao implementado: {self._provider}"},
            )
            return

        api_key = get_env(provider_key_env)
        if not self._enabled or not api_key:
            obs.emit(
                obs.WEB_SEARCH_SKIPPED,
                "web_context",
                {"query": request.query, "reason": f"web desativada ou chave ausente: {provider_key_env}"},
            )
            return

        try:
            if self._provider == "exa":
                payload = self._search_exa(request.query, api_key)
            else:
                payload = self._search_brave(request.query, api_key)
        except WebRateLimitedError as exc:
            self._cooldown_until = time.time() + self._cooldown_seconds
            obs.emit(obs.WEB_PROVIDER_RATE_LIMITED, "web_context", {"provider": self._provider, "error": str(exc)})
            return
        except Exception as exc:
            obs.emit(obs.WEB_SEARCH_SKIPPED, "web_context", {"query": request.query, "reason": str(exc)[:240]})
            return

        self._record_success(request.query)
        context = self._to_context(request, payload, self._provider)
        obs.emit(obs.WEB_SEARCH_UPDATED, "web_context", context)

    def _provider_key_env(self) -> str | None:
        if self._provider == "exa":
            return self._exa_api_key_env
        if self._provider == "brave":
            return self._brave_api_key_env
        return None

    def _can_search(self, query: str) -> tuple[bool, str]:
        now = time.time()
        if now < self._cooldown_until:
            return False, f"provider em cooldown por {self._cooldown_until - now:.0f}s"
        if self._usage_count_today() >= self._daily_budget:
            return False, f"budget diario esgotado ({self._daily_budget})"

        normalized = _normalize_query(query)
        last_same = self._last_query_at.get(normalized, 0.0)
        if now - last_same < self._dedupe_ttl_seconds:
            return False, "busca duplicada em janela curta"
        if self._last_query_at:
            last_any = max(self._last_query_at.values())
            if now - last_any < self._min_interval_seconds:
                return False, f"intervalo minimo faltando {self._min_interval_seconds - (now - last_any):.0f}s"
        return True, "ok"

    def _search_brave(self, query: str, api_key: str) -> dict[str, Any]:
        response = httpx.get(
            self._brave_endpoint,
            headers={
                "Accept": "application/json",
                "X-Subscription-Token": api_key,
            },
            params={
                "q": query,
                "count": self._max_results,
                "country": self._brave_country,
                "search_lang": self._brave_language,
                "safesearch": "moderate",
            },
            timeout=12.0,
        )
        if response.status_code in {429, 402}:
            raise WebRateLimitedError(f"brave status {response.status_code}")
        response.raise_for_status()
        return response.json()

    def _search_exa(self, query: str, api_key: str) -> dict[str, Any]:
        response = httpx.post(
            self._exa_endpoint,
            headers={
                "Content-Type": "application/json",
                "x-api-key": api_key,
            },
            json={
                "query": query,
                "numResults": self._max_results,
                "type": self._exa_type,
                "contents": {
                    "text": self._exa_include_text,
                    "highlights": self._exa_include_highlights,
                },
            },
            timeout=12.0,
        )
        if response.status_code in {429, 402}:
            raise WebRateLimitedError(f"exa status {response.status_code}")
        response.raise_for_status()
        return response.json()

    def _to_context(self, request: WebSearchRequest, payload: dict[str, Any], provider: str) -> dict[str, Any]:
        if provider == "exa":
            results = self._exa_results(payload)
        else:
            results = self._brave_results(payload)

        lines = []
        for result in results[:4]:
            snippet = result.get("snippet") or ""
            if snippet:
                lines.append(f"{result['title']}: {snippet}")
            else:
                lines.append(result["title"])
        summary = _clean_text(" ".join(lines), self._max_summary_chars)
        return {
            "schema_version": 1,
            "provider": provider,
            "query": request.query,
            "reason": request.reason,
            "summary": summary,
            "sources": results[:4],
            "confidence": 0.74 if results else 0.2,
            "updated_at": _dt.datetime.now().isoformat(timespec="seconds"),
            "ttl_seconds": self._cache_ttl_seconds,
        }

    def _brave_results(self, payload: dict[str, Any]) -> list[dict[str, str]]:
        results = []
        for item in (payload.get("web") or {}).get("results", [])[: self._max_results]:
            title = _clean_text(item.get("title"), 120)
            url = _clean_text(item.get("url"), 240)
            description = _clean_text(item.get("description"), 220)
            if title and url:
                results.append({"title": title, "url": url, "snippet": description})
        return results

    def _exa_results(self, payload: dict[str, Any]) -> list[dict[str, str]]:
        results = []
        for item in (payload.get("results") or [])[: self._max_results]:
            title = _clean_text(item.get("title"), 120)
            url = _clean_text(item.get("url"), 240)
            snippet = _clean_text(_exa_snippet(item), 220)
            if title and url:
                results.append({"title": title, "url": url, "snippet": snippet})
        return results

    def _record_success(self, query: str) -> None:
        self._last_query_at[_normalize_query(query)] = time.time()
        usage = self._load_usage()
        usage["count"] = int(usage.get("count", 0)) + 1
        self._save_usage(usage)

    def _usage_count_today(self) -> int:
        return int(self._load_usage().get("count", 0))

    def _load_usage(self) -> dict[str, Any]:
        today = _dt.date.today().isoformat()
        if not self._usage_path.is_file():
            return {"date": today, "count": 0}
        try:
            data = json.loads(self._usage_path.read_text(encoding="utf-8"))
        except Exception:
            return {"date": today, "count": 0}
        if data.get("date") != today:
            return {"date": today, "count": 0}
        data["count"] = int(data.get("count", 0))
        return data

    def _save_usage(self, usage: dict[str, Any]) -> None:
        self._usage_path.parent.mkdir(parents=True, exist_ok=True)
        self._usage_path.write_text(json.dumps(usage, ensure_ascii=True, indent=2), encoding="utf-8")


class WebRateLimitedError(RuntimeError):
    """Rate limit ou falta de credito do provider web."""


def _normalize_query(query: str) -> str:
    return " ".join(query.lower().split())


def _exa_snippet(item: dict[str, Any]) -> str:
    highlights = item.get("highlights")
    if isinstance(highlights, list) and highlights:
        return " ".join(str(value) for value in highlights[:2])
    return str(item.get("summary") or item.get("text") or "")


def _clean_text(value: Any, max_chars: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."
