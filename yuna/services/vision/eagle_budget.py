"""Controle de budget para chamadas cloud da visao de aguia."""

from __future__ import annotations

import datetime as _dt
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ActivityBudgetPolicy:
    """Politica de budget para uma atividade visual."""

    min_interval_seconds: float
    min_change_score: float
    cost: int = 1


class EagleBudget:
    """Controla frequencia, limite diario e cooldown por atividade."""

    def __init__(
        self,
        *,
        path: Path = Path("data/vision_budget.json"),
        daily_budget: int = 40,
        min_interval_seconds: float = 180.0,
        cooldown_seconds: float = 900.0,
        default_policy: ActivityBudgetPolicy | None = None,
        activity_policies: dict[str, ActivityBudgetPolicy] | None = None,
    ) -> None:
        self._path = path
        self._daily_budget = daily_budget
        self._cooldown_seconds = cooldown_seconds
        self._default_policy = default_policy or ActivityBudgetPolicy(
            min_interval_seconds=min_interval_seconds,
            min_change_score=0.05,
            cost=1,
        )
        self._activity_policies = activity_policies or {}
        self._last_call_by_activity: dict[str, float] = {}
        self._cooldown_until = 0.0

    def can_call(self, *, activity: str, change_score: float, forced: bool = False) -> tuple[bool, str]:
        """Retorna se a chamada cloud pode acontecer agora para a atividade."""
        normalized_activity = _normalize_activity(activity)
        policy = self._policy_for(normalized_activity)
        now = time.time()
        if now < self._cooldown_until:
            return False, f"provider em cooldown por {self._cooldown_until - now:.0f}s"

        usage = self._load_usage()
        used = int(usage["count"])
        if used + policy.cost > self._daily_budget:
            return False, f"budget diario esgotado ({used}/{self._daily_budget})"

        last_call = self._last_call_by_activity.get(normalized_activity, 0.0)
        elapsed = now - last_call
        if not forced and elapsed < policy.min_interval_seconds:
            remaining = policy.min_interval_seconds - elapsed
            return False, f"{normalized_activity}: intervalo minimo faltando {remaining:.0f}s"
        if not forced and last_call > 0 and change_score < policy.min_change_score:
            return (
                False,
                f"{normalized_activity}: mudanca visual baixa "
                f"({change_score:.2f} < {policy.min_change_score:.2f})",
            )
        return True, f"{normalized_activity}: budget disponivel"

    def record_success(self, *, activity: str) -> None:
        """Registra chamada bem sucedida."""
        normalized_activity = _normalize_activity(activity)
        policy = self._policy_for(normalized_activity)
        self._last_call_by_activity[normalized_activity] = time.time()
        usage = self._load_usage()
        usage["count"] = int(usage["count"]) + policy.cost
        by_activity = usage.setdefault("by_activity", {})
        if isinstance(by_activity, dict):
            by_activity[normalized_activity] = int(by_activity.get(normalized_activity, 0)) + policy.cost
        self._save_usage(usage)

    def record_rate_limit(self) -> None:
        """Ativa cooldown apos rate limit."""
        self._cooldown_until = time.time() + self._cooldown_seconds

    def _policy_for(self, activity: str) -> ActivityBudgetPolicy:
        return self._activity_policies.get(activity, self._default_policy)

    def _load_usage(self) -> dict[str, Any]:
        today = _dt.date.today().isoformat()
        if not self._path.is_file():
            return {"date": today, "count": 0, "by_activity": {}}
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception:
            return {"date": today, "count": 0, "by_activity": {}}
        if data.get("date") != today:
            return {"date": today, "count": 0, "by_activity": {}}
        data["count"] = int(data.get("count", 0))
        if not isinstance(data.get("by_activity"), dict):
            data["by_activity"] = {}
        return data

    def _save_usage(self, usage: dict[str, Any]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(usage, ensure_ascii=True, indent=2), encoding="utf-8")


def parse_activity_policies(raw: Any) -> dict[str, ActivityBudgetPolicy]:
    """Converte YAML/dict em politicas por atividade."""
    if not isinstance(raw, dict):
        return {}
    policies: dict[str, ActivityBudgetPolicy] = {}
    for activity, cfg in raw.items():
        if not isinstance(cfg, dict):
            continue
        policies[_normalize_activity(str(activity))] = ActivityBudgetPolicy(
            min_interval_seconds=float(cfg.get("min_interval_seconds", 300)),
            min_change_score=float(cfg.get("min_change_score", 0.08)),
            cost=max(1, int(cfg.get("cost", 1))),
        )
    return policies


def parse_default_policy(raw: Any, *, fallback_interval_seconds: float) -> ActivityBudgetPolicy:
    """Converte configuracao padrao do YAML em politica."""
    if not isinstance(raw, dict):
        return ActivityBudgetPolicy(
            min_interval_seconds=fallback_interval_seconds,
            min_change_score=0.05,
            cost=1,
        )
    return ActivityBudgetPolicy(
        min_interval_seconds=float(raw.get("min_interval_seconds", fallback_interval_seconds)),
        min_change_score=float(raw.get("min_change_score", 0.05)),
        cost=max(1, int(raw.get("cost", 1))),
    )


def _normalize_activity(activity: str) -> str:
    normalized = activity.strip().lower()
    return normalized or "desktop"
