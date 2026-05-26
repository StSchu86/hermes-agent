"""Rate-limit/quota-header based model failover.

This module implements an optional proactive failover that switches to the
next configured fallback provider after a provider response exposes rate-limit
or quota headers showing that the current bucket is nearly exhausted.

Unlike ``token_budget_failover`` this is NOT about the model context window.
It only acts on provider-supplied quota/rate-limit state.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping

logger = logging.getLogger(__name__)

_DEFAULT_MIN_USAGE_RATIO = 0.90
_DEFAULT_BUCKETS = ("requests_min", "requests_hour", "tokens_min", "tokens_hour")


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on", "enabled"}:
            return True
        if normalized in {"0", "false", "no", "off", "disabled"}:
            return False
    return default


def _as_ratio(value: Any, default: float = _DEFAULT_MIN_USAGE_RATIO) -> float:
    try:
        ratio = float(value)
    except (TypeError, ValueError):
        return default
    # Treat values like 90 as percent for convenience.
    if ratio > 1:
        ratio = ratio / 100.0
    if ratio <= 0 or ratio >= 1:
        return default
    return ratio


def get_quota_failover_config(agent: Any) -> dict[str, Any]:
    """Return normalized quota failover config from the agent.

    Supported config shape:

    agent:
      quota_failover:
        enabled: true
        min_usage_ratio: 0.90
        buckets: [requests_min, requests_hour, tokens_min, tokens_hour]
    """

    cfg = getattr(agent, "_quota_failover_config", None) or {}
    if not isinstance(cfg, Mapping):
        cfg = {}
    buckets = cfg.get("buckets", _DEFAULT_BUCKETS)
    if not isinstance(buckets, (list, tuple)):
        buckets = _DEFAULT_BUCKETS
    buckets = tuple(str(b).strip() for b in buckets if str(b).strip())
    return {
        "enabled": _as_bool(cfg.get("enabled"), False),
        "min_usage_ratio": _as_ratio(
            cfg.get("min_usage_ratio", cfg.get("threshold", _DEFAULT_MIN_USAGE_RATIO)),
            _DEFAULT_MIN_USAGE_RATIO,
        ),
        "buckets": buckets or _DEFAULT_BUCKETS,
    }


def maybe_activate_quota_failover(agent: Any, state: Any) -> bool:
    """Switch to the next fallback if provider quota headers are near exhausted.

    Returns True if a fallback was activated. The current response can continue;
    the updated provider/model will be used for the next API request, carrying
    the same in-memory conversation state forward.
    """

    cfg = get_quota_failover_config(agent)
    if not cfg["enabled"] or state is None:
        return False
    if getattr(agent, "_fallback_index", 0) >= len(getattr(agent, "_fallback_chain", []) or []):
        return False

    threshold = float(cfg["min_usage_ratio"])
    hot = []
    for attr in cfg["buckets"]:
        bucket = getattr(state, attr, None)
        limit = int(getattr(bucket, "limit", 0) or 0)
        remaining = int(getattr(bucket, "remaining", 0) or 0)
        if limit <= 0:
            continue
        used = max(0, limit - remaining)
        usage_ratio = used / float(limit)
        if usage_ratio >= threshold:
            hot.append((attr, usage_ratio, remaining, limit))

    if not hot:
        return False

    label, usage_ratio, remaining, limit = max(hot, key=lambda item: item[1])
    agent._emit_status(
        "🪫 Provider quota/rate-limit bucket nearly exhausted: "
        f"{label} at {usage_ratio * 100:.1f}% "
        f"({remaining:,}/{limit:,} remaining). Switching to fallback for the next call."
    )
    logger.info(
        "Quota failover: provider=%s model=%s bucket=%s usage_ratio=%.4f remaining=%s limit=%s",
        getattr(agent, "provider", ""),
        getattr(agent, "model", ""),
        label,
        usage_ratio,
        remaining,
        limit,
    )
    return bool(agent._try_activate_fallback())
