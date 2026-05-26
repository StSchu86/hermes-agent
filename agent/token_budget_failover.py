"""Token-budget based model failover for the main agent loop.

This module implements an optional proactive failover that switches to the
next configured fallback provider before making an API request when the
estimated remaining context window for the current model falls below a
configured ratio.

It intentionally uses the existing ``fallback_providers`` chain and
``AIAgent._try_activate_fallback()`` so credentials, provider resolution,
API-mode selection, and context-compressor updates stay centralized.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping

logger = logging.getLogger(__name__)

_DEFAULT_MIN_REMAINING_RATIO = 0.10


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


def _as_ratio(value: Any, default: float = _DEFAULT_MIN_REMAINING_RATIO) -> float:
    try:
        ratio = float(value)
    except (TypeError, ValueError):
        return default
    # Treat values like "10" as percent for convenience, but keep normal
    # fractional config (0.10) as-is.
    if ratio > 1:
        ratio = ratio / 100.0
    if ratio < 0:
        return default
    if ratio >= 1:
        return default
    return ratio


def get_token_budget_failover_config(agent: Any) -> dict[str, Any]:
    """Return normalized token-budget failover config from the agent.

    Supported config shape:

    token_budget_failover:
      enabled: true
      min_remaining_ratio: 0.10
      reason: low_context
    """

    cfg = getattr(agent, "_token_budget_failover_config", None) or {}
    if not isinstance(cfg, Mapping):
        cfg = {}
    enabled = _as_bool(cfg.get("enabled"), False)
    min_remaining_ratio = _as_ratio(
        cfg.get("min_remaining_ratio", cfg.get("threshold", _DEFAULT_MIN_REMAINING_RATIO)),
        _DEFAULT_MIN_REMAINING_RATIO,
    )
    return {
        "enabled": enabled,
        "min_remaining_ratio": min_remaining_ratio,
        "reason": str(cfg.get("reason") or "low_context").strip().lower(),
    }


def maybe_activate_token_budget_failover(
    agent: Any,
    *,
    approx_input_tokens: int,
    api_call_count: int,
) -> bool:
    """Switch to the next fallback when remaining context is under threshold.

    Returns True if a fallback was activated and the caller should rebuild the
    request for the new provider/model before making the API call.
    """

    cfg = get_token_budget_failover_config(agent)
    if not cfg["enabled"]:
        return False
    if cfg["reason"] not in {"low_context", "context", "remaining_context"}:
        return False

    try:
        approx_input_tokens = int(approx_input_tokens or 0)
    except (TypeError, ValueError):
        approx_input_tokens = 0
    if approx_input_tokens <= 0:
        return False

    compressor = getattr(agent, "context_compressor", None)
    context_length = int(getattr(compressor, "context_length", 0) or 0)
    if context_length <= 0:
        return False

    remaining = context_length - approx_input_tokens
    remaining_ratio = remaining / float(context_length)
    threshold = float(cfg["min_remaining_ratio"])
    if remaining_ratio >= threshold:
        return False

    if getattr(agent, "_fallback_index", 0) >= len(getattr(agent, "_fallback_chain", []) or []):
        logger.info(
            "Token-budget failover wanted for %s/%s but fallback chain is exhausted "
            "(~%s/%s tokens remaining, %.1f%% < %.1f%%).",
            getattr(agent, "provider", ""),
            getattr(agent, "model", ""),
            f"{remaining:,}",
            f"{context_length:,}",
            remaining_ratio * 100,
            threshold * 100,
        )
        return False

    agent._emit_status(
        "🪫 Token budget low for "
        f"{getattr(agent, 'model', '')} via {getattr(agent, 'provider', '')}: "
        f"~{max(remaining, 0):,}/{context_length:,} tokens remaining "
        f"({max(remaining_ratio, 0) * 100:.1f}% < {threshold * 100:.1f}%). "
        "Switching model before the API call."
    )
    logger.info(
        "Token-budget failover before API call #%s: provider=%s model=%s "
        "approx_input_tokens=%s context_length=%s remaining_ratio=%.4f threshold=%.4f",
        api_call_count,
        getattr(agent, "provider", ""),
        getattr(agent, "model", ""),
        approx_input_tokens,
        context_length,
        remaining_ratio,
        threshold,
    )
    return bool(agent._try_activate_fallback())
