from types import SimpleNamespace

from agent.quota_failover import get_quota_failover_config, maybe_activate_quota_failover
from agent.rate_limit_tracker import RateLimitBucket, RateLimitState


class DummyAgent(SimpleNamespace):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.statuses = []
        self.activated = 0

    def _emit_status(self, message):
        self.statuses.append(message)

    def _try_activate_fallback(self):
        self.activated += 1
        self._fallback_index += 1
        return True


def _state(**buckets):
    defaults = {
        "requests_min": RateLimitBucket(limit=0, remaining=0),
        "requests_hour": RateLimitBucket(limit=0, remaining=0),
        "tokens_min": RateLimitBucket(limit=0, remaining=0),
        "tokens_hour": RateLimitBucket(limit=0, remaining=0),
    }
    defaults.update(buckets)
    return RateLimitState(**defaults, provider="openai-codex", captured_at=1)


def test_config_defaults_disabled():
    agent = DummyAgent(_quota_failover_config={})
    cfg = get_quota_failover_config(agent)
    assert cfg["enabled"] is False
    assert cfg["min_usage_ratio"] == 0.90


def test_percent_threshold_is_normalized():
    agent = DummyAgent(_quota_failover_config={"enabled": "yes", "min_usage_ratio": 90})
    cfg = get_quota_failover_config(agent)
    assert cfg["enabled"] is True
    assert cfg["min_usage_ratio"] == 0.90


def test_no_failover_below_threshold():
    agent = DummyAgent(
        _quota_failover_config={"enabled": True, "min_usage_ratio": 0.90},
        _fallback_index=0,
        _fallback_chain=[{"provider": "openrouter", "model": "x"}],
        provider="openai-codex",
        model="gpt-5.5",
    )
    state = _state(tokens_hour=RateLimitBucket(limit=1000, remaining=150))  # 85% used
    assert maybe_activate_quota_failover(agent, state) is False
    assert agent.activated == 0


def test_failover_when_provider_headers_show_bucket_at_threshold():
    agent = DummyAgent(
        _quota_failover_config={"enabled": True, "min_usage_ratio": 0.90},
        _fallback_index=0,
        _fallback_chain=[{"provider": "openrouter", "model": "x"}],
        provider="openai-codex",
        model="gpt-5.5",
    )
    state = _state(tokens_hour=RateLimitBucket(limit=1000, remaining=100))  # 90% used
    assert maybe_activate_quota_failover(agent, state) is True
    assert agent.activated == 1
    assert "tokens_hour" in agent.statuses[-1]


def test_no_failover_when_chain_exhausted():
    agent = DummyAgent(
        _quota_failover_config={"enabled": True, "min_usage_ratio": 0.90},
        _fallback_index=1,
        _fallback_chain=[{"provider": "openrouter", "model": "x"}],
        provider="openai-codex",
        model="gpt-5.5",
    )
    state = _state(tokens_hour=RateLimitBucket(limit=1000, remaining=10))
    assert maybe_activate_quota_failover(agent, state) is False
    assert agent.activated == 0
