from types import SimpleNamespace

from agent.token_budget_failover import (
    get_token_budget_failover_config,
    maybe_activate_token_budget_failover,
)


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


def test_config_defaults_disabled():
    agent = DummyAgent(_token_budget_failover_config={})
    cfg = get_token_budget_failover_config(agent)
    assert cfg["enabled"] is False
    assert cfg["min_remaining_ratio"] == 0.10


def test_percent_threshold_is_normalized():
    agent = DummyAgent(_token_budget_failover_config={"enabled": "yes", "min_remaining_ratio": 10})
    cfg = get_token_budget_failover_config(agent)
    assert cfg["enabled"] is True
    assert cfg["min_remaining_ratio"] == 0.10


def test_no_failover_when_remaining_context_above_threshold():
    agent = DummyAgent(
        _token_budget_failover_config={"enabled": True, "min_remaining_ratio": 0.10},
        context_compressor=SimpleNamespace(context_length=1000),
        _fallback_index=0,
        _fallback_chain=[{"provider": "openrouter", "model": "openai/gpt-oss-120b:free"}],
        provider="openai-codex",
        model="gpt-5.5",
    )
    assert maybe_activate_token_budget_failover(agent, approx_input_tokens=850, api_call_count=1) is False
    assert agent.activated == 0


def test_failover_when_remaining_context_below_threshold():
    agent = DummyAgent(
        _token_budget_failover_config={"enabled": True, "min_remaining_ratio": 0.10},
        context_compressor=SimpleNamespace(context_length=1000),
        _fallback_index=0,
        _fallback_chain=[{"provider": "openrouter", "model": "openai/gpt-oss-120b:free"}],
        provider="openai-codex",
        model="gpt-5.5",
    )
    assert maybe_activate_token_budget_failover(agent, approx_input_tokens=925, api_call_count=1) is True
    assert agent.activated == 1
    assert "Token budget low" in agent.statuses[0]


def test_no_failover_when_chain_exhausted():
    agent = DummyAgent(
        _token_budget_failover_config={"enabled": True, "min_remaining_ratio": 0.10},
        context_compressor=SimpleNamespace(context_length=1000),
        _fallback_index=1,
        _fallback_chain=[{"provider": "openrouter", "model": "openai/gpt-oss-120b:free"}],
        provider="custom:OllamaGeneral",
        model="qwen3:30b",
    )
    assert maybe_activate_token_budget_failover(agent, approx_input_tokens=950, api_call_count=1) is False
    assert agent.activated == 0
