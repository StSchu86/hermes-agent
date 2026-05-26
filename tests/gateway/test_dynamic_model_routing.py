from agent.dynamic_model_routing import classify_message_tier, select_dynamic_model_route
from gateway.run import GatewayRunner


def _enabled_config():
    return {
        "dynamic_model_routing": {
            "enabled": True,
            "routes": {
                "trivial": {"provider": "custom:OllamaGeneral", "model": "qwen3:30b"},
                "simple": {"provider": "custom:OllamaGeneral", "model": "qwen3:30b"},
                "standard": {"provider": "openai-codex", "model": "gpt-5.4"},
                "complex": {"provider": "openai-codex", "model": "gpt-5.5"},
            },
        }
    }


def test_classifier_trivial_math_uses_trivial_tier():
    assert classify_message_tier("Was ist 1+1?") == "trivial"


def test_classifier_short_simple_request_uses_simple_tier():
    assert classify_message_tier("Erklär mir kurz DNS") == "simple"


def test_classifier_standard_is_default_middle_tier():
    assert classify_message_tier("Bitte schreibe mir eine nette Antwort auf diese Einladung morgen Abend") == "standard"


def test_classifier_complex_gateway_setup_uses_complex_tier():
    assert classify_message_tier("Schreibe einen Gateway Dispatcher mit Tests und Kanban-Logik") == "complex"


def test_classifier_quality_edge_cases_request_uses_complex_tier():
    assert (
        classify_message_tier(
            "Nimm dir wirklich Zeit und entwirf die perfekte Dispatcher Logik mit Edge Cases",
            profile="default",
        )
        == "complex"
    )


def test_classifier_model_upgrade_value_question_uses_complex_tier():
    assert (
        classify_message_tier(
            "Ist der Mehrpreis von GPT Pro für meine Hermes Usecases sinnvoll oder lohnt sich Plus mehr?",
            profile="default",
        )
        == "complex"
    )


def test_classifier_long_paste_without_decision_stays_standard():
    long_text = "Bitte fasse diesen Text zusammen: " + ("Absatz mit Kontext. " * 80)

    assert classify_message_tier(long_text, profile="default") == "standard"


def test_classifier_granite_listing_is_standard_but_pricing_decision_is_complex():
    assert classify_message_tier("Verbessere unser Amazon Listing für penny sleeves", profile="graniteboss") == "standard"
    assert classify_message_tier("Welche Preisstrategie soll Granite für den Launch nehmen?", profile="graniteboss") == "complex"


def test_classifier_ms_family_calendar_is_standard_but_investment_decision_is_complex():
    assert classify_message_tier("Mach mir ein Familien-Briefing für morgen", profile="msdoufire") == "standard"
    assert classify_message_tier("Soll ich mehr BTC kaufen oder verkaufen?", profile="msdoufire") == "complex"


def test_select_route_maps_tiers_to_models():
    trivial = select_dynamic_model_route("Was ist 1+1?", _enabled_config(), profile="default")
    standard = select_dynamic_model_route(
        "Bitte schreibe mir eine nette Antwort auf diese Einladung morgen Abend",
        _enabled_config(),
        profile="default",
    )
    complex_route = select_dynamic_model_route(
        "Konfiguriere den Hermes Gateway Dispatcher kritisch und gründlich",
        _enabled_config(),
        profile="default",
    )

    assert trivial is not None
    assert trivial.model == "qwen3:30b"
    assert trivial.provider == "custom:OllamaGeneral"
    assert standard is not None
    assert standard.model == "gpt-5.4"
    assert standard.provider == "openai-codex"
    assert complex_route is not None
    assert complex_route.model == "gpt-5.5"
    assert complex_route.provider == "openai-codex"


def test_roli_simple_technical_request_uses_coder_ollama_default():
    route = select_dynamic_model_route("Erklär kurz diesen Python Fehler", _enabled_config(), profile="roli")

    assert route is not None
    assert route.tier == "simple"
    assert route.provider == "custom:OllamaCoder"
    assert route.model == "qwen3-coder:30b"


def test_gateway_dynamic_routing_respects_manual_model_override():
    runner = object.__new__(GatewayRunner)

    model, runtime, meta = runner._resolve_dynamic_model_route_runtime(
        user_message="Was ist 1+1?",
        model="manual-model",
        runtime_kwargs={
            "provider": "manual-provider",
            "api_key": "k",
            "base_url": "u",
            "api_mode": "chat_completions",
            "_session_model_override": "1",
        },
    )

    assert model == "manual-model"
    assert runtime["provider"] == "manual-provider"
    assert meta is None
