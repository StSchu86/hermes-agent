"""Lightweight per-turn model routing for gateway requests.

This module intentionally avoids LLM calls.  It classifies the inbound user
message with deterministic, auditable heuristics before the AIAgent instance is
created so the selected model is in place for the *first* real work turn.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping


@dataclass(frozen=True)
class DynamicModelRoute:
    """Resolved model route for one inbound turn."""

    tier: str
    model: str
    provider: str
    reason: str


_DEFAULT_ROUTES: dict[str, dict[str, str]] = {
    # "Really simple" — still use qwen3 rather than gemma3 in gateway turns
    # because gemma3:12b does not support tool calls through the current
    # Ollama/OpenAI-compatible path.
    "trivial": {
        "provider": "custom:OllamaGeneral",
        "model": "qwen3:30b",
        "reason": "kurze, risikoarme Mini-Anfrage; tool-fähiger Gateway-Fallback",
    },
    # Simple but not tiny.  Roli/code profiles may override this to coder.
    "simple": {
        "provider": "custom:OllamaGeneral",
        "model": "qwen3:30b",
        "reason": "einfache, risikoarme Anfrage",
    },
    # Normal/default workhorse.
    "standard": {
        "provider": "openai-codex",
        "model": "gpt-5.4",
        "reason": "Standardanfrage mit normalem Qualitätsbedarf",
    },
    # Reserve for genuinely complex/high-risk work.
    "complex": {
        "provider": "openai-codex",
        "model": "gpt-5.5",
        "reason": "komplexe oder riskante Anfrage",
    },
}

_CODE_PROFILES = {"roli", "rolidev", "rolitechops"}
_BUSINESS_PROFILES = {"graniteboss", "graniteproduct", "granitemarketing", "granitefinance"}
_PERSONAL_PROFILES = {"msdoufire"}

_TRIVIAL_RE = re.compile(
    r"^\s*(?:"
    r"(?:hi|hallo|hello|hey|servus|danke|ok|okay|test)\W*"
    r"|(?:was\s+ist\s+)?\d+\s*[-+*/x×÷]\s*\d+\??"
    r"|(?:wie spät ist es|welche uhrzeit|datum|heute)\??"
    r")\s*$",
    re.IGNORECASE,
)

_SIMPLE_PATTERNS = [
    r"\b(kurz|schnell|simple|einfach|knapp|mini|klein)\b",
    r"\b(formulier|übersetz|rewrite|umformulieren|korrigiere|polier)\b",
    r"\b(was ist|erklär mir kurz|definition|bedeutet)\b",
]

_STANDARD_PATTERNS = [
    r"\b(analysier|analysiere|vergleiche|recherchier|recherchiere|zusammenfass|briefing)\b",
    r"\b(entwurf|draft|plan|konzept|vorschlag|struktur|checkliste)\b",
    r"\b(länger|ausführlicher|mehrere\s+schritte|quellen|web)\b",
]

_COMPLEX_PATTERNS = [
    # Explicit quality / depth requests from Stefan should prefer quality over savings.
    r"\b(komplex|gründlich|umfassend|kritisch|evaluiere|bewerte|strategie|strategisch)\b",
    r"\b(perfekt|bestmöglich|beste\s+ergebnisse|nimm\s+dir\s+(wirklich\s+)?zeit|edge\s+cases?)\b",
    r"\b(architektur|migration|refactor|troubleshoot|root\s+cause|quality\s+gate|security)\b",
    r"\b(implementier|implementiere|setup|konfigurier|konfiguriere|dispatcher|gateway|plugin)\b",
    r"\b(produktiv|deployment|restart|release|ci/cd|docker|oauth|credentials?|api[-_ ]?keys?)\b",
    r"\b(finanz|marge|cashflow|forecast|vat|oss|steuer|legal|risiko|haftung)\b",
    r"\b(kanban|delegier|delegiere|mehrere\s+agenten|multi[- ]agent|review|freigabe)\b",
]

_CODE_HINT_RE = re.compile(
    r"\b(code|python|javascript|typescript|api|bug|test|repo|script|fehler|exception|traceback)\b",
    re.IGNORECASE,
)


def _hits(patterns: list[str], text: str) -> int:
    return sum(1 for pat in patterns if re.search(pat, text, re.IGNORECASE))


def _cfg_get(mapping: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = mapping
    for key in keys:
        if not isinstance(cur, Mapping):
            return default
        cur = cur.get(key)
    return default if cur is None else cur


def _bool(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on", "ja"}


def classify_message_tier(message: str, *, profile: str = "") -> str:
    """Classify a message into trivial/simple/standard/complex.

    The thresholds intentionally bias toward ``standard``.  Ollama is used only
    for clearly cheap requests; gpt-5.5 is used only when complexity/risk is
    explicit or strongly implied.
    """

    text = (message or "").strip()
    lower = text.lower()
    profile_norm = (profile or "").strip().lower()
    words = re.findall(r"[\wäöüÄÖÜß]+", lower)
    word_count = len(words)

    if not text:
        return "trivial"

    if _TRIVIAL_RE.match(text) or (
        len(text) <= 30
        and word_count <= 5
        and "?" not in text
        and not any(re.search(p, lower, re.IGNORECASE) for p in _SIMPLE_PATTERNS)
    ):
        return "trivial"

    simple_hits = _hits(_SIMPLE_PATTERNS, lower)
    standard_hits = _hits(_STANDARD_PATTERNS, lower)
    complex_hits = _hits(_COMPLEX_PATTERNS, lower)

    # Explicit depth/risk/implementation signals should go straight to gpt-5.5.
    if complex_hits >= 1:
        return "complex"

    # Long inputs are expensive already; do not escalate by length alone unless
    # the user asks for judgement, decisions, implementation, or risk handling.
    decision_intent = re.search(
        r"\b(soll|entscheide|entscheidung|empfehlung|priorisier|bewerte|strategie|risiko|lohnt|mehrpreis|preis[- ]?leistung|upgrade)\b",
        lower,
        re.IGNORECASE,
    )
    cost_tradeoff_intent = re.search(
        r"\b(lohnt|mehrpreis|preis[- ]?leistung|upgrade|abo|subscription|tarif)\b",
        lower,
        re.IGNORECASE,
    ) and re.search(
        r"\b(gpt|chatgpt|modell|model|pro|plus|hermes|codex|openai)\b",
        lower,
        re.IGNORECASE,
    )
    if cost_tradeoff_intent:
        return "complex"
    if (word_count >= 160 or len(text) >= 1200) and decision_intent:
        return "complex"
    if word_count >= 90 or len(text) >= 650:
        return "standard"

    # Profile-specific escalation.  Domain mentions alone should not burn 5.5;
    # decisions, money, legal/tax, production ops, and high-stakes family topics do.
    if profile_norm in _BUSINESS_PROFILES:
        if re.search(
            r"\b(preis|profit|profitabilität|lieferant|sortiment|ppc|launch|reorder|bestand|entscheidung|planung)\b",
            lower,
            re.IGNORECASE,
        ):
            return "complex"
        if re.search(r"\b(listing|amazon|fba|keyword|conversion|bewerbung|produkt)\b", lower, re.IGNORECASE):
            return "standard"

    if profile_norm in _PERSONAL_PROFILES:
        if re.search(
            r"\b(krypto|crypto|bitcoin|btc|ethereum|eth|portfolio|invest|finanzentscheidung|schule|lernplan|medizin|gesundheit)\b",
            lower,
            re.IGNORECASE,
        ) and decision_intent:
            return "complex"
        if re.search(r"\b(news|nachrichten|briefing|kalender|familie|kinder|schule)\b", lower, re.IGNORECASE):
            return "standard"

    if word_count <= 18 and simple_hits:
        return "simple"

    if profile_norm in _CODE_PROFILES:
        if re.search(r"\b(architektur|migration|prod|produktiv|deploy|release|security|oauth|datenbank|db)\b", lower, re.IGNORECASE):
            return "complex"
        if _CODE_HINT_RE.search(lower) or standard_hits:
            return "standard"

    if word_count <= 10 and not re.search(r"\b(soll|plane|analys|vergleiche|entscheide|implementier)\b", lower):
        return "simple"

    return "standard"


def select_dynamic_model_route(
    message: str,
    config: Mapping[str, Any] | None,
    *,
    profile: str = "",
) -> DynamicModelRoute | None:
    """Return the configured route for ``message`` or ``None`` when disabled."""

    cfg = config or {}
    routing_cfg = _cfg_get(cfg, "dynamic_model_routing", default={})
    if not isinstance(routing_cfg, Mapping) or not _bool(routing_cfg.get("enabled"), default=False):
        return None

    tier = classify_message_tier(message, profile=profile)
    routes = routing_cfg.get("routes") if isinstance(routing_cfg.get("routes"), Mapping) else {}
    route_cfg = dict(_DEFAULT_ROUTES[tier])
    custom_route = routes.get(tier) if isinstance(routes, Mapping) else None
    if isinstance(custom_route, Mapping):
        route_cfg.update({k: str(v) for k, v in custom_route.items() if v is not None})

    profile_norm = (profile or "").strip().lower()
    if tier == "simple" and profile_norm in _CODE_PROFILES:
        route_cfg.update(
            {
                "provider": "custom:OllamaCoder",
                "model": "qwen3-coder:30b",
                "reason": "einfache technische Anfrage im Roli-Profil",
            }
        )
    elif tier == "simple" and _CODE_HINT_RE.search(message or ""):
        route_cfg.update(
            {
                "provider": "custom:OllamaCoder",
                "model": "qwen3-coder:30b",
                "reason": "einfache Code-/Technik-Anfrage",
            }
        )

    return DynamicModelRoute(
        tier=tier,
        provider=str(route_cfg.get("provider") or "").strip(),
        model=str(route_cfg.get("model") or "").strip(),
        reason=str(route_cfg.get("reason") or _DEFAULT_ROUTES[tier]["reason"]),
    )
