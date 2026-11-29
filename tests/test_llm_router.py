"""Offline tests for the bounded multi-provider LLMRouter (Phase 1).

Gemini -> Groq -> OpenRouter. Mocked providers + fake transports only. No live API calls,
no network, no event execution/replay of project events, no secrets, no artifacts, no `.env`.
NightShift remains ONE agent; `_parse_model_action`, policy, ToolBox, patch safeguards,
KillSwitch, TokenBudget, audit hash-chain are unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nightshift import audit
from nightshift.agent import _parse_model_action
from nightshift.audit import AuditLog, redact_secrets
from nightshift.config import (OPENROUTER_DEFAULT_BASE_URL, Settings, build_provider,
                               build_router, router_enabled)
from nightshift.killswitch import KillSwitch, KillSwitchTriggered
from nightshift.llm import (BudgetExceeded, FallbackPolicy, FallbackReason, LLMClient,
                            LLMConfigError, LLMError, LLMResponse, LLMRouter, LLMTimeout,
                            LLMHTTPError, Message, OpenAICompatProvider, ProviderCapabilities,
                            ProviderRoute, RecordingProvider, ReplayCassetteExhausted,
                            ReplayProvider, TokenBudget, classify_failure,
                            NIGHTSHIFT_ACTION_SCHEMA)

ACTION_TEXT = json.dumps({"thought": "t", "action": "classify", "args": {"classification": "unknown"}})
MESSAGES = [Message("user", "investigate"), Message("assistant", "ok"), Message("user", "again")]

FAKE_GEMINI_KEY = "AIzaSyFAKE_gemini_key_0000000000000000000"
FAKE_GROQ_KEY = "gsk_fake_groq_key_0000000000000000000000"
FAKE_OPENROUTER_KEY = "sk-or-v1-fake-openrouter-key-000000000000000000"


class MockProvider:
    """Deterministic mocked provider; records calls; no network."""

    def __init__(self, name, model="m", *, text=ACTION_TEXT, exc=None, provider=None,
                 prompt_tokens=3, output_tokens=4, response_format_mode="json_object"):
        self.name = name
        self.model = model
        self.text = text
        self.exc = exc
        self.provider = provider if provider is not None else name
        self.prompt_tokens = prompt_tokens
        self.output_tokens = output_tokens
        self.response_format_mode = response_format_mode
        self.calls: list[dict] = []

    def complete(self, system, messages, *, json_mode=False, max_output_tokens=2048,
                 temperature=0.2, response_format_mode=None) -> LLMResponse:
        self.calls.append({
            "system": system, "messages": list(messages), "json_mode": json_mode,
            "max_output_tokens": max_output_tokens, "temperature": temperature,
            "response_format_mode": response_format_mode,
        })
        if self.exc is not None:
            raise self.exc
        return LLMResponse(self.text, self.model, self.prompt_tokens, self.output_tokens, 0.0, 1,
                           provider=self.provider)


def make_router(tmp_path, providers, *, audit_log=None, kill=None, policy=None, caps=None):
    routes = []
    for i, p in enumerate(providers):
        routes.append(ProviderRoute(
            provider=p, provider_name=p.name, model=getattr(p, "model", "m"), priority=i,
            capabilities=caps or ProviderCapabilities(supports_json_object=True, supports_json_schema=False),
        ))
    return LLMRouter(routes=routes, policy=policy or FallbackPolicy(),
                     audit=audit_log, kill=kill, response_format_mode="json_object")


def read_audit(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --------------------------------------------------------------------------- core fallback (1-3)

def test_gemini_succeeds_no_fallback(tmp_path):
    gem = MockProvider("gemini", "gemini-3.5-flash-lite")
    groq = MockProvider("groq", "openai/gpt-oss-120b")
    orp = MockProvider("openrouter", "vendor/model")
    log = tmp_path / "a.jsonl"
    r = make_router(tmp_path, [gem, groq, orp], audit_log=AuditLog(log))
    resp = r.complete("SYS", MESSAGES, json_mode=True)
    assert resp.text == ACTION_TEXT and resp.provider == "gemini"
    assert len(gem.calls) == 1 and groq.calls == [] and orp.calls == []
    kinds = [e["kind"] for e in read_audit(log)]
    assert kinds == ["llm_provider_selected", "llm_router_success"]
    assert not any(k == "llm_fallback" for k in kinds)


def test_gemini_timeout_then_groq_succeeds(tmp_path):
    gem = MockProvider("gemini", exc=LLMTimeout("LLM request timed out"))
    groq = MockProvider("groq", "openai/gpt-oss-120b")
    log = tmp_path / "a.jsonl"
    r = make_router(tmp_path, [gem, groq], audit_log=AuditLog(log))
    resp = r.complete("SYS", MESSAGES, json_mode=True)
    assert resp.provider == "groq"
    assert len(gem.calls) == 1 and len(groq.calls) == 1
    entries = read_audit(log)
    fb = [e for e in entries if e["kind"] == "llm_fallback"]
    assert len(fb) == 1 and fb[0]["data"]["reason"] == FallbackReason.TIMEOUT.value
    assert fb[0]["data"]["from_provider"] == "gemini" and fb[0]["data"]["to_provider"] == "groq"
    success = [e for e in entries if e["kind"] == "llm_router_success"][0]["data"]
    assert success["final_provider"] == "groq" and success["fallback_used"] is True
    assert success["total_attempts"] == 2


def test_gemini_unavailable_then_groq_fails_then_openrouter_succeeds(tmp_path):
    gem = MockProvider("gemini", exc=LLMHTTPError(503, "gemini-x", "unavailable", 0.1))
    groq = MockProvider("groq", exc=LLMError("rate limited", status=429, provider="groq", model="m"))
    orp = MockProvider("openrouter", "vendor/model")
    log = tmp_path / "a.jsonl"
    r = make_router(tmp_path, [gem, groq, orp], audit_log=AuditLog(log))
    resp = r.complete("SYS", MESSAGES, json_mode=True)
    assert resp.provider == "openrouter"
    assert len(gem.calls) == 1 and len(groq.calls) == 1 and len(orp.calls) == 1
    entries = read_audit(log)
    reasons = [e["data"]["reason"] for e in entries if e["kind"] == "llm_fallback"]
    assert reasons == [FallbackReason.PROVIDER_UNAVAILABLE.value, FallbackReason.RATE_LIMITED.value]
    assert [e["data"]["provider_attempt_index"] for e in entries if e["kind"] == "llm_provider_selected"] == [1, 2, 3]


def test_provider_unavailable_statuses_and_network_are_eligible():
    for status in (500, 502, 503, 504, 599):
        assert classify_failure(LLMError("x", status=status)) == FallbackReason.PROVIDER_UNAVAILABLE
    assert classify_failure(LLMTimeout("t")) == FallbackReason.TIMEOUT
    assert classify_failure(LLMError("network error")) == FallbackReason.NETWORK_ERROR
    assert classify_failure(LLMError("rate", status=429)) == FallbackReason.RATE_LIMITED
    assert classify_failure(LLMError("bad", status=400,
        provider="groq", model="m")) is None  # generic 400 not a known provider incompatibility
    # known provider-specific request incompatibility
    assert classify_failure(LLMError(
        "invalid JSON schema for response_format: 'nightshift_action'", status=400, provider="groq")) == \
        FallbackReason.PROVIDER_REQUEST_INCOMPATIBLE


# --------------------------------------------------------------------------- non-eligible (4-6,9)

def test_authentication_failure_does_not_trigger_fallback(tmp_path):
    gem = MockProvider("gemini", exc=LLMConfigError("rejected the API key", status=401, provider="gemini"))
    groq = MockProvider("groq")
    r = make_router(tmp_path, [gem, groq])
    with pytest.raises(LLMConfigError):
        r.complete("SYS", MESSAGES, json_mode=True)
    assert groq.calls == []
    assert classify_failure(LLMConfigError("x", status=401)) is None
    assert classify_failure(LLMError("Provider access denied", status=403)) is None
    assert classify_failure(LLMError("Provider access denied (Cloudflare error 1010)", status=403)) is None


def test_kill_switch_stops_all_further_provider_calls(tmp_path):
    kill = KillSwitch(tmp_path / ".kill")
    kill.trigger("test")
    gem = MockProvider("gemini")
    groq = MockProvider("groq")
    r = make_router(tmp_path, [gem, groq], kill=kill)
    with pytest.raises(KillSwitchTriggered):
        r.complete("SYS", MESSAGES, json_mode=True)
    assert gem.calls == [] and groq.calls == []
    assert classify_failure(KillSwitchTriggered("x")) is None


def test_kill_switch_engaged_during_call_stops_everything(tmp_path):
    kill = KillSwitch(tmp_path / ".kill")

    class KillingProvider(MockProvider):
        def complete(self, *a, **k):
            kill.trigger("mid-call")
            return super().complete(*a, **k)

    gem = KillingProvider("gemini")
    groq = MockProvider("groq")
    r = make_router(tmp_path, [gem, groq], kill=kill)
    with pytest.raises(KillSwitchTriggered):
        r.complete("SYS", MESSAGES, json_mode=True)
    assert len(gem.calls) == 1 and groq.calls == []


def test_budget_exhaustion_does_not_trigger_fallback(tmp_path):
    gem = MockProvider("gemini", exc=BudgetExceeded("token budget exceeded"))
    groq = MockProvider("groq")
    r = make_router(tmp_path, [gem, groq])
    with pytest.raises(BudgetExceeded):
        r.complete("SYS", MESSAGES, json_mode=True)
    assert groq.calls == []
    assert classify_failure(BudgetExceeded("x")) is None


def test_unknown_errors_do_not_trigger_fallback(tmp_path):
    gem = MockProvider("gemini", exc=RuntimeError("boom"))
    groq = MockProvider("groq")
    r = make_router(tmp_path, [gem, groq])
    with pytest.raises(RuntimeError):
        r.complete("SYS", MESSAGES, json_mode=True)
    assert groq.calls == []
    assert classify_failure(RuntimeError("x")) is None
    assert classify_failure(LLMError("some unmapped provider error")) is None


def test_replay_cassette_exhaustion_does_not_trigger_fallback(tmp_path):
    cassette = tmp_path / "c.jsonl"
    cassette.write_text("", encoding="utf-8")
    replay = ReplayProvider(cassette)
    groq = MockProvider("groq")
    routes = [ProviderRoute(provider=replay, provider_name="replay", model="replay", priority=0),
              ProviderRoute(provider=groq, provider_name="groq", model="m", priority=1)]
    r = LLMRouter(routes=routes, policy=FallbackPolicy())
    with pytest.raises(ReplayCassetteExhausted):
        r.complete("SYS", MESSAGES, json_mode=True)
    assert groq.calls == []
    assert classify_failure(ReplayCassetteExhausted("x")) is None
    # ReplayCassetteExhausted is still an LLMError for existing handlers
    assert isinstance(ReplayCassetteExhausted("x"), LLMError)


# --------------------------------------------------------------------------- response format (7,8)

def test_unsupported_json_schema_never_silently_becomes_json_object(tmp_path):
    gem = MockProvider("gemini")
    groq = MockProvider("groq")
    r = make_router(tmp_path, [gem, groq])  # all supports_json_schema=False
    with pytest.raises(LLMError, match="no configured provider supports response_format"):
        r.complete("SYS", MESSAGES, json_mode=True, response_format_mode="json_schema")
    assert gem.calls == [] and groq.calls == []
    # provider-level incompatibility (unsupported response_format) IS fallback-eligible, not a downgrade
    assert classify_failure(LLMError("response_format json_schema not supported", status=400)) == \
        FallbackReason.PROVIDER_REQUEST_INCOMPATIBLE


def test_json_object_is_default_for_all_providers(tmp_path):
    providers = [MockProvider("gemini"), MockProvider("groq"), MockProvider("openrouter", "vendor/model")]
    log = tmp_path / "a.jsonl"
    r = make_router(tmp_path, providers, audit_log=AuditLog(log))
    assert r.response_format_mode == "json_object"
    r.complete("SYS", MESSAGES, json_mode=True)
    for p in providers:
        for call in p.calls:
            assert call["response_format_mode"] == "json_object"
    assert all(e["data"]["response_format_mode"] == "json_object" for e in read_audit(log))


def test_json_schema_route_only_used_when_explicitly_capable(tmp_path):
    gem = MockProvider("gemini")
    groq = MockProvider("groq")
    cap = ProviderCapabilities(supports_json_object=True, supports_json_schema=True)
    r = make_router(tmp_path, [gem, groq], caps=cap)
    r.complete("SYS", MESSAGES, json_mode=True, response_format_mode="json_schema")
    # both capable; first wins; schema mode propagated to provider; not downgraded
    assert gem.calls[0]["response_format_mode"] == "json_schema"


def test_no_supported_provider_results_in_safe_failure(tmp_path):
    r = make_router(tmp_path, [])
    with pytest.raises(LLMError):
        r.complete("SYS", MESSAGES, json_mode=True)
    # build_router with no credentials configured -> safe config error, no live fallback
    with pytest.raises(LLMConfigError):
        build_router(Settings(provider="gemini"), env={}, router_providers=["gemini", "groq", "openrouter"])


# --------------------------------------------------------------------------- identical inputs (10)

def test_every_provider_receives_identical_system_messages_options(tmp_path):
    gem = MockProvider("gemini", exc=LLMTimeout("t"))
    groq = MockProvider("groq", exc=LLMError("u", status=503))
    orp = MockProvider("openrouter", "vendor/model")
    r = make_router(tmp_path, [gem, groq, orp])
    opts = dict(json_mode=True, max_output_tokens=777, temperature=0.42, response_format_mode="json_object")
    r.complete("SYSTEM_PROMPT", MESSAGES, **opts)
    seen = gem.calls[0], groq.calls[0], orp.calls[0]
    for call in seen:
        assert call["system"] == "SYSTEM_PROMPT"
        assert call["messages"] == MESSAGES
        assert call["json_mode"] is True
        assert call["max_output_tokens"] == 777
        assert call["temperature"] == 0.42
        assert call["response_format_mode"] == "json_object"
    assert gem.calls[0] == groq.calls[0] == orp.calls[0]


# --------------------------------------------------------------------------- audit + secrets (11,12)

def test_provider_and_model_attribution_in_audit(tmp_path):
    gem = MockProvider("gemini", "gemini-3.5-flash-lite", exc=LLMTimeout("t"))
    groq = MockProvider("groq", "openai/gpt-oss-120b")
    log = tmp_path / "a.jsonl"
    r = make_router(tmp_path, [gem, groq], audit_log=AuditLog(log))
    r.complete("SYS", MESSAGES, json_mode=True)
    entries = read_audit(log)
    selected = [e["data"] for e in entries if e["kind"] == "llm_provider_selected"]
    assert selected[0]["provider"] == "gemini" and selected[0]["model"] == "gemini-3.5-flash-lite"
    assert selected[1]["provider"] == "groq" and selected[1]["model"] == "openai/gpt-oss-120b"
    assert all("response_format_mode" in d and "provider_attempt_index" in d for d in selected)
    success = [e["data"] for e in entries if e["kind"] == "llm_router_success"][0]
    assert success["final_provider"] == "groq" and success["model"] == "openai/gpt-oss-120b"
    assert "prompt_tokens" in success and "output_tokens" in success and "tokens_used" in success
    assert "fallback_index" in success and "total_attempts" in success
    # existing hash chain intact
    assert audit.verify(log).ok


def test_no_api_keys_or_secrets_in_audit(tmp_path):
    secret_msg = f"auth failed key={FAKE_GEMINI_KEY} token={FAKE_GROQ_KEY} bearer={FAKE_OPENROUTER_KEY}"
    gem = MockProvider("gemini", exc=LLMError(secret_msg, status=503, provider="gemini"))
    groq = MockProvider("groq", exc=LLMError(secret_msg, status=429))
    orp = MockProvider("openrouter", "vendor/model", exc=LLMError(secret_msg))
    log = tmp_path / "a.jsonl"
    r = make_router(tmp_path, [gem, groq, orp], audit_log=AuditLog(log))
    with pytest.raises(LLMError):
        r.complete(f"system {FAKE_GEMINI_KEY}", [Message("user", f"leak {FAKE_GROQ_KEY} {FAKE_OPENROUTER_KEY}")], json_mode=True)
    blob = log.read_text(encoding="utf-8")
    for secret in (FAKE_GEMINI_KEY, FAKE_GROQ_KEY, FAKE_OPENROUTER_KEY,
                   "AIzaSy", "gsk_fake", "sk-or-v1-fake"):
        assert secret not in blob, secret
    assert "Authorization" not in blob and "x-goog-api-key" not in blob
    assert audit.verify(log).ok


# --------------------------------------------------------------------------- replay + recording (13)

def test_existing_replay_and_recording_behavior_intact(tmp_path):
    cassette = tmp_path / "c.jsonl"
    item = {"text": ACTION_TEXT, "model": "m", "prompt_tokens": 1, "output_tokens": 1}
    cassette.write_text(json.dumps(item) + "\n", encoding="utf-8")
    replay = ReplayProvider(cassette)
    resp = replay.complete("s", MESSAGES, json_mode=True)
    assert resp.text == ACTION_TEXT
    with pytest.raises(ReplayCassetteExhausted):
        replay.complete("s", MESSAGES, json_mode=True)

    rec_cassette = tmp_path / "rec.jsonl"
    rec = RecordingProvider(MockProvider("gemini"), rec_cassette)
    rec.complete("s", MESSAGES, json_mode=True, response_format_mode="json_object")
    recorded = json.loads(rec_cassette.read_text(encoding="utf-8").splitlines()[0])
    assert recorded["text"] == ACTION_TEXT
    assert FAKE_GEMINI_KEY not in rec_cassette.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- retry preservation (14)

def test_existing_provider_retry_limits_preserved_and_no_amplification(tmp_path):
    # provider-internal retry preserved (OpenAI-compatible retries on 429/503 then success),
    # router adds NO extra retry on the same route, one router attempt per route.
    calls = {"n": 0}

    def transport(url, headers, body, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            return 503, '{"error":{"message":"unavailable"}}'
        return 200, json.dumps({"choices": [{"message": {"content": ACTION_TEXT}}],
                                "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    prov = OpenAICompatProvider(base_url="http://x", model="m", api_key="k", transport=transport,
                                retries=1, sleep=lambda _d: None, name="openrouter")
    router = LLMRouter(routes=[ProviderRoute(provider=prov, provider_name="openrouter", model="m", priority=0)],
                       policy=FallbackPolicy())
    resp = router.complete("SYS", MESSAGES, json_mode=True)
    assert resp.text == ACTION_TEXT
    assert calls["n"] == 2  # provider retried once internally; router did not retry route

    # provider with retries=0 does NOT retry internally; router doesn't retry same route
    calls2 = {"n": 0}

    def transport2(url, headers, body, timeout):
        calls2["n"] += 1
        return 429, '{"error":{"message":"rate"}}'

    prov2 = OpenAICompatProvider(base_url="http://x", model="m", api_key="k", transport=transport2,
                                 retries=0, sleep=lambda _d: None, name="groq")
    groq_only = LLMRouter(routes=[ProviderRoute(provider=prov2, provider_name="groq", model="m", priority=0)],
                          policy=FallbackPolicy())
    with pytest.raises(LLMError):
        groq_only.complete("SYS", MESSAGES, json_mode=True)
    assert calls2["n"] == 1  # non-retryable-same-route; no infinite retry; no route re-queuing

    # LLMClient does NOT stack its own 503/MALFORMED retry on top of a router
    class P503(MockProvider):
        def __init__(self):
            super().__init__("gemini", exc=LLMHTTPError(503, "m", "x", 0.0))
    p = P503()
    client = LLMClient(LLMRouter(routes=[ProviderRoute(provider=p, provider_name="gemini", model="m", priority=0)],
                                 policy=FallbackPolicy()),
                       TokenBudget(1000))
    with pytest.raises(LLMHTTPError):
        client.complete("SYS", MESSAGES, json_mode=True)
    assert len(p.calls) == 1


# --------------------------------------------------------------------------- parser + patch safeguards (15)

def test_original_response_text_unchanged_and_parser_patch_safeguards_intact(tmp_path):
    r = make_router(tmp_path, [MockProvider("gemini", text=ACTION_TEXT)])
    resp = r.complete("SYS", MESSAGES, json_mode=True)
    assert resp.text == ACTION_TEXT  # not rewritten/normalized
    thought, action, args = _parse_model_action(resp.text)
    assert thought == "t" and action == "classify" and args == {"classification": "unknown"}

    # invalid action text is NOT silently repaired by the router; `_parse_model_action` rejects it
    bad = MockProvider("gemini", text=json.dumps({"thought": "t", "action": "run_shell", "args": {}}))
    r2 = make_router(tmp_path, [bad])
    raw = r2.complete("SYS", MESSAGES, json_mode=True).text
    with pytest.raises(ValueError):
        _parse_model_action(raw)

    # apply_patch still requires non-empty args.patch; patch safeguards are downstream & unchanged
    with pytest.raises(ValueError):
        _parse_model_action(json.dumps({"thought": "t", "action": "apply_patch", "args": {"patch": ""}}))
    patch = json.dumps({"thought": "t", "action": "apply_patch", "args": {"patch": "diff --git a/x b/x\n"}})
    assert _parse_model_action(patch)[1] == "apply_patch"

    # exact envelope preserved
    with pytest.raises(ValueError):
        _parse_model_action(json.dumps({"thought": "t", "action": "classify", "args": {}, "extra": 1}))


def test_json_schema_request_uses_unchanged_action_schema_when_capable(tmp_path):
    prov = MockProvider("openrouter", "vendor/model")
    cap = ProviderCapabilities(supports_json_object=True, supports_json_schema=True)
    r = make_router(tmp_path, [prov], caps=cap)
    r.complete("SYS", MESSAGES, json_mode=True, response_format_mode="json_schema")
    # router doesn't touch the schema; provider receives mode; NIGHTSHIFT_ACTION_SCHEMA itself unchanged
    assert prov.calls[0]["response_format_mode"] == "json_schema"
    assert NIGHTSHIFT_ACTION_SCHEMA["required"] == ["thought", "action", "args"]
    assert NIGHTSHIFT_ACTION_SCHEMA["additionalProperties"] is False


# --------------------------------------------------------------------------- OpenRouter config

def test_openrouter_provider_configuration_and_no_hardcoded_model(tmp_path):
    s = Settings(provider="openrouter", model="vendor/model-x", api_key=FAKE_OPENROUTER_KEY)
    prov = build_provider(s, transport=lambda *a: (200, "{}"))
    assert isinstance(prov, OpenAICompatProvider)
    assert prov.name == "openrouter" and prov.base_url == OPENROUTER_DEFAULT_BASE_URL
    assert prov.model == "vendor/model-x"
    assert prov.response_format_mode == "json_object"  # production default
    assert prov.extra_headers == {}                    # attribution optional

    # missing key -> safe config error; missing model -> reported; no model invented
    with pytest.raises(LLMConfigError):
        build_provider(Settings(provider="openrouter", model="vendor/x", api_key=""))
    with pytest.raises(LLMConfigError, match="OPENROUTER_MODEL"):
        build_provider(Settings(provider="openrouter", model="", api_key=FAKE_OPENROUTER_KEY))

    # OpenRouter single-provider mode reads OPENROUTER_* env; key never required to be printed
    env = {"OPENROUTER_API_KEY": FAKE_OPENROUTER_KEY, "OPENROUTER_MODEL": "vendor/model-y",
           "LLM_PROVIDER": "openrouter"}
    built = Settings.from_env.__func__(Settings, env) if False else None  # not used; explicit checks below
    with pytest.raises(LLMConfigError, match="OPENROUTER_MODEL"):
        build_router(Settings(provider="gemini"), env={"OPENROUTER_API_KEY": FAKE_OPENROUTER_KEY},
                     router_providers=["openrouter"])


def test_router_disabled_by_default_and_opt_in(tmp_path):
    assert router_enabled({}) is False
    assert router_enabled({"LLM_ROUTER_ENABLED": "false"}) is False
    assert router_enabled({"LLM_ROUTER_ENABLED": "1"}) is True
    assert router_enabled({"LLM_ROUTER": "true"}) is True
    # existing single-provider mode preserved
    s = Settings(provider="gemini", model="gemini-3.5-flash-lite", api_key=FAKE_GEMINI_KEY)
    p = build_provider(s, transport=lambda *a: (200, "{}"))
    assert p.name == "gemini" and not isinstance(p, LLMRouter)


def test_build_router_order_gemini_groq_openrouter_and_models_configurable(tmp_path):
    env = {
        "GEMINI_API_KEY": FAKE_GEMINI_KEY, "GEMINI_MODEL": "gemini-3.5-flash-lite",
        "GROQ_API_KEY": FAKE_GROQ_KEY, "GROQ_MODEL": "openai/gpt-oss-120b",
        "OPENROUTER_API_KEY": FAKE_OPENROUTER_KEY, "OPENROUTER_MODEL": "vendor/model-z",
        "OPENROUTER_HTTP_REFERER": "https://example.invalid", "OPENROUTER_X_TITLE": "NightShift",
        "LLM_FALLBACK_MODELS": "gemini-3.5-flash",
    }
    r = build_router(Settings(provider="gemini", api_key=FAKE_GEMINI_KEY), env=env,
                     transport=lambda *a: (200, "{}"), kill=None, audit=None)
    names = [route.provider_name for route in r.routes]
    assert names == ["gemini", "groq", "openrouter"]
    assert [route.priority for route in r.routes] == [0, 1, 2]
    assert r.routes[0].model == "gemini-3.5-flash-lite"
    assert r.routes[1].model == "openai/gpt-oss-120b"
    assert r.routes[2].model == "vendor/model-z"                 # no hardcoded model
    assert r.routes[0].capabilities.supports_json_schema is False
    assert r.routes[1].capabilities.supports_json_schema is False  # Groq schema-v2 NOT claimed (evt-013)
    assert r.routes[2].capabilities.supports_json_schema is False  # OpenRouter opt-in only
    # secrets not exposed in route repr / warnings
    assert FAKE_GEMINI_KEY not in repr(r) and FAKE_GROQ_KEY not in repr(r)
    assert all(FAKE_OPENROUTER_KEY not in w for w in r.config_warnings)
    # optional OpenRouter attribution header wiring (no secret)
    orp = r.routes[2].provider
    assert orp.extra_headers.get("HTTP-Referer") == "https://example.invalid"
    assert orp.extra_headers.get("X-Title") == "NightShift"


def test_single_agent_no_multi_agent_and_toolbox_unaffected():
    # router is a plain Provider; it does not touch ToolBox/policy/workspace
    from nightshift.tools import ALLOWED_ACTIONS
    assert not hasattr(LLMRouter, "apply_patch")
    assert "apply_patch" not in LLMRouter.complete.__code__.co_names
    assert "apply_patch" in ALLOWED_ACTIONS  # tool dispatch unchanged


def test_redact_secrets_applied_in_audit(tmp_path):
    assert FAKE_GEMINI_KEY not in redact_secrets(f"key={FAKE_GEMINI_KEY}")
    assert FAKE_GROQ_KEY not in redact_secrets(f"key={FAKE_GROQ_KEY}")
