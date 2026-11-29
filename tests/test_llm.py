import json

import pytest

from nightshift import audit
from nightshift.audit import AuditLog
from nightshift.config import Settings, build_provider, load_dotenv
from nightshift.killswitch import KillSwitch, KillSwitchTriggered
from nightshift.llm import (BudgetExceeded, GeminiProvider, LLMClient, LLMConfigError, LLMError, LLMTimeout,
                            LLMResponse, LLMResponseError, Message, OpenAICompatProvider, RecordingProvider,
                            ReplayProvider, TokenBudget, LLMHTTPError)

KEY = "AIzaSy-SECRET-KEY-123"


def ok_body(text="hello", p=5, o=3, parts=None):
    return json.dumps({"candidates": [{"content": {"parts": parts or [{"text": text}]},
                                       "finishReason": "STOP"}],
                       "usageMetadata": {"promptTokenCount": p, "candidatesTokenCount": o}})


def malformed_body(finish_reason="MALFORMED_RESPONSE", finish_message=None, content=None):
    candidate = {"finishReason": finish_reason}
    if finish_message is not None:
        candidate["finishMessage"] = finish_message
    if content is not ...:
        candidate["content"] = content if content is not None else {"parts": []}
    return json.dumps({"candidates": [candidate]})


class FakeTransport:
    def __init__(self, script):
        self.script = list(script)  # list of (status, body) or callables
        self.calls = []

    def __call__(self, url, headers, body, timeout):
        self.calls.append((url, headers, json.loads(body)))
        item = self.script.pop(0)
        return item(url) if callable(item) else item


def provider(script, models=("m1", "m2"), **kw):
    sleeps = []
    t = FakeTransport(script)
    p = GeminiProvider(api_key=KEY, models=list(models), transport=t, sleep=sleeps.append, **kw)
    return p, t, sleeps


def test_success_and_request_shape():
    p, t, _ = provider([(200, ok_body("hi", 11, 4))])
    r = p.complete("sys", [Message("user", "q"), Message("assistant", "a"), Message("user", "q2")],
                   json_mode=True)
    assert r.text == "hi" and r.model == "m1" and r.prompt_tokens == 11 and r.output_tokens == 4
    url, headers, body = t.calls[0]
    assert url.endswith("/models/m1:generateContent")
    assert set(headers) == {"Content-Type", "x-goog-api-key"}  # Gemini headers remain unchanged.
    assert headers["x-goog-api-key"] == KEY and KEY not in url  # key only in header
    assert body["systemInstruction"]["parts"][0]["text"] == "sys"
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["generationConfig"]["responseMimeType"] == "application/json"


def test_rate_limit_is_not_retried_or_sent_to_fallback():
    p, t, sleeps = provider([(429, "{}"), (200, ok_body())])
    with pytest.raises(LLMError, match="quota/rate limit"):
        p.complete("", [Message("user", "q")])
    assert len(sleeps) == 0 and len(t.calls) == 1


def test_quota_error_does_not_fall_back_to_another_model():
    p, t, _ = provider([(429, "{}")] * 3 + [(200, ok_body("from m2"))])
    with pytest.raises(LLMError, match="quota/rate limit"):
        p.complete("", [Message("user", "q")])
    assert len(t.calls) == 1


def test_404_model_is_skipped_without_retry():
    p, t, _ = provider([(404, json.dumps({"error": {"message": "models/m1 not found"}})),
                        (200, ok_body("ok"))])
    r = p.complete("", [Message("user", "q")])
    assert r.model == "m2" and len(t.calls) == 2 and p.skipped["m1"] == "model not found"


def test_bad_key_gives_clear_error_and_never_leaks_key():
    body = json.dumps({"error": {"code": 400, "message": "API key not valid. Please pass a valid API key."}})
    p, t, _ = provider([(400, body)])
    with pytest.raises(LLMConfigError) as ei:
        p.complete("", [Message("user", "q")])
    assert "AI Studio" in str(ei.value) and KEY not in str(ei.value)
    assert len(t.calls) == 1  # no pointless retries


def test_missing_key():
    p = GeminiProvider(api_key="", models=["m1"])
    with pytest.raises(LLMConfigError, match="GEMINI_API_KEY"):
        p.complete("", [Message("user", "q")])


def test_all_unavailable_models_fail_summarised():
    p, t, _ = provider([(404, "{}"), (404, "{}")])
    with pytest.raises(LLMError, match="All Gemini models failed"):
        p.complete("", [Message("user", "q")])
    assert len(t.calls) == 2


def test_blocked_or_empty_response_raises():
    body = json.dumps({"candidates": [], "promptFeedback": {"blockReason": "SAFETY"}})
    p, _, _ = provider([(200, body)])
    with pytest.raises(LLMError, match="SAFETY"):
        p.complete("", [Message("user", "q")])


def test_thought_parts_are_ignored():
    body = ok_body(parts=[{"text": "secret reasoning", "thought": True}, {"text": "answer"}])
    p, _, _ = provider([(200, body)])
    assert p.complete("", [Message("user", "q")]).text == "answer"


def test_kill_switch_stops_retry_loop(tmp_path):
    ks = KillSwitch(tmp_path / ".kill")
    t = FakeTransport([(429, "{}")] * 5)

    def sleeper(_):
        ks.trigger("stop during backoff")

    p = OpenAICompatProvider(base_url="http://localhost/v1", model="m1", transport=t,
                             sleep=sleeper, retries=3, kill=ks)
    with pytest.raises(KillSwitchTriggered):
        p.complete("", [Message("user", "q")])
    assert len(t.calls) == 1


def test_openai_compatible_provider():
    body = json.dumps({"choices": [{"message": {"content": "pong"}}],
                       "usage": {"prompt_tokens": 7, "completion_tokens": 2}})
    t = FakeTransport([(200, body)])
    p = OpenAICompatProvider(base_url="http://localhost:11434/v1/", model="x", transport=t)
    r = p.complete("sys", [Message("user", "ping")], json_mode=True)
    assert r.text == "pong" and r.prompt_tokens == 7
    url, headers, payload = t.calls[0]
    assert url == "http://localhost:11434/v1/chat/completions"
    assert payload["messages"][0] == {"role": "system", "content": "sys"}
    assert headers["User-Agent"] == "NightShift/1.0 (Python; OpenAI-compatible API client)"
    assert "Mozilla" not in headers["User-Agent"] and "Chrome" not in headers["User-Agent"]


GROQ_FAKE_KEY = "gsk_test_fake_credential_123456789012"


def test_groq_configuration_selects_key_model_endpoint_and_timeout(monkeypatch):
    for name in ("GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "LLM_API_KEY",
                 "LLM_PROVIDER", "LLM_MODEL", "LLM_BASE_URL", "LLM_REQUEST_TIMEOUT_S"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", GROQ_FAKE_KEY)
    settings = Settings.from_env()
    fake_transport = FakeTransport([(200, json.dumps({
        "choices": [{"message": {"content": '{"thought":"ok","action":"finish","args":{}}'}}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 3},
    }))])
    provider = build_provider(settings, transport=fake_transport)
    response = provider.complete("system", [Message("user", "question")], json_mode=True)
    assert isinstance(provider, OpenAICompatProvider) and provider.name == "groq"
    assert provider.base_url == "https://api.groq.com/openai/v1"
    assert provider.model == "openai/gpt-oss-120b" and provider.timeout_s == 30.0
    assert response.text == '{"thought":"ok","action":"finish","args":{}}'
    url, headers, payload = fake_transport.calls[0]
    assert url == "https://api.groq.com/openai/v1/chat/completions"
    assert headers["Authorization"] == f"Bearer {GROQ_FAKE_KEY}"
    assert GROQ_FAKE_KEY not in url
    assert payload["model"] == "openai/gpt-oss-120b"
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["messages"][0] == {"role": "system", "content": "system"}
    assert "tools" not in payload


def test_groq_requires_its_own_key_without_falling_back(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key-not-for-groq")
    monkeypatch.setenv("LLM_API_KEY", "fake-generic-key-not-for-groq")
    settings = Settings.from_env()
    assert settings.api_key == ""
    with pytest.raises(LLMConfigError, match="GROQ_API_KEY is required"):
        build_provider(settings)


def test_groq_explicit_model_base_url_and_timeout_override(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", GROQ_FAKE_KEY)
    monkeypatch.setenv("LLM_MODEL", "groq-test-model")
    monkeypatch.setenv("LLM_BASE_URL", "https://groq.example/v1")
    monkeypatch.setenv("LLM_REQUEST_TIMEOUT_S", "12.5")
    settings = Settings.from_env()
    provider = build_provider(settings, transport=FakeTransport([]))
    assert provider.model == "groq-test-model"
    assert provider.base_url == "https://groq.example/v1"
    assert provider.timeout_s == 12.5


def test_groq_http_503_is_bounded_and_retried_with_fake_transport(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", GROQ_FAKE_KEY)
    transport = FakeTransport([(503, '{"error":{"message":"busy"}}'),
                               (200, json.dumps({"choices": [{"message": {"content": "OK"}}]}))])
    provider = build_provider(Settings.from_env(), transport=transport)
    delays = []
    provider.sleep = delays.append
    result = provider.complete("", [Message("user", "q")])
    assert result.text == "OK" and result.attempts == 2
    assert len(transport.calls) == 2 and len(delays) == 1
    assert transport.calls[0][0] == transport.calls[1][0]


def test_groq_timeout_and_malformed_content_fail_safely(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", GROQ_FAKE_KEY)
    timeout_transport = FakeTransport([lambda _url: (_ for _ in ()).throw(TimeoutError())])
    timeout_provider = build_provider(Settings.from_env(), transport=timeout_transport)
    with pytest.raises(LLMTimeout):
        timeout_provider.complete("", [Message("user", "q")])
    assert len(timeout_transport.calls) == 1

    malformed = FakeTransport([(200, json.dumps({"choices": [{"message": {"content": ""}}]}))])
    malformed_provider = build_provider(Settings.from_env(), transport=malformed)
    with pytest.raises(LLMError, match="empty text"):
        malformed_provider.complete("", [Message("user", "q")], json_mode=True)
    assert len(malformed.calls) == 1


def test_groq_error_messages_redact_fake_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", GROQ_FAKE_KEY)
    body = json.dumps({"error": {"message": f"invalid bearer {GROQ_FAKE_KEY}"}})
    provider = build_provider(Settings.from_env(), transport=FakeTransport([(401, body)]))
    with pytest.raises(LLMConfigError) as error:
        provider.complete("", [Message("user", "q")])
    assert GROQ_FAKE_KEY not in str(error.value)
    assert "authentication rejected" in str(error.value)
    assert "[REDACTED]" in str(error.value)


def _groq_http_error_provider(body, *, retries=2):
    transport = FakeTransport([(400, body), (200, json.dumps({
        "choices": [{"message": {"content": "unexpected retry"}}],
    }))])
    p = OpenAICompatProvider(
        base_url="https://api.groq.com/openai/v1", model="openai/gpt-oss-120b",
        api_key=GROQ_FAKE_KEY, transport=transport, retries=retries, sleep=lambda _delay: None,
        name="groq",
    )
    return p, transport


def test_groq_http_400_captures_bounded_failed_generation_and_audits_metadata(tmp_path):
    body = json.dumps({"error": {
        "message": "Failed to generate JSON. Please adjust your prompt.",
        "failed_generation": '{"thought":"diagnostic sample","action":"classify","args":{}}',
    }})
    p, transport = _groq_http_error_provider(body)
    log = AuditLog(tmp_path / "groq-400.jsonl")
    client = LLMClient(p, TokenBudget(10_000), audit=log)

    with pytest.raises(LLMError, match="HTTP 400") as error:
        client.complete("private prompt", [Message("user", "private request")], json_mode=True)

    assert len(transport.calls) == 1 and client.calls == 1
    diagnostics = error.value.openai_http_diagnostics
    assert diagnostics["status"] == 400 and diagnostics["attempt_count"] == 1
    assert diagnostics["failed_generation_present"] is True
    assert diagnostics["failed_generation_excerpt"] == (
        '{"thought":"diagnostic sample","action":"classify","args":{}}'
    )
    assert diagnostics["body_status"] == "parsed"
    entry = next(e["data"] for e in audit.read(log.path) if e["kind"] == "llm_http_error")
    assert entry["status"] == 400 and entry["attempt_count"] == 1
    assert entry["failed_generation_present"] is True
    assert "private prompt" not in log.path.read_text(encoding="utf-8")
    assert "private request" not in log.path.read_text(encoding="utf-8")
    assert audit.verify(log.path).ok


def test_groq_http_400_without_failed_generation_is_safe_and_generic():
    p, transport = _groq_http_error_provider(json.dumps({"error": {"message": "invalid JSON mode"}}))
    with pytest.raises(LLMError, match="HTTP 400") as error:
        p.complete("private prompt", [Message("user", "private request")], json_mode=True)
    details = error.value.openai_http_diagnostics
    assert details["status"] == 400 and details["attempt_count"] == 1
    assert details["failed_generation_present"] is False
    assert details["failed_generation_excerpt"] is None
    assert len(transport.calls) == 1


def test_groq_malformed_and_oversized_error_diagnostics_are_bounded():
    malformed, malformed_transport = _groq_http_error_provider('{not-json, API_KEY=must-not-leak')
    with pytest.raises(LLMError) as malformed_error:
        malformed.complete("private", [Message("user", "private")])
    malformed_details = malformed_error.value.openai_http_diagnostics
    assert malformed_details["body_status"] == "malformed"
    assert malformed_details["error_message"] == "provider returned an HTTP error"
    assert malformed_details["failed_generation_present"] is None
    assert "must-not-leak" not in str(malformed_error.value)
    assert len(malformed_transport.calls) == 1

    too_large, too_large_transport = _groq_http_error_provider(
        json.dumps({"error": {"failed_generation": "oversized-body-marker" + "x" * 70_000}})
    )
    with pytest.raises(LLMError) as too_large_error:
        too_large.complete("private", [Message("user", "private")])
    too_large_details = too_large_error.value.openai_http_diagnostics
    assert too_large_details["body_status"] == "oversized"
    assert too_large_details["failed_generation_present"] is None
    assert "oversized-body-marker" not in str(too_large_error.value)
    assert len(too_large_transport.calls) == 1

    huge_generation = "x" * 12_000
    oversized, oversized_transport = _groq_http_error_provider(json.dumps({
        "error": {"message": "Failed to generate JSON", "failed_generation": huge_generation}
    }))
    with pytest.raises(LLMError) as oversized_error:
        oversized.complete("private", [Message("user", "private")])
    oversized_details = oversized_error.value.openai_http_diagnostics
    assert oversized_details["body_status"] == "parsed"
    assert oversized_details["failed_generation_present"] is True
    assert len(oversized_details["failed_generation_excerpt"]) == 240
    assert huge_generation not in str(oversized_error.value)
    assert len(oversized_transport.calls) == 1


def test_groq_http_error_redacts_gsk_bearer_and_other_known_secrets(tmp_path):
    bearer = "eyJhbGciOiJIUzI1NiJ9.payload.signature"
    extra_groq_key = "gsk_sensitive_diagnostic_123456789"
    api_key_value = "sk_sensitive_diagnostic_123456789"
    authorization_value = "c2VjcmV0LWJhc2ljLWF1dGgtdmFsdWU="
    body = json.dumps({"error": {
        "message": f"Failed; Bearer {bearer}; api_key={api_key_value}",
        "failed_generation": (
            f"echo {extra_groq_key} Bearer {bearer}; "
            f"Authorization: Basic {authorization_value}"
        ),
    }})
    p, transport = _groq_http_error_provider(body)
    log = AuditLog(tmp_path / "groq-redaction.jsonl")
    client = LLMClient(p, TokenBudget(10_000), audit=log)
    with pytest.raises(LLMError) as error:
        client.complete("do not store this prompt", [Message("user", "private")])

    serialized = str(error.value) + log.path.read_text(encoding="utf-8")
    for secret in (bearer, extra_groq_key, api_key_value, authorization_value, GROQ_FAKE_KEY,
                   "do not store this prompt", "private"):
        assert secret not in serialized
    assert "[REDACTED]" in serialized
    assert len(transport.calls) == 1
    assert audit.verify(log.path).ok


def test_cloudflare_1010_is_reported_as_access_denial_not_auth_failure(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", GROQ_FAKE_KEY)
    body = json.dumps({"error": {"message": f"Cloudflare error code: 1010; token={GROQ_FAKE_KEY}"}})
    provider = build_provider(Settings.from_env(), transport=FakeTransport([(403, body)]))
    with pytest.raises(LLMError) as error:
        provider.complete("", [Message("user", "q")])
    assert type(error.value) is LLMError
    assert "HTTP 403, Cloudflare error 1010" in str(error.value)
    assert GROQ_FAKE_KEY not in str(error.value)

    log = AuditLog(tmp_path / "provider-error.jsonl")
    log.record("provider_error", error=str(error.value))
    serialized = log.path.read_text(encoding="utf-8")
    assert GROQ_FAKE_KEY not in serialized
    assert "Cloudflare error 1010" in serialized
    assert audit.verify(log.path).ok


def test_groq_key_redaction_in_audit_records():
    assert GROQ_FAKE_KEY not in audit.redact_secrets(f"token={GROQ_FAKE_KEY}")


def test_groq_key_is_not_selected_for_gemini(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", GROQ_FAKE_KEY)
    settings = Settings.from_env()
    assert settings.provider == "gemini" and settings.api_key == ""
    gemini = build_provider(settings, transport=FakeTransport([]))
    assert isinstance(gemini, GeminiProvider)


def test_record_then_replay_roundtrip(tmp_path):
    p, _, _ = provider([(200, ok_body("one")), (200, ok_body("two"))])
    rec = RecordingProvider(p, tmp_path / "c" / "cassette.jsonl")
    rec.complete("", [Message("user", "a")])
    rec.complete("", [Message("user", "b")])
    rep = ReplayProvider(tmp_path / "c" / "cassette.jsonl")
    assert rep.complete("", []).text == "one"
    assert rep.complete("", []).text == "two"
    with pytest.raises(LLMError, match="exhausted"):
        rep.complete("", [])


def test_recording_provider_redacts_keys_from_cassette(tmp_path):
    fake_key = "AIzaSy-SECRET-KEY-123"
    p, _, _ = provider([(200, ok_body(f"model echoed {fake_key}"))])
    cassette = tmp_path / "cassette.jsonl"
    RecordingProvider(p, cassette).complete("", [Message("user", "hello")])
    assert fake_key not in cassette.read_text(encoding="utf-8")


def test_budget_exceeded():
    b = TokenBudget(10)
    b.charge(LLMResponse("x", "m", 4, 3))
    with pytest.raises(BudgetExceeded):
        b.charge(LLMResponse("x", "m", 4, 3))


def test_client_audits_every_call(tmp_path):
    p, _, _ = provider([(200, ok_body("done", 3, 2))])
    log = AuditLog(tmp_path / "a.jsonl")
    client = LLMClient(p, TokenBudget(1000), audit=log)
    client.complete("sys", [Message("user", "fix it")])
    entries = list(audit.read(tmp_path / "a.jsonl"))
    assert entries[0]["kind"] == "llm" and entries[0]["data"]["response"] == "done"
    assert KEY not in json.dumps(entries)
    assert audit.verify(tmp_path / "a.jsonl").ok


def test_malformed_response_retries_once_and_audits_safe_diagnostics(tmp_path):
    private_input = "private request body must not be audited"
    malformed = malformed_body(
        finish_message=f"backend detail {KEY}", content={"parts": []},
    )
    p, transport, _ = provider([(200, malformed), (200, ok_body("OK"))], models=("m1",))
    log = AuditLog(tmp_path / "malformed-retry.jsonl")
    client = LLMClient(p, TokenBudget(1000), audit=log)

    response = client.complete("private system prompt", [Message("user", private_input)], json_mode=True)

    assert response.text == "OK"
    assert client.calls == 2 and len(transport.calls) == 2
    assert transport.calls[0][0] == transport.calls[1][0]
    assert transport.calls[0][2] == transport.calls[1][2]  # same logical request
    entries = list(audit.read(log.path))
    error = next(e["data"] for e in entries if e["kind"] == "llm_response_error")
    retry = next(e["data"] for e in entries if e["kind"] == "llm_malformed_retry")
    success = next(e["data"] for e in entries if e["kind"] == "llm")
    assert error["finish_reason"] == "MALFORMED_RESPONSE"
    assert error["finish_message"] and error["candidate_count"] == 1
    assert error["candidate_content_exists"] is True
    assert error["parts_exist"] is False and error["usable_text_exists"] is False
    assert error["model"] == "m1" and error["duration_s"] >= 0
    assert error["request_count"] == 1
    assert retry["retry_outcome"] == "succeeded" and retry["request_count"] == 2
    assert retry["retry_duration_s"] >= 0 and success["request_count"] == 2
    serialized = json.dumps(entries)
    assert KEY not in serialized
    assert "x-goog-api-key" not in serialized and "Authorization" not in serialized
    assert private_input not in serialized and "private system prompt" not in serialized
    assert audit.verify(log.path).ok


def test_two_malformed_responses_escalate_after_exactly_one_retry(tmp_path):
    p, transport, _ = provider([
        (200, malformed_body()), (200, malformed_body(finish_message="still malformed")),
    ], models=("m1",))
    log = AuditLog(tmp_path / "malformed-twice.jsonl")
    client = LLMClient(p, TokenBudget(1000), audit=log)
    with pytest.raises(LLMResponseError, match="MALFORMED_RESPONSE"):
        client.complete("", [Message("user", "q")], json_mode=True)
    assert client.calls == 2 and len(transport.calls) == 2
    entries = list(audit.read(log.path))
    errors = [e["data"] for e in entries if e["kind"] == "llm_response_error"]
    retry = next(e["data"] for e in entries if e["kind"] == "llm_malformed_retry")
    assert [e["request_count"] for e in errors] == [1, 2]
    assert all(e["duration_s"] >= 0 for e in errors)
    assert retry["retry_outcome"] == "failed" and retry["failure_kind"] == "malformed_response"
    assert audit.verify(log.path).ok


@pytest.mark.parametrize("status,body", [
    (400, '{"error":{"message":"bad request"}}'),
    (401, '{"error":{"message":"API key rejected"}}'),
    (429, '{}'),
    # NOTE: synthetic network 599 IS now bounded-retried once for Gemini (see F10); removed here.
])
def test_non_malformed_provider_errors_are_not_retried(status, body, tmp_path):
    p, transport, sleeps = provider([(status, body), (200, ok_body())], models=("m1", "m2"))
    client = LLMClient(p, TokenBudget(1000))
    with pytest.raises(LLMError):
        client.complete("", [Message("user", "q")])
    assert client.calls == 1 and len(transport.calls) == 1 and sleeps == []


def test_http_503_retries_once_and_audits_both_attempts(tmp_path):
    p, transport, _ = provider([(503, '{"error":{"message":"busy"}}'),
                                (200, ok_body("OK"))], models=("m1",))
    log = AuditLog(tmp_path / "503-retry.jsonl")
    delays = []
    client = LLMClient(p, TokenBudget(1000), audit=log, retry_sleep=delays.append)
    response = client.complete("system", [Message("user", "same request")], json_mode=True)
    assert response.text == "OK"
    assert len(transport.calls) == 2 and client.calls == 2
    assert transport.calls[0][0] == transport.calls[1][0]
    assert transport.calls[0][2] == transport.calls[1][2]
    assert delays == [0.25]
    entries = list(audit.read(log.path))
    errors = [e["data"] for e in entries if e["kind"] == "llm_http_error"]
    retry = next(e["data"] for e in entries if e["kind"] == "llm_503_retry")
    success = next(e["data"] for e in entries if e["kind"] == "llm")
    assert [(e["status"], e["request_count"]) for e in errors] == [(503, 1)]
    assert errors[0]["duration_s"] >= 0
    assert retry["retry_outcome"] == "succeeded" and retry["request_count"] == 2
    assert success["request_count"] == 2
    assert audit.verify(log.path).ok


def test_http_503_retry_failure_escalates_after_two_attempts_without_secrets(tmp_path):
    p, transport, _ = provider([(503, '{"error":{"message":"first"}}'),
                                (503, '{"error":{"message":"second ' + KEY + '"}}')],
                               models=("m1",))
    log = AuditLog(tmp_path / "503-twice.jsonl")
    client = LLMClient(p, TokenBudget(1000), audit=log, retry_sleep=lambda _delay: None)
    with pytest.raises(LLMHTTPError):
        client.complete("private", [Message("user", "private")])
    entries = list(audit.read(log.path))
    errors = [e["data"] for e in entries if e["kind"] == "llm_http_error"]
    retry = next(e["data"] for e in entries if e["kind"] == "llm_503_retry")
    assert len(transport.calls) == 2 and client.calls == 2
    assert [e["request_count"] for e in errors] == [1, 2]
    assert retry["retry_outcome"] == "failed" and retry["request_count"] == 2
    serialized = json.dumps(entries)
    assert KEY not in serialized and "x-goog-api-key" not in serialized
    assert "Authorization" not in serialized and "private" not in serialized
    assert audit.verify(log.path).ok


def test_http_503_retry_delay_is_clamped():
    p, transport, _ = provider([(503, '{}'), (200, ok_body())], models=("m1",))
    delays = []
    client = LLMClient(p, TokenBudget(1000), retry_sleep=delays.append,
                       http_503_retry_delay_s=99)
    client.complete("", [Message("user", "q")])
    assert delays == [0.5] and len(transport.calls) == 2


def test_http_503_followed_by_timeout_is_audited_and_not_retried_again(tmp_path):
    def timeout(_url):
        raise TimeoutError("request deadline exceeded")

    p, transport, _ = provider([(503, '{}'), timeout, (200, ok_body())], models=("m1",))
    log = AuditLog(tmp_path / "503-timeout.jsonl")
    client = LLMClient(p, TokenBudget(1000), audit=log, retry_sleep=lambda _delay: None)
    with pytest.raises(LLMTimeout):
        client.complete("", [Message("user", "q")])
    entries = list(audit.read(log.path))
    timeout_record = next(e["data"] for e in entries if e["kind"] == "llm_timeout")
    retry = next(e["data"] for e in entries if e["kind"] == "llm_503_retry")
    assert client.calls == 2 and len(transport.calls) == 2
    assert timeout_record["request_count"] == 2 and timeout_record["duration_s"] >= 0
    assert retry["retry_outcome"] == "failed" and retry["request_count"] == 2
    assert audit.verify(log.path).ok


def test_other_empty_response_finish_reason_is_diagnosed_without_retry(tmp_path):
    p, transport, _ = provider([
        (200, malformed_body(finish_reason="SAFETY")), (200, ok_body()),
    ], models=("m1",))
    log = AuditLog(tmp_path / "other-finish.jsonl")
    client = LLMClient(p, TokenBudget(1000), audit=log)
    with pytest.raises(LLMResponseError, match="SAFETY"):
        client.complete("", [Message("user", "q")])
    assert client.calls == 1 and len(transport.calls) == 1
    entries = list(audit.read(log.path))
    error = next(e["data"] for e in entries if e["kind"] == "llm_response_error")
    assert error["finish_reason"] == "SAFETY"
    assert not any(e["kind"] == "llm_malformed_retry" for e in entries)


def test_dotenv_and_settings(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# c\nGEMINI_API_KEY="abc123"  # trailing\nLLM_MODEL=gemini-x\nMAX_STEPS=7\n')
    for k in ("LLM_PROVIDER", "GEMINI_API_KEY", "GROQ_API_KEY", "LLM_MODEL",
              "LLM_FALLBACK_MODELS", "LLM_BASE_URL", "LLM_REQUEST_TIMEOUT_S", "MAX_STEPS",
              "MAX_TOKENS", "GOOGLE_API_KEY", "LLM_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert load_dotenv(env)
    s = Settings.from_env()
    assert s.api_key == "abc123" and s.model == "gemini-x" and s.max_steps == 7
    assert "gemini-3.5-flash" in s.fallback_models
    prov = build_provider(s)
    assert prov.models[0] == "gemini-x"
    assert prov.timeout_s == 30.0


def test_flash_lite_is_default_and_model_override_is_preserved(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "LLM_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_FALLBACK_MODELS", raising=False)
    settings = Settings.from_env()
    assert settings.model == "gemini-3.5-flash-lite"
    assert settings.fallback_models == ("gemini-3.5-flash",)
    assert build_provider(settings).models == ["gemini-3.5-flash-lite", "gemini-3.5-flash"]

    monkeypatch.setenv("LLM_MODEL", "gemini-override")
    overridden = Settings.from_env()
    assert overridden.model == "gemini-override"
    assert build_provider(overridden).models[0] == "gemini-override"


def test_unknown_provider():
    with pytest.raises(LLMConfigError):
        build_provider(Settings(provider="nope"))


def test_request_timeout_is_configurable_and_positive(monkeypatch):
    monkeypatch.setenv("LLM_REQUEST_TIMEOUT_S", "12.5")
    settings = Settings.from_env()
    assert settings.request_timeout_s == 12.5
    assert build_provider(settings).timeout_s == 12.5
    for invalid in ("0", "-1", "nan", "inf"):
        monkeypatch.setenv("LLM_REQUEST_TIMEOUT_S", invalid)
        with pytest.raises(LLMConfigError, match="positive finite"):
            Settings.from_env()


def test_timeout_is_not_retried_and_client_audits_duration(tmp_path):
    def timeout(*_args):
        raise TimeoutError("simulated deadline")

    p, transport, sleeps = provider([timeout])
    log = AuditLog(tmp_path / "timeout.jsonl")
    client = LLMClient(p, TokenBudget(1000), audit=log)
    with pytest.raises(LLMTimeout):
        client.complete("sys", [Message("user", "request")])
    assert client.calls == 1 and len(transport.calls) == 1 and not sleeps
    entry = next(audit.read(log.path))
    assert entry["kind"] == "llm_timeout"
    assert entry["data"]["duration_s"] >= 0
    assert audit.verify(log.path).ok


def test_groq_http_400_multiturn_compacted_history_is_nonretryable_and_diagnostic(tmp_path):
    body = json.dumps({"error": {
        "message": "Failed to generate JSON. Please adjust your prompt.",
        "failed_generation": '{"thought":"premature","action":"finish","args":{"outcome":"needs-human"}}',
    }})
    p, transport = _groq_http_error_provider(body, retries=2)
    log = AuditLog(tmp_path / "groq-multiturn-400.jsonl")
    client = LLMClient(p, TokenBudget(10_000), audit=log)
    messages = [
        Message("user", "Investigate CI failure event..."),
        Message("assistant", '{"thought":"classify","action":"classify","args":{"classification":"code-regression"}}'),
        Message("user", "Classification recorded: code-regression"),
        Message("assistant", '{"thought":"inspect","action":"read_file","args":{"path":"tests/test_app.py"}}'),
        Message("user", "Tool read_file result (ok=True): ..."),
    ]

    with pytest.raises(LLMError, match="HTTP 400") as error:
        client.complete("system prompt requiring JSON object output", messages, json_mode=True)

    assert len(transport.calls) == 1 and client.calls == 1
    diagnostics = error.value.openai_http_diagnostics
    assert diagnostics["status"] == 400 and diagnostics["attempt_count"] == 1
    assert diagnostics["body_status"] == "parsed"
    assert diagnostics["failed_generation_present"] is True
    assert "premature" in diagnostics["failed_generation_excerpt"]
    serialized = str(error.value) + log.path.read_text(encoding="utf-8")
    assert "gsk_test_fake_credential_123456789012" not in serialized
    assert audit.verify(log.path).ok


# ---- F10: ONE bounded retry for Gemini synthetic network 599 only (mocked; no network) ----

def test_gemini_599_fails_once_retries_once_then_succeeds(tmp_path):
    p, transport, sleeps = provider([(599, "network error"), (200, ok_body("OK"))], models=("m1",))
    log = AuditLog(tmp_path / "599.jsonl")
    client = LLMClient(p, TokenBudget(1000), audit=log)
    resp = client.complete("", [Message("user", "q")], json_mode=True)
    assert resp.text == "OK"
    assert len(transport.calls) == 2 and client.calls == 1          # one LLM call; provider retried 599 once
    assert transport.calls[0][0] == transport.calls[1][0] and transport.calls[0][2] == transport.calls[1][2]  # same request
    assert resp.attempts == 2 and resp.prompt_tokens + resp.output_tokens == 8   # attempts + token accounting
    assert sleeps and sleeps[0] >= 0.0 and sleeps[0] <= 20.0        # bounded ~1s backoff
    entries = list(audit.read(log.path)); llm = [e["data"] for e in entries if e["kind"] == "llm"]
    assert llm and llm[-1]["attempts"] == 2 and audit.verify(log.path).ok
    # no secret / credential-bearing URL in error output or AUDIT TRACE (not the harness transport which holds the key to authenticate)
    blob = json.dumps(entries)
    assert KEY not in blob and "x-goog-api-key" not in blob and "Authorization" not in blob


def test_gemini_599_fails_twice_returns_safe_failure(tmp_path):
    p, transport, sleeps = provider([(599, "network error"), (599, "network error"), (200, ok_body())], models=("m1",))
    client = LLMClient(p, TokenBudget(1000))
    with pytest.raises(LLMError):
        client.complete("", [Message("user", "q")])
    assert len(transport.calls) == 2                                 # exactly one retry; NOT indefinite; no 3rd call


def test_gemini_non_599_error_does_not_trigger_599_retry(tmp_path):
    for status in (400, 401, 403, 404, 429, 500, 502, 503, 504):
        p, transport, sleeps = provider([(status, "{}"), (200, ok_body())], models=("m1",))
        client = LLMClient(p, TokenBudget(1000))
        try:
            client.complete("", [Message("user", "q")])
        except LLMError:
            pass
        # new 599-only retry NOT triggered by non-599; (503 has its own separate LLMClient once, distinct)
        assert not any(c for c in transport.calls[1:]) or status == 503
        if status != 503:
            assert len(transport.calls) == 1, status


def test_gemini_599_kill_switch_prevents_retry_between_attempts(tmp_path):
    ks = KillSwitch(tmp_path / ".kill")
    p, transport, sleeps = provider([], models=("m1",), kill=ks)    # provider.kill wired (as build_provider does)
    def trig(url, headers, body, timeout):
        ks.trigger("test")                                          # engage kill after first attempt
        return (599, "network error")
    transport.script = []; p.transport = trig
    client = LLMClient(p, TokenBudget(1000), kill=ks)
    with pytest.raises(KillSwitchTriggered):
        client.complete("", [Message("user", "q")])
    # kill checked before EVERY attempt incl. retry -> no second transport call (fresh kill)
    ks2 = KillSwitch(tmp_path / ".kill2"); calls = {"n": 0}
    def counting(url, headers, body, timeout):
        calls["n"] += 1; ks2.trigger("test"); return (599, "network error")
    p2 = GeminiProvider(api_key=KEY, models=["m1"], transport=counting, sleep=lambda _d: None, kill=ks2)
    with pytest.raises(KillSwitchTriggered):
        LLMClient(p2, TokenBudget(1000), kill=ks2).complete("", [Message("user", "q")])
    assert calls["n"] == 1                                          # retry prevented


def test_gemini_599_request_and_audit_attempt_counts(tmp_path):
    p, transport, _ = provider([(599, "network error"), (599, "network error")], models=("m1",))
    log = AuditLog(tmp_path / "c.jsonl")
    client = LLMClient(p, TokenBudget(1000), audit=log)
    with pytest.raises(LLMError):
        client.complete("", [Message("user", "q")])
    assert len(transport.calls) == 2                                 # both attempts counted (transport)
    assert client.calls == 1                                         # one LLMClient call; provider retried internally
    # audit chain intact; no secret; (Gemini 599 emits no `llm`; attempts reflected in transport count + success `attempts`)
    if log.path.exists():
        assert audit.verify(log.path).ok
        blob = log.path.read_text(encoding="utf-8")
        assert KEY not in blob and "x-goog-api-key" not in blob

