"""LLM layer: Gemini free tier (default), OpenAI-compatible (Ollama/Groq/etc.), and replay.

Design goals (hackathon): never leak credentials, keep provider failures bounded, and never let the
demo depend on live quota.
  * one same-model retry only when a Gemini candidate reports MALFORMED_RESPONSE without text
  * configured model fallback only when the requested model is not found
  * clear, human-readable diagnosis for a bad key / missing model
  * token budget (free tier has no dollar cost, so we cap tokens instead)
  * record real responses to a cassette, replay them later with no key and no network
Stdlib only: no SDK to install, nothing to break.
"""

from __future__ import annotations

import json
import random
from enum import Enum
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol, Sequence

from .audit import AuditLog, redact_secrets
from .killswitch import KillSwitch, KillSwitchTriggered

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
OPENAI_COMPAT_USER_AGENT = "NightShift/1.0 (Python; OpenAI-compatible API client)"
RETRYABLE = {429, 500, 502, 503, 504}
MAX_PROVIDER_ERROR_BODY_BYTES = 64 * 1024
MAX_PROVIDER_ERROR_MESSAGE_CHARS = 300
MAX_FAILED_GENERATION_EXCERPT_CHARS = 240
RESPONSE_FORMAT_MODES = ("json_object", "json_schema")

# Groq strict Structured Outputs (json_schema, strict=true) requires:
#   * every object — including nested ones — sets "additionalProperties": false;
#   * every property in "properties" is listed in "required";
#   * only the Groq-supported strict subset (type/enum/anyOf/properties/required/
#     additionalProperties/items; NOT minLength or other value constraints);
#   * optional fields cannot be omitted from "required" — Groq models optionality
#     with a union type (e.g. ["string","null"]) or, where a field may be absent,
#     a separate "anyOf" variant.
# We use closed "anyOf" variants so a key that is not valid for a tool can never
# be generated, and we never emit nulls. This keeps dispatch byte-identical to
# JSON Object Mode: `args.get(key, default)` only sees keys that are really there,
# optional fields are simply absent, and currently-rejected invalid values stay
# rejected. Non-empty strings, no-path-traversal, batch-size limits, and
# classification/outcome membership are still enforced downstream by
# `_parse_model_action` and the policy-enforced ToolBox — the strict schema only
# ever removes unknown keys; it never widens accepted inputs. (Plain JSON Schema
# cannot correlate sibling "action" with the matching "args" variant; dispatch
# remains the authoritative check that args match the chosen action.)
AGENT_ACTION_NAMES = (
    "classify",
    "list_dir",
    "read_file",
    "git_diff",
    "run_tests",
    "apply_patch",
    "write_report",
    "finish",
)
CLASSIFICATION_VALUES = ("flaky", "infra", "code-regression", "data/config", "unknown")
FINISH_OUTCOME_VALUES = ("fixed", "needs-human", "not-reproducible")

_CLASSIFICATION_SCHEMA = {"type": "string", "enum": list(CLASSIFICATION_VALUES)}
_RELATIVE_PATH_SCHEMA = {"type": "string"}
_PATH_LIST_SCHEMA = {"type": "array", "items": {"type": "string"}}
_STRING_SCHEMA = {"type": "string"}


def _closed_object(properties: dict[str, object]) -> dict[str, object]:
    """A closed object whose every property is required (Groq strict subset)."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


# Every per-tool argument shape, modeled explicitly. No tool argument is dropped;
# arbitrary/unknown keys are rejected by "additionalProperties": false.
_ACTION_ARGS_VARIANTS = [
    # classify
    _closed_object({"classification": _CLASSIFICATION_SCHEMA}),
    # list_dir: {"path"...} XOR {"paths"...} XOR neither (defaults to ".")
    _closed_object({}),
    _closed_object({"path": _RELATIVE_PATH_SCHEMA}),
    _closed_object({"paths": _PATH_LIST_SCHEMA}),
    # read_file: exactly one of {"path"} / {"paths"} (variant chosen above)
    # git_diff: optional {"path"} (keyless variant chosen above)
    # run_tests: optional {"target"}
    _closed_object({"target": _RELATIVE_PATH_SCHEMA}),
    # apply_patch
    _closed_object({"patch": _STRING_SCHEMA}),
    # write_report
    _closed_object({"filename": _STRING_SCHEMA, "content": _STRING_SCHEMA}),
    # finish: classification is optional in the action contract (defaults to
    # "unknown"); preserved both as an explicit value and as a keyless variant.
    _closed_object({
        "outcome": {"type": "string", "enum": list(FINISH_OUTCOME_VALUES)},
        "classification": _CLASSIFICATION_SCHEMA,
        "summary": _STRING_SCHEMA,
    }),
    _closed_object({
        "outcome": {"type": "string", "enum": list(FINISH_OUTCOME_VALUES)},
        "summary": _STRING_SCHEMA,
    }),
]

NIGHTSHIFT_ACTION_SCHEMA = {
    "type": "object",
    "required": ["thought", "action", "args"],
    "additionalProperties": False,
    "properties": {
        "thought": _STRING_SCHEMA,
        "action": {"type": "string", "enum": list(AGENT_ACTION_NAMES)},
        "args": {"anyOf": _ACTION_ARGS_VARIANTS},
    },
}
NIGHTSHIFT_ACTION_SCHEMA_VERSION = "2"


class LLMError(Exception):
    """Any LLM failure. Carries bounded, secret-free status metadata when known."""

    def __init__(self, message: str = "", *, status: int | None = None,
                 provider: str | None = None, model: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.provider = redact_secrets(str(provider)) if provider is not None else None
        self.model = redact_secrets(str(model)[:120]) if model is not None else None


class LLMConfigError(LLMError):
    """Bad/missing key or config: retrying will not help."""


class ReplayCassetteExhausted(LLMError):
    """Replay cassette exhausted; never provider-fallback eligible."""


class LLMTimeout(LLMError):
    """Provider request exceeded its configured deadline; do not retry or apply changes."""


class LLMResponseError(LLMError):
    """Gemini returned a response envelope without usable candidate text."""

    def __init__(self, diagnostics: dict[str, object]) -> None:
        self.diagnostics = diagnostics
        reason = diagnostics.get("finish_reason") or "unknown"
        model = diagnostics.get("model") or "unknown"
        block = diagnostics.get("block_reason")
        block_text = f", blockReason={block}" if block else ""
        super().__init__(f"Gemini returned no usable text (model={model}{block_text}, finishReason={reason})")


class LLMHTTPError(LLMError):
    """A Gemini HTTP error with safe status/model/timing metadata."""

    def __init__(self, status: int, model: str, message: str, duration_s: float) -> None:
        self.duration_s = round(duration_s, 3)
        self.safe_message = redact_secrets(str(message)[:300])
        model_safe = redact_secrets(str(model)[:120])
        super().__init__(f"Gemini request failed for {model_safe}: HTTP {status} ({self.safe_message})")
        self.status = status
        self.model = model_safe


class BudgetExceeded(LLMError):
    """Token budget for this run is used up."""


@dataclass(frozen=True)
class Message:
    role: str  # "user" | "assistant"
    content: str


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    attempts: int = 1
    provider: str = ""   # actual serving provider ("" -> fall back to provider.name)


# transport(url, headers, body_bytes, timeout) -> (status, body_text). Injectable for tests.
Transport = Callable[[str, dict, bytes, float], "tuple[int, str]"]


def urllib_transport(url: str, headers: dict, body: bytes, timeout: float) -> tuple[int, str]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise LLMTimeout("LLM request timed out") from exc
        return 599, "network error"  # do not include exception text (it can contain URL data)
    except (TimeoutError, socket.timeout) as exc:
        raise LLMTimeout("LLM request timed out") from exc
    except OSError:
        return 599, "network error"  # treated as retryable


class Provider(Protocol):
    name: str

    def complete(self, system: str, messages: Sequence[Message], *, json_mode: bool = False,
                 max_output_tokens: int = 2048, temperature: float = 0.2,
                 response_format_mode: str | None = None) -> LLMResponse: ...


def _error_text(body: str) -> str:
    try:
        data = json.loads(body)
        err = data.get("error", data)
        if isinstance(err, dict):
            return str(err.get("message") or err)[:300]
        return str(err)[:300]
    except (ValueError, AttributeError):
        return body[:300]


def _openai_error_diagnostics(body: str, *, status: int, attempts: int) -> dict[str, object]:
    """Extract a small safe summary; never keep provider bodies or request context."""
    details: dict[str, object] = {
        "status": int(status),
        "attempt_count": max(1, int(attempts)),
        "body_status": "unparsed",
        "error_message": "provider returned an HTTP error",
        "failed_generation_present": None,
        "failed_generation_excerpt": None,
    }
    if len(body.encode("utf-8", errors="replace")) > MAX_PROVIDER_ERROR_BODY_BYTES:
        details["body_status"] = "oversized"
        return details
    try:
        parsed = json.loads(body)
    except (ValueError, TypeError):
        details["body_status"] = "malformed"
        return details
    if not isinstance(parsed, dict):
        details["body_status"] = "unstructured"
        return details

    err = parsed.get("error", parsed)
    if not isinstance(err, dict):
        details["body_status"] = "unstructured"
        return details

    details["body_status"] = "parsed"
    message = err.get("message")
    if isinstance(message, (str, int, float)):
        safe_message = redact_secrets(str(message))[:MAX_PROVIDER_ERROR_MESSAGE_CHARS]
        details["error_message"] = safe_message or "provider returned an HTTP error"

    generation_container = err if "failed_generation" in err else parsed
    if "failed_generation" in generation_container:
        details["failed_generation_present"] = True
        generated = generation_container.get("failed_generation")
        if isinstance(generated, str):
            excerpt = generated
        else:
            try:
                excerpt = json.dumps(generated, ensure_ascii=False, separators=(",", ":"))
            except (TypeError, ValueError):
                excerpt = "[unavailable]"
        # Redact before clipping, while the bounded (64 KiB) response is still available.
        excerpt = redact_secrets(excerpt)[:MAX_FAILED_GENERATION_EXCERPT_CHARS]
        details["failed_generation_excerpt"] = excerpt
    else:
        details["failed_generation_present"] = False
    return details


def _openai_http_exception(status: int, model: str, attempts: int, duration_s: float,
                           body: str, *, message_prefix: str = "Provider error") -> LLMError:
    """Build the existing public error category with bounded diagnostic metadata."""
    details = _openai_error_diagnostics(body, status=status, attempts=attempts)
    summary = str(details["error_message"])
    excerpt = details.get("failed_generation_excerpt")
    suffix = f"; failed_generation excerpt: {excerpt}" if excerpt is not None else ""
    if status == 401 or message_prefix == "Provider authentication rejected":
        error: LLMError = LLMConfigError(
            f"{message_prefix} (HTTP {status}, attempts={details['attempt_count']}): {summary}{suffix}"
        )
    elif status == 403 and message_prefix == "Provider access denied (Cloudflare error 1010)":
        error = LLMError(
            f"Provider access denied (HTTP 403, Cloudflare error 1010, "
            f"attempts={details['attempt_count']}): {summary}{suffix}"
        )
    elif status == 403:
        error = LLMError(
            f"Provider access denied (HTTP 403, attempts={details['attempt_count']}): {summary}{suffix}"
        )
    else:
        error = LLMError(
            f"{message_prefix} HTTP {status} (attempts={details['attempt_count']}): {summary}{suffix}"
        )
    details["model"] = redact_secrets(str(model)[:120])
    details["duration_s"] = round(max(0.0, duration_s), 3)
    # This contains only scalar metadata and bounded, redacted strings; no raw body or headers.
    error.openai_http_diagnostics = details  # type: ignore[attr-defined]
    error.status = int(status)  # normalized for provider-router classification
    error.model = details["model"]  # type: ignore[assignment]
    return error


def _post_with_retry(transport: Transport, url: str, headers: dict, payload: dict, *,
                     retries: int, timeout: float, sleep: Callable[[float], None],
                     kill: KillSwitch | None,
                     retryable_statuses: set[int] | None = None) -> tuple[int, str, int]:
    """Return (status, body, attempts). Retries only retryable statuses.

    `retryable_statuses` defaults to `RETRYABLE | {599}` (unchanged); a caller may pass a
    narrower set (e.g. `{599}` for Gemini's one synthetic-network retry). `kill.check()` runs
    before EVERY attempt (including retries); `attempts` counts every transport call. Synthetic
    network 599 / `urllib` `URLError`/`OSError` handling in `urllib_transport` is unchanged;
    `LLMTimeout` is never converted to 599 and never retried; `retries=0` disables retry.
    """
    body = json.dumps(payload).encode("utf-8")
    attempts = 0
    status, text = 0, ""
    retryable = retryable_statuses if retryable_statuses is not None else (RETRYABLE | {599})
    for attempt in range(retries + 1):
        if kill is not None:
            kill.check()
        attempts += 1
        try:
            status, text = transport(url, headers, body, timeout)
        except (TimeoutError, socket.timeout) as exc:
            raise LLMTimeout("LLM request timed out") from exc
        if status == 200 or status not in retryable:
            return status, text, attempts
        if attempt < retries:
            sleep(min(20.0, (2 ** attempt) + random.random()))
    return status, text, attempts


# ---------------------------------------------------------------------------------- Gemini
@dataclass(repr=False)
class GeminiProvider:
    api_key: str
    models: list[str]
    transport: Transport = urllib_transport
    base_url: str = GEMINI_BASE
    timeout_s: float = 90.0
    sleep: Callable[[float], None] = time.sleep
    kill: KillSwitch | None = None
    name: str = "gemini"
    skipped: dict[str, str] = field(default_factory=dict)

    def __repr__(self) -> str:
        return (f"GeminiProvider(name={self.name!r}, models={self.models!r}, base_url={self.base_url!r}, "
                f"timeout_s={self.timeout_s!r}, api_key_set={bool(self.api_key)})")

    def complete(self, system, messages, *, json_mode=False, max_output_tokens=2048,
                  temperature=0.2, response_format_mode=None) -> LLMResponse:
        if not self.api_key:
            raise LLMConfigError("No Gemini API key. Put GEMINI_API_KEY=... in your .env file.")
        payload: dict = {
            "contents": [
                {"role": "model" if m.role == "assistant" else "user", "parts": [{"text": m.content}]}
                for m in messages
            ],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_output_tokens},
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        if json_mode:
            payload["generationConfig"]["responseMimeType"] = "application/json"

        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        failures: list[str] = []
        for model in self.models:
            start = time.monotonic()
            status, text, attempts = _post_with_retry(
                self.transport, f"{self.base_url}/models/{model}:generateContent", headers, payload,
                # ONE bounded retry ONLY for synthetic network 599; no 429/5xx/malformed/auth retry;
                # ~1s backoff; kill-checked before every attempt; timeout/retryable set unchanged otherwise.
                retries=1, timeout=self.timeout_s, sleep=self.sleep, kill=self.kill,
                retryable_statuses={599})
            if status == 200:
                return self._parse(text, model, attempts, time.monotonic() - start)
            msg = _error_text(text)
            if status in (400, 401, 403) and ("api key" in msg.lower() or "api_key" in msg.lower()
                                              or status in (401, 403)):
                raise LLMConfigError(
                    f"Gemini rejected the API key (HTTP {status}): {msg}. "
                    "Create a fresh key in Google AI Studio and update GEMINI_API_KEY in .env.",
                    status=status, provider=self.name, model=model)
            if status == 400:
                raise LLMError(f"Gemini rejected the request (HTTP 400) on {model}: {msg}",
                               status=400, provider=self.name, model=model)
            if status == 404:
                reason = "model not found"
                self.skipped[model] = reason
                failures.append(f"{model}: {reason} ({msg})")
                continue
            reason = "quota/rate limit" if status == 429 else f"HTTP {status}"
            if status == 503:
                raise LLMHTTPError(status, model, msg, time.monotonic() - start)
            raise LLMError(f"Gemini request failed for {model}: {reason} ({msg})",
                           status=status, provider=self.name, model=model)
        raise LLMError("All Gemini models failed -> " + " | ".join(failures),
                       status=404, provider=self.name, model=",".join(self.models))

    @staticmethod
    def _parse(body: str, model: str, attempts: int, latency: float) -> LLMResponse:
        try:
            data = json.loads(body)
        except ValueError as exc:
            raise LLMError(f"Gemini returned non-JSON: {body[:200]}") from exc
        raw_candidates = data.get("candidates")
        cands = raw_candidates if isinstance(raw_candidates, list) else []
        text = ""
        candidate = cands[0] if cands and isinstance(cands[0], dict) else {}
        content = candidate.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        usable_parts = parts if isinstance(parts, list) else []
        text = "".join(p.get("text", "") for p in usable_parts
                       if isinstance(p, dict) and not p.get("thought")
                       and isinstance(p.get("text"), str))
        if not text.strip():
            finish = candidate.get("finishReason")
            finish_message = candidate.get("finishMessage")
            prompt_feedback = data.get("promptFeedback")
            block_reason = (prompt_feedback.get("blockReason")
                            if isinstance(prompt_feedback, dict) else None)
            safe_message = (redact_secrets(finish_message[:500])
                            if isinstance(finish_message, str) else None)
            diagnostics: dict[str, object] = {
                "model": redact_secrets(str(model)[:120]),
                "finish_reason": redact_secrets(str(finish)[:120]) if finish is not None else None,
                "finish_message": safe_message,
                "block_reason": (redact_secrets(str(block_reason)[:120])
                                 if block_reason is not None else None),
                "candidate_count": len(cands),
                "candidate_content_exists": content is not None,
                "parts_exist": bool(usable_parts),
                "usable_text_exists": False,
                "duration_s": round(latency, 3),
            }
            raise LLMResponseError(diagnostics)
        usage = data.get("usageMetadata") or {}
        out = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))
        return LLMResponse(text, model, int(usage.get("promptTokenCount", 0)), out, latency, attempts,
                           provider="gemini")


# ---------------------------------------------------------------- OpenAI-compatible (Ollama...)
@dataclass(repr=False)
class OpenAICompatProvider:
    base_url: str  # e.g. http://localhost:11434/v1  (Ollama)
    model: str
    api_key: str = ""
    transport: Transport = urllib_transport
    retries: int = 2
    timeout_s: float = 120.0
    sleep: Callable[[float], None] = time.sleep
    kill: KillSwitch | None = None
    name: str = "openai-compatible"
    response_format_mode: str = "json_object"
    response_format_schema: dict[str, object] | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)  # e.g. OpenRouter attribution

    def __repr__(self) -> str:
        return (f"OpenAICompatProvider(name={self.name!r}, model={self.model!r}, base_url={self.base_url!r}, "
                f"retries={self.retries!r}, timeout_s={self.timeout_s!r}, response_format_mode={self.response_format_mode!r}, "
                f"api_key_set={bool(self.api_key)}, extra_header_keys={sorted(self.extra_headers)})")

    def complete(self, system, messages, *, json_mode=False, max_output_tokens=2048,
                  temperature=0.2, response_format_mode=None) -> LLMResponse:
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": m.role, "content": m.content} for m in messages]
        payload: dict = {"model": self.model, "messages": msgs, "temperature": temperature,
                          "max_tokens": max_output_tokens}
        mode = response_format_mode or self.response_format_mode
        if mode == "json_object":
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
        elif mode == "json_schema":
            schema = self.response_format_schema if self.response_format_schema is not None else NIGHTSHIFT_ACTION_SCHEMA
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "nightshift_action",
                    "strict": True,
                    "schema": schema,
                },
            }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers["User-Agent"] = OPENAI_COMPAT_USER_AGENT
        for header_name, header_value in self.extra_headers.items():
            if header_name.lower() in ("authorization", "content-type"):
                continue  # never allow overriding auth/content headers
            headers[header_name] = header_value
        start = time.monotonic()
        status, text, attempts = _post_with_retry(
            self.transport, self.base_url.rstrip("/") + "/chat/completions", headers, payload,
            retries=self.retries, timeout=self.timeout_s, sleep=self.sleep, kill=self.kill)
        if status != 200:
            error_details = _openai_error_diagnostics(text, status=status, attempts=attempts)
            safe_error = str(error_details["error_message"])
            if status == 403 and _is_cloudflare_1010(text):
                raise _openai_http_exception(
                    status, self.model, attempts, time.monotonic() - start, text,
                    message_prefix="Provider access denied (Cloudflare error 1010)",
                )
            if status == 401:
                raise _openai_http_exception(
                    status, self.model, attempts, time.monotonic() - start, text,
                    message_prefix="Provider authentication rejected",
                )
            if status == 403 and any(marker in safe_error.lower() for marker in
                                     ("invalid api key", "invalid_api_key", "authentication failed")):
                raise _openai_http_exception(
                    status, self.model, attempts, time.monotonic() - start, text,
                    message_prefix="Provider authentication rejected",
                )
            if status == 403:
                raise _openai_http_exception(
                    status, self.model, attempts, time.monotonic() - start, text,
                    message_prefix="Provider access denied",
                )
            raise _openai_http_exception(
                status, self.model, attempts, time.monotonic() - start, text,
            )
        try:
            data = json.loads(text)
            content = data["choices"][0]["message"]["content"] or ""
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected provider response: {redact_secrets(text[:200])}") from exc
        if not content.strip():
            raise LLMError("Provider returned empty text")
        usage = data.get("usage") or {}
        return LLMResponse(content, self.model, int(usage.get("prompt_tokens", 0)),
                           int(usage.get("completion_tokens", 0)), time.monotonic() - start, attempts,
                           provider=self.name)


def _is_cloudflare_1010(body: str) -> bool:
    """Recognize Cloudflare's 1010 response without retaining or emitting its body."""
    sample = body[:4096].lower()
    return "1010" in sample and ("cloudflare" in sample or "error code" in sample)


# ----------------------------------------------------------------------- multi-provider router
class FallbackReason(Enum):
    """Normalized, provider-agnostic fallback reason (no secrets)."""
    TIMEOUT = "timeout"
    NETWORK_ERROR = "network_error"
    RATE_LIMITED = "rate_limited"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    PROVIDER_REQUEST_INCOMPATIBLE = "provider_request_incompatible"


@dataclass(frozen=True)
class ProviderCapabilities:
    """What a route honestly supports. Nothing is claimed unless configured/verified."""
    supports_json_object: bool = True
    supports_json_schema: bool = False   # Gemini/Groq not claimed; OpenRouter opt-in per route


@dataclass(frozen=True)
class ProviderRoute:
    """One provider endpoint in the router order. provider/model IDs are opaque configurable strings."""
    provider: Provider
    provider_name: str
    model: str                            # provider-specific model id (never secret)
    priority: int                         # lower tried first; Gemini=0, Groq=1, OpenRouter=2
    capabilities: ProviderCapabilities = field(default_factory=ProviderCapabilities)
    enabled: bool = True


@dataclass(frozen=True)
class FallbackPolicy:
    """Bounded fallback. Hard limit: one attempt per route invocation; no route re-queuing."""
    fallback_reasons: frozenset = frozenset(FallbackReason)   # eligible set
    max_total_attempts: int = 8                               # global ceiling across this complete() call

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_total_attempts", max(1, int(self.max_total_attempts)))


# Provider-specific request-incompatibility markers (lowercased substring match). "known" only.
_INCOMPATIBLE_MARKERS = (
    "response_format", "json_schema", "json_object", "additionalproperties", "invalid json schema",
    "invalid schema", "nightshift_action", "unknown parameter", "unknown field", "unsupported",
    "not supported", "does not support", "unrecognized request", "unrecognized field",
    "model not found", "unknown model", "invalid model", "failed to validate json",
    "failed to generate json", "missing", "required", "properties",
)


def _status_of(exc: BaseException) -> int | None:
    status = getattr(exc, "status", None)
    if isinstance(status, int):
        return status
    details = getattr(exc, "openai_http_diagnostics", None)
    if isinstance(details, dict):
        st = details.get("status")
        return st if isinstance(st, int) else None
    diagnostics = getattr(exc, "diagnostics", None)
    if isinstance(diagnostics, dict):
        st = diagnostics.get("status")
        return st if isinstance(st, int) else None
    return None


def classify_failure(exc: BaseException) -> FallbackReason | None:
    """Map a provider failure to a fallback reason, or None if NOT fallback-eligible.

    Never eligible: KillSwitchTriggered, BudgetExceeded, LLMConfigError (missing creds /
    auth), LLMResponseError (no usable model text), ReplayCassetteExhausted, unknown errors.
    A provider access-denied (401/403) is not fallback-eligible. A non-retryable error is
    never retried on the same route; eligibility only permits a *different* route, bounded.
    """
    # --- hard non-eligible ---
    if isinstance(exc, (KillSwitchTriggered, BudgetExceeded, LLMConfigError,
                        LLMResponseError, ReplayCassetteExhausted)):
        return None
    if isinstance(exc, LLMTimeout):
        return FallbackReason.TIMEOUT
    if not isinstance(exc, LLMError):
        return None  # unknown exception type -> no fallback

    status = _status_of(exc)
    msg = str(exc).lower()

    # auth / access denied are NOT request incompatibilities
    if status in (401, 403):
        return None

    # rate limit (after existing in-provider retries)
    if status == 429:
        return FallbackReason.RATE_LIMITED

    # provider unavailable (after existing in-provider retries)
    if status in (500, 502, 503, 504, 599):
        return FallbackReason.PROVIDER_UNAVAILABLE

    # known provider-specific request incompatibility
    if status == 404:
        return FallbackReason.PROVIDER_REQUEST_INCOMPATIBLE
    if status in (400, 422) and any(marker in msg for marker in _INCOMPATIBLE_MARKERS):
        return FallbackReason.PROVIDER_REQUEST_INCOMPATIBLE

    # network failure not carrying a status
    if status == 599 or "network error" in msg or "connection" in msg or "url error" in msg:
        return FallbackReason.NETWORK_ERROR

    return None


@dataclass(repr=False)
class LLMRouter:
    """Bounded multi-provider router; structurally a `Provider`. ONE agent. No multi-agent.

    Ordered routes (default Gemini -> Groq -> OpenRouter). Tries each eligible route at most
    ONCE per complete() call, in priority order; preserves each provider's own retry; never
    re-queues; never retries a non-retryable error on the same route; hard total cap; bounded
    cross-provider fallback ONLY for `FallbackReason` in `policy.fallback_reasons`. Returns the
    successful provider's ORIGINAL `LLMResponse.text` unchanged; `_parse_model_action` unchanged.
    `json_object` default; never silently downgrades `json_schema`. Kill switch checked before
    every attempt and after each call; KillSwitchTriggered/BudgetExceeded propagate. No secrets
    in audit; provider/model/reason/format/attempts recorded.
    """

    routes: list
    policy: FallbackPolicy = field(default_factory=FallbackPolicy)
    audit: AuditLog | None = None
    kill: KillSwitch | None = None
    name: str = "llm-router"
    response_format_mode: str = "json_object"
    config_warnings: list = field(default_factory=list)

    def __post_init__(self) -> None:
        self.routes = sorted(self.routes, key=lambda r: r.priority)

    def __repr__(self) -> str:
        # secret-free: provider names + model ids only; never provider internals/keys
        routes = [(r.provider_name, r.model, r.priority, r.enabled) for r in self.routes]
        return (f"LLMRouter(name={self.name!r}, routes={routes!r}, "
                f"response_format_mode={self.response_format_mode!r}, max_total_attempts={self.policy.max_total_attempts!r})")

    # -- helpers ---------------------------------------------------------------
    def _audit(self, kind: str, **data) -> None:
        if self.audit is not None:
            self.audit.record(kind, **data)

    def _check_kill(self) -> None:
        if self.kill is not None:
            self.kill.check()

    @staticmethod
    def _mode_supported(route: ProviderRoute, mode: str) -> bool:
        if mode == "json_object":
            return route.capabilities.supports_json_object
        if mode == "json_schema":
            return route.capabilities.supports_json_schema
        return False

    # -- main ------------------------------------------------------------------
    def complete(self, system: str, messages: Sequence[Message], *, json_mode: bool = False,
                 max_output_tokens: int = 2048, temperature: float = 0.2,
                 response_format_mode: str | None = None) -> LLMResponse:
        self._check_kill()
        mode = response_format_mode or self.response_format_mode or "json_object"
        if mode not in RESPONSE_FORMAT_MODES:
            raise LLMError(f"unknown response_format_mode {mode!r}")  # no silent downgrade

        ordered = [r for r in self.routes if r.enabled and self._mode_supported(r, mode)]
        if not ordered:
            self._audit("llm_router_failed", response_format_mode=mode,
                        reason="no_configured_provider_supports_requested_format",
                        requested_format=mode, total_attempts=0)
            raise LLMError(
                f"no configured provider supports response_format {mode!r}; "
                "refusing to silently downgrade; safe escalation")

        max_attempts = min(len(ordered), self.policy.max_total_attempts)
        attempts_made = 0
        fallbacks = 0
        last_exc: BaseException | None = None

        for index, route in enumerate(ordered):
            if attempts_made >= max_attempts:
                break
            self._check_kill()
            attempts_made += 1
            started = time.monotonic()
            self._audit(
                "llm_provider_selected",
                provider=route.provider_name, model=redact_secrets(str(route.model)[:120]),
                provider_attempt_index=attempts_made, fallback_index=fallbacks,
                response_format_mode=mode, json_mode=json_mode,
                schema_version=NIGHTSHIFT_ACTION_SCHEMA_VERSION,
                max_output_tokens=max_output_tokens, temperature=temperature,
            )
            try:
                resp = route.provider.complete(
                    system, messages, json_mode=json_mode, max_output_tokens=max_output_tokens,
                    temperature=temperature, response_format_mode=mode,
                )
            except KillSwitchTriggered:
                raise
            except BudgetExceeded:
                raise
            except Exception as exc:  # classify; unknown -> no fallback
                last_exc = exc
                reason = classify_failure(exc)
                self._check_kill()  # a kill engaged during the call stops everything
                duration = round(time.monotonic() - started, 3)
                will_fallback = (
                    reason is not None
                    and reason in self.policy.fallback_reasons
                    and attempts_made < max_attempts
                )
                self._audit(
                    "llm_provider_failed",
                    provider=route.provider_name, model=redact_secrets(str(route.model)[:120]),
                    provider_attempt_index=attempts_made, fallback_index=fallbacks,
                    response_format_mode=mode,
                    reason=(reason.value if reason else "not_fallback_eligible"),
                    status=_status_of(exc), error=redact_secrets(str(exc))[:300],
                    duration_s=duration, will_fallback=will_fallback,
                )
                if not will_fallback:
                    # non-eligible or exhausted: propagate ORIGINAL exception type/message
                    self._audit("llm_router_failed", provider=route.provider_name,
                                model=redact_secrets(str(route.model)[:120]),
                                response_format_mode=mode,
                                reason=(reason.value if reason else "not_fallback_eligible"),
                                total_attempts=attempts_made, fallbacks=fallbacks)
                    raise
                # bounded cross-provider fallback to a DIFFERENT route
                next_route = ordered[index + 1] if index + 1 < len(ordered) else None
                next_route = next_route if next_route and attempts_made < max_attempts else None
                fallbacks += 1
                self._audit(
                    "llm_fallback",
                    from_provider=route.provider_name, to_provider=(next_route.provider_name if next_route else None),
                    from_model=redact_secrets(str(route.model)[:120]),
                    to_model=(redact_secrets(str(next_route.model)[:120]) if next_route else None),
                    reason=(reason.value if reason else "unknown"),
                    fallback_index=fallbacks, provider_attempt_index=attempts_made,
                    response_format_mode=mode, duration_s=duration,
                )
                continue

            self._check_kill()
            duration = round(time.monotonic() - started, 3)
            # original response text returned untouched; `_parse_model_action` unchanged
            self._audit(
                "llm_router_success",
                final_provider=(resp.provider or route.provider_name),
                provider=route.provider_name, model=redact_secrets(str(resp.model)[:120]),
                provider_attempt_index=attempts_made, fallback_index=fallbacks,
                total_attempts=attempts_made, fallbacks=fallbacks, fallback_used=fallbacks > 0,
                response_format_mode=mode,
                prompt_tokens=resp.prompt_tokens, output_tokens=resp.output_tokens,
                tokens_used=resp.prompt_tokens + resp.output_tokens,
                attempts=resp.attempts, duration_s=duration,
            )
            return resp

        # should not happen (loop only continues when will_fallback), but stay safe
        raise (last_exc if isinstance(last_exc, LLMError)
               else LLMError("all providers failed; safe escalation"))  # noqa: EM101


# ------------------------------------------------------------------- record / replay (no key)
@dataclass
class RecordingProvider:
    inner: Provider
    cassette: Path
    name: str = "recording"

    def complete(self, system, messages, **kw) -> LLMResponse:
        resp = self.inner.complete(system, messages, **kw)
        self.cassette = Path(self.cassette)
        self.cassette.parent.mkdir(parents=True, exist_ok=True)
        with self.cassette.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"text": redact_secrets(resp.text), "model": resp.model,
                                 "prompt_tokens": resp.prompt_tokens,
                                 "output_tokens": resp.output_tokens}) + "\n")
        return resp


class ReplayProvider:
    """Serves responses from a cassette in order, without a live API key or network."""

    name = "replay"

    def __init__(self, cassette: str | Path) -> None:
        self._items = [json.loads(l) for l in Path(cassette).read_text(encoding="utf-8").splitlines()
                       if l.strip()]
        self._i = 0

    def complete(self, system, messages, **kw) -> LLMResponse:
        if self._i >= len(self._items):
            raise ReplayCassetteExhausted(
                "Replay cassette exhausted: this run needs a live model (set GEMINI_API_KEY).")
        item = self._items[self._i]
        self._i += 1
        return LLMResponse(item["text"], f"replay:{item.get('model', '?')}",
                           item.get("prompt_tokens", 0), item.get("output_tokens", 0), 0.0, 1,
                           provider="replay")


# ----------------------------------------------------------------------- budget + audited client
@dataclass
class TokenBudget:
    max_tokens: int
    used: int = 0

    def charge(self, resp: LLMResponse) -> None:
        self.used += resp.prompt_tokens + resp.output_tokens
        if self.used > self.max_tokens:
            raise BudgetExceeded(f"token budget exceeded: {self.used} > {self.max_tokens}")


@dataclass
class LLMClient:
    """What the agent loop uses: kill-switch check, budget, and an audit entry per call."""

    provider: Provider
    budget: TokenBudget
    audit: AuditLog | None = None
    kill: KillSwitch | None = None
    calls: int = 0
    retry_sleep: Callable[[float], None] = time.sleep
    http_503_retry_delay_s: float = 0.25

    def _audit_response_error(self, exc: LLMResponseError, duration_s: float) -> None:
        if self.audit is None:
            return
        raw = exc.diagnostics
        # Only scalar response metadata is allowed here; never copy prompts, headers, or bodies.
        details = {
            "model": redact_secrets(str(raw.get("model") or "")[:120]),
            "finish_reason": redact_secrets(str(raw.get("finish_reason") or "")[:120]) or None,
            "finish_message": (redact_secrets(str(raw["finish_message"])[:500])
                               if raw.get("finish_message") is not None else None),
            "block_reason": (redact_secrets(str(raw["block_reason"])[:120])
                             if raw.get("block_reason") is not None else None),
            "candidate_count": max(0, int(raw.get("candidate_count", 0))),
            "candidate_content_exists": bool(raw.get("candidate_content_exists")),
            "parts_exist": bool(raw.get("parts_exist")),
            "usable_text_exists": bool(raw.get("usable_text_exists")),
            "duration_s": round(duration_s, 3),
            "request_count": self.calls,
        }
        self.audit.record("llm_response_error", provider=self.provider.name, **details)

    def _audit_malformed_retry(self, outcome: str, duration_s: float, **details) -> None:
        if self.audit is not None:
            self.audit.record("llm_malformed_retry", provider=self.provider.name,
                              retry_outcome=outcome, retry_duration_s=round(duration_s, 3),
                              request_count=self.calls, **details)

    def complete(self, system: str, messages: Sequence[Message], **kw) -> LLMResponse:
        if self.kill is not None:
            self.kill.check()
        retry_503_used = False
        # Avoid retry amplification: when a LLMRouter is the provider it already performs
        # bounded cross-provider fallback and preserves per-provider retry, so LLMClient
        # must NOT also retry the same provider on top. Single-provider mode is unchanged.
        router_mode = isinstance(self.provider, LLMRouter)
        response_format_mode = kw.get("response_format_mode", getattr(self.provider, "response_format_mode", "json_object"))

        def invoke() -> LLMResponse:
            nonlocal retry_503_used
            self.calls += 1
            call_kw = {k: v for k, v in kw.items() if k != "response_format_mode"}
            if hasattr(self.provider, "response_format_mode"):
                self.provider.response_format_mode = response_format_mode
            try:
                return self.provider.complete(system, messages, **call_kw)
            except LLMHTTPError as exc:
                duration = round(exc.duration_s, 3)
                if self.audit is not None:
                    self.audit.record("llm_http_error", provider=self.provider.name,
                                       status=exc.status, model=exc.model, duration_s=duration,
                                       request_count=self.calls,
                                       response_format_mode=response_format_mode,
                                       error=redact_secrets(exc.safe_message))
                if exc.status != 503 or retry_503_used or router_mode:
                    raise
                retry_503_used = True
                delay = min(0.5, max(0.0, self.http_503_retry_delay_s))
                try:
                    if self.kill is not None:
                        self.kill.check()
                    self.retry_sleep(delay)
                    if self.kill is not None:
                        self.kill.check()
                except KillSwitchTriggered:
                    if self.audit is not None:
                        self.audit.record("llm_503_retry", provider=self.provider.name,
                                          retry_outcome="cancelled", retry_duration_s=0.0,
                                          request_count=self.calls)
                    raise
                retry_started = time.monotonic()
                try:
                    self.calls += 1
                    response = self.provider.complete(system, messages, **kw)
                except Exception as retry_error:
                    retry_duration = round(time.monotonic() - retry_started, 3)
                    if isinstance(retry_error, LLMTimeout) and self.audit is not None:
                        self.audit.record("llm_timeout", provider=self.provider.name,
                                          duration_s=retry_duration, request_count=self.calls,
                                          error=redact_secrets(str(retry_error)))
                    if isinstance(retry_error, LLMHTTPError) and self.audit is not None:
                        self.audit.record("llm_http_error", provider=self.provider.name,
                                          status=retry_error.status, model=retry_error.model,
                                          duration_s=retry_error.duration_s,
                                          request_count=self.calls,
                                          error=redact_secrets(retry_error.safe_message))
                    if self.audit is not None:
                        self.audit.record("llm_503_retry", provider=self.provider.name,
                                          retry_outcome="failed", retry_duration_s=retry_duration,
                                          request_count=self.calls,
                                          failure_kind=type(retry_error).__name__)
                    raise
                if self.audit is not None:
                    self.audit.record("llm_503_retry", provider=self.provider.name,
                                      retry_outcome="succeeded",
                                      retry_duration_s=round(time.monotonic() - retry_started, 3),
                                      request_count=self.calls)
                return response
            except LLMError as exc:
                details = getattr(exc, "openai_http_diagnostics", None)
                if isinstance(details, dict) and self.audit is not None:
                    self.audit.record(
                        "llm_http_error",
                        provider=self.provider.name,
                        status=details.get("status"),
                        model=details.get("model"),
                        duration_s=details.get("duration_s"),
                        request_count=self.calls,
                        attempt_count=details.get("attempt_count"),
                        body_status=details.get("body_status"),
                        failed_generation_present=details.get("failed_generation_present"),
                        error_message=details.get("error_message"),
                        failed_generation_excerpt=details.get("failed_generation_excerpt"),
                        response_format_mode=response_format_mode,
                        schema_version=NIGHTSHIFT_ACTION_SCHEMA_VERSION,
                        error=redact_secrets(str(exc)),
                    )
                raise

        started = time.monotonic()
        try:
            resp = invoke()
        except LLMResponseError as exc:
            duration = time.monotonic() - started
            self._audit_response_error(exc, duration)
            if exc.diagnostics.get("finish_reason") != "MALFORMED_RESPONSE" or router_mode:
                raise
            if self.kill is not None:
                try:
                    self.kill.check()
                except KillSwitchTriggered as stop:
                    self._audit_malformed_retry("cancelled", 0.0,
                                                error=redact_secrets(str(stop)))
                    raise

            # Same provider, prompt, messages, and options; this is the sole malformed-response retry.
            retry_started = time.monotonic()
            try:
                resp = invoke()
            except LLMResponseError as retry_error:
                retry_duration = time.monotonic() - retry_started
                self._audit_response_error(retry_error, retry_duration)
                self._audit_malformed_retry(
                    "failed", retry_duration,
                    failure_kind="malformed_response",
                    finish_reason=retry_error.diagnostics.get("finish_reason"),
                )
                raise
            except LLMTimeout as retry_error:
                retry_duration = time.monotonic() - retry_started
                if self.audit is not None:
                    self.audit.record("llm_timeout", provider=self.provider.name,
                                      duration_s=round(retry_duration, 3),
                                      request_count=self.calls,
                                      error=redact_secrets(str(retry_error)))
                self._audit_malformed_retry(
                    "failed", retry_duration, failure_kind="timeout",
                    error=redact_secrets(str(retry_error)),
                )
                raise
            except Exception as retry_error:
                retry_duration = time.monotonic() - retry_started
                self._audit_malformed_retry(
                    "failed", retry_duration,
                    failure_kind=type(retry_error).__name__,
                    error=redact_secrets(str(retry_error)),
                )
                raise
            duration = time.monotonic() - retry_started
            self._audit_malformed_retry("succeeded", duration, model=resp.model)
        except LLMTimeout as exc:
            duration = round(time.monotonic() - started, 3)
            if self.audit is not None:
                self.audit.record("llm_timeout", provider=self.provider.name,
                                  duration_s=duration, request_count=self.calls,
                                  error=redact_secrets(str(exc)))
            raise
        duration = round(time.monotonic() - started, 3)
        if self.audit is not None:
            self.audit.record("llm", provider=(resp.provider or self.provider.name), model=resp.model,
                               prompt_tokens=resp.prompt_tokens, output_tokens=resp.output_tokens,
                               latency_s=round(resp.latency_s, 3), duration_s=duration,
                               attempts=resp.attempts, request_count=self.calls,
                               response_format_mode=response_format_mode,
                               schema_version=NIGHTSHIFT_ACTION_SCHEMA_VERSION,
                               response=resp.text[:4000])
        self.budget.charge(resp)
        return resp
