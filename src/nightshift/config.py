"""Settings from environment / .env (stdlib only; the key is never logged or committed)."""

from __future__ import annotations

import os
import math
from dataclasses import dataclass
from pathlib import Path

from .audit import redact_secrets
from .llm import (FallbackPolicy, GeminiProvider, LLMConfigError, LLMRouter, OpenAICompatProvider,
                  Provider, ProviderCapabilities, ProviderRoute, ReplayProvider, Transport,
                  urllib_transport)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACKS = "gemini-3.5-flash"
GROQ_DEFAULT_MODEL = "openai/gpt-oss-120b"
GROQ_DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
OPENROUTER_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
# No hardcoded/free OpenRouter model: OPENROUTER_MODEL is required (see build_provider/build_router).
OPENROUTER_MODEL_ENV = "OPENROUTER_MODEL"


def load_dotenv(path: str | Path = ".env", override: bool = False) -> bool:
    p = Path(path)
    if not p.exists():
        return False
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.split(" #", 1)[0].strip().strip('"').strip("'")
        if key and (override or key not in os.environ):
            os.environ[key] = value
    return True


@dataclass(frozen=True)
class Settings:
    provider: str = "gemini"
    model: str = DEFAULT_MODEL
    fallback_models: tuple[str, ...] = ()
    api_key: str = ""
    base_url: str = ""
    cassette: str = "traces/llm-cassette.jsonl"
    max_steps: int = 20
    max_tokens: int = 200_000
    request_timeout_s: float = 30.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.request_timeout_s) or self.request_timeout_s <= 0:
            raise LLMConfigError("LLM_REQUEST_TIMEOUT_S must be a positive finite number")

    @classmethod
    def from_env(cls) -> "Settings":
        e = os.environ
        provider = e.get("LLM_PROVIDER", "gemini").lower()
        fb = e.get("LLM_FALLBACK_MODELS", DEFAULT_FALLBACKS)
        if provider == "groq":
            api_key = e.get("GROQ_API_KEY", "")
            default_model = GROQ_DEFAULT_MODEL
            default_base_url = GROQ_DEFAULT_BASE_URL
        elif provider == "openrouter":
            api_key = e.get("OPENROUTER_API_KEY", "")
            default_model = e.get(OPENROUTER_MODEL_ENV, "")
            default_base_url = OPENROUTER_DEFAULT_BASE_URL
        else:
            api_key = e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY") or e.get("LLM_API_KEY", "")
            default_model = DEFAULT_MODEL
            default_base_url = ""
        if provider == "openrouter":
            model = e.get(OPENROUTER_MODEL_ENV) or e.get("LLM_MODEL", default_model)
        else:
            model = e.get("LLM_MODEL", default_model)
        return cls(
            provider=provider,
            model=model,
            fallback_models=tuple(m.strip() for m in fb.split(",") if m.strip()),
            api_key=api_key,
            base_url=e.get("LLM_BASE_URL", default_base_url),
            cassette=e.get("LLM_CASSETTE", "traces/llm-cassette.jsonl"),
            max_steps=int(e.get("MAX_STEPS", "20")),
            max_tokens=int(e.get("MAX_TOKENS", "200000")),
            request_timeout_s=float(e.get("LLM_REQUEST_TIMEOUT_S", "30")),
        )


def build_provider(s: Settings, transport: Transport = urllib_transport, kill=None) -> Provider:
    if s.provider == "gemini":
        models = [s.model] + [m for m in s.fallback_models if m != s.model]
        return GeminiProvider(api_key=s.api_key, models=models, transport=transport, kill=kill,
                              timeout_s=s.request_timeout_s)
    if s.provider in ("openai", "ollama", "openai-compatible"):
        base = s.base_url or "http://localhost:11434/v1"
        return OpenAICompatProvider(base_url=base, model=s.model, api_key=s.api_key,
                                    transport=transport, kill=kill, timeout_s=s.request_timeout_s)
    if s.provider == "groq":
        if not s.api_key:
            raise LLMConfigError("GROQ_API_KEY is required when LLM_PROVIDER=groq.")
        base = s.base_url or GROQ_DEFAULT_BASE_URL
        return OpenAICompatProvider(base_url=base, model=s.model, api_key=s.api_key,
                                    transport=transport, kill=kill, timeout_s=s.request_timeout_s,
                                    name="groq")
    if s.provider == "openrouter":
        if not s.api_key:
            raise LLMConfigError("OPENROUTER_API_KEY is required when LLM_PROVIDER=openrouter.")
        if not s.model:
            raise LLMConfigError(
                f"{OPENROUTER_MODEL_ENV} is required when LLM_PROVIDER=openrouter; "
                "no model is hardcoded. Set it to an explicit OpenRouter model id.")
        base = s.base_url or OPENROUTER_DEFAULT_BASE_URL
        return OpenAICompatProvider(base_url=base, model=s.model, api_key=s.api_key,
                                    transport=transport, kill=kill, timeout_s=s.request_timeout_s,
                                    name="openrouter", extra_headers=_openrouter_attribution())
    if s.provider == "replay":
        return ReplayProvider(s.cassette)
    raise LLMConfigError(f"Unknown LLM_PROVIDER {s.provider!r} (use gemini | groq | openrouter | ollama | replay)")


def _openrouter_attribution(env: dict | None = None) -> dict[str, str]:
    """Optional OpenRouter attribution headers; never required; never secrets."""
    e = env if env is not None else os.environ
    headers: dict[str, str] = {}
    referer = e.get("OPENROUTER_HTTP_REFERER")
    title = e.get("OPENROUTER_X_TITLE")
    if referer:
        headers["HTTP-Referer"] = referer
    if title:
        headers["X-Title"] = title
    return headers


def _truthy(v: str | None) -> bool:
    return (v or "").strip().lower() in ("1", "true", "yes", "on")


def router_enabled(env: dict | None = None) -> bool:
    """Router mode is OPT-IN. Default off -> existing single-provider behavior."""
    e = env if env is not None else os.environ
    return _truthy(e.get("LLM_ROUTER_ENABLED", "")) or e.get("LLM_ROUTER", "").strip().lower() in ("1", "true", "yes", "on")


def build_router(settings: Settings, *, kill=None, audit=None, transport: Transport = urllib_transport,
                 env: dict | None = None, router_providers=None) -> LLMRouter:
    """Build an LLMRouter (Gemini -> Groq -> OpenRouter) for explicitly enabled router mode.

    Single-provider `LLM_PROVIDER` mode is untouched. Provider-specific credentials are read
    from env WITHOUT printing/logging values; provider + model IDs are configurable; incomplete
    fallback routes are skipped with a secret-free warning; nothing is silently downgraded;
    `json_object` remains default. `LLM_FALLBACK_MODELS` (Gemini model fallback) is preserved.
    No Cloudflare / multi-agent.
    """
    e = env if env is not None else os.environ
    names = router_providers or [n.strip() for n in
                                 e.get("LLM_ROUTER_PROVIDERS", "gemini,groq,openrouter").split(",") if n.strip()]
    routes: list[ProviderRoute] = []
    warnings: list[str] = []

    def _sub(name: str, model: str, key: str, base: str, fallbacks: tuple = ()) -> Settings:
        return Settings(provider=name, model=model, fallback_models=fallbacks, api_key=key,
                        base_url=base, request_timeout_s=settings.request_timeout_s,
                        max_steps=settings.max_steps, max_tokens=settings.max_tokens,
                        cassette=settings.cassette)

    for index, name in enumerate(names):
        name = name.lower()
        try:
            if name == "gemini":
                key = e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY") or e.get("LLM_API_KEY", "")
                if not key:
                    raise LLMConfigError("GEMINI_API_KEY is required for the gemini router route.")
                model = e.get("GEMINI_MODEL") or e.get("LLM_MODEL") or DEFAULT_MODEL
                fb = tuple(m.strip() for m in e.get("LLM_FALLBACK_MODELS", DEFAULT_FALLBACKS).split(",") if m.strip())
                provider = build_provider(_sub("gemini", model, key, e.get("LLM_BASE_URL", "") or "", fb),
                                          transport=transport, kill=kill)
                caps = ProviderCapabilities(supports_json_object=True, supports_json_schema=False)
                model_id = model
            elif name == "groq":
                key = e.get("GROQ_API_KEY", "")
                model = e.get("GROQ_MODEL") or GROQ_DEFAULT_MODEL
                base = e.get("GROQ_BASE_URL") or GROQ_DEFAULT_BASE_URL
                provider = build_provider(_sub("groq", model, key, base), transport=transport, kill=kill)
                caps = ProviderCapabilities(supports_json_object=True, supports_json_schema=False)  # evt-013: not claimed
                model_id = model
            elif name == "openrouter":
                key = e.get("OPENROUTER_API_KEY", "")
                model = e.get(OPENROUTER_MODEL_ENV, "")
                if not model:
                    raise LLMConfigError(
                        f"{OPENROUTER_MODEL_ENV} is required for the openrouter router route; no model is hardcoded.")
                base = e.get("OPENROUTER_BASE_URL") or OPENROUTER_DEFAULT_BASE_URL
                provider = build_provider(_sub("openrouter", model, key, base), transport=transport, kill=kill)
                provider.extra_headers = _openrouter_attribution(e)   # optional; never secrets
                caps = ProviderCapabilities(
                    supports_json_object=True,
                    supports_json_schema=_truthy(e.get("OPENROUTER_SUPPORTS_JSON_SCHEMA", "")),
                )
                model_id = model
            else:
                raise LLMConfigError(f"unknown router provider {name!r} (Phase 1: gemini, groq, openrouter)")
        except LLMConfigError as exc:
            warnings.append(f"{name}: {redact_secrets(str(exc))}")   # secret-free; route skipped
            continue

        routes.append(ProviderRoute(provider=provider, provider_name=name, model=model_id,
                                    priority=index, capabilities=caps, enabled=True))

    if not routes:
        raise LLMConfigError(
            "router mode enabled but no provider routes are configured; set credentials for at least one of "
            "gemini/groq/openrouter (and OPENROUTER_MODEL for openrouter). Safe escalation; no live fallback.")

    return LLMRouter(routes=routes, policy=FallbackPolicy(), audit=audit, kill=kill,
                     response_format_mode="json_object", config_warnings=warnings)

