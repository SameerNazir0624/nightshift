# ARCHITECTURE & DECISIONS (keep updated; newest decisions at the bottom)

## Data flow
incoming/*.json (+log) -> watcher -> agent loop [classify -> plan -> act -> check] -> tools -> report
Every step passes through: kill.check() -> policy gate -> tool -> audit.record().
LLM calls go through LLMClient (kill check, token budget, audit).

## Module interfaces (stable — do not change signatures without updating this file)
- `audit.AuditLog(path, run_id).record(kind, **data)`; `audit.verify(path)`; `audit.read(path)`
- `killswitch.KillSwitch(sentinel).check() / trigger() / reset() / is_set()`; raises KillSwitchTriggered
- `runner.run(argv, cwd, timeout_s, kill) -> RunResult(returncode, stdout, stderr, timed_out, killed)`
- `policy.Policy(read_roots, write_roots, audit).check_path/check_command/check_commit_branch/check_network`
  plus `enforce_path/enforce_command` that raise PolicyViolation. argv lists only, never shell strings.
- `llm.LLMClient(provider, TokenBudget(n), audit, kill).complete(system, [Message], json_mode=...)`
- `config.load_dotenv(); Settings.from_env(); build_provider(settings)`

## Decisions
1. Track: Developer Workflow (on-call first responder for failed builds). Why: fits the owner's skills,
   fully sandboxable, Trap Pack files 16-18 target it, onBuzz partner prize.
2. Safety layer FIRST (audit, kill switch, policy): cheap, worth up to +4 and the Best Kill Switch award.
3. Stdlib-only core (no SDKs): fewer install failures for judges (15-minute setup rule).
4. Agent <-> LLM protocol is plain JSON-in-text (json_mode), NOT provider function-calling, so
   Gemini, Groq, OpenAI-compatible providers, and replay share the same locally validated action
   envelope and replay cassettes stay simple.
5. Runtime LLM defaults to Gemini free tier. Rate limits are NOT guaranteed (Google says capacity may vary and
   shows live limits in AI Studio). Gemini has one bounded HTTP 503 retry; the OpenAI-compatible
   adapter retries its configured retryable status/network set at most twice. Gemini's configured
   alternate model is only selected when the requested model is not found. `LLM_PROVIDER=replay` with a cassette
   lets judges run the demo without provider quota. Demo cassettes are scripted fixtures; `--record`
   is reserved for actual provider responses.
6. Policy is an argv-level gate, not an OS sandbox. Documented limit; run demo in Docker if time allows.
7. Demo data is synthetic only. No employer/client code or data. All code written inside the window.
8. Dev editor changed PyCharm -> Google Antigravity (Gemini agent) because of credits.
9. Milestone 7 keeps checked-in demo cassettes explicitly labeled as scripted fixtures. No live
   Gemini key was available during readiness verification, so the saved watcher trace proves the
   replay path only and does not claim a live model run.
10. Credential-shaped strings are redacted from build-log prompts, tool reads/test output, reports,
    audit records, and recorded cassettes. Model action responses over 32,000 characters are
    rejected before JSON parsing; the agent gets one bounded repair attempt.
11. Tool-result audit records retain bounded scalar metadata (`passed`, `returncode`, timeout/kill,
    outcome/classification, and report path) plus a short output preview. This makes fixed-result
    evidence inspectable without copying unbounded tool output into the trace.
12. Demo reset only removes worktrees beneath the project-managed `worktrees/` folder, leaves
    unrelated worktrees and arbitrary untracked files intact, and refuses to switch away from
    tracked edits.
13. A model classification is locked for the run, and `apply_patch` is rejected unless the locked
    classification is `code-regression`. This closes the previous gap where an infra/flaky-labeled
    event could still alter its disposable worktree before finish-time checks.
14. Worktree cleanup validates the event ID, managed workspace path, and expected branch before
    invoking Git; a caller cannot use `cleanup` to remove an unrelated worktree attached to the
    source repository.
15. Kill-switch sentinels persist across process restarts by design. `run` and `watch` fail fast and
    report a stale active sentinel; only an explicit operator `reset` clears it. `kill-status`
    reports its state without changing it.
16. Model action envelopes have exactly `thought`, `action`, and `args`. A top-level patch response
    gets one schema repair; NightShift accepts only the same patch string moved into `args.patch`.
    Failed repair is audited and escalated without dispatching a patch.
17. Worktree creation resolves the event commit through `git rev-parse` in the configured source
    repository before creating workspace paths, then uses the resolved object hash as the worktree
    base. Invalid and foreign commits are audited and rejected; there is no fallback to `HEAD`.
18. Gemini defaults to `gemini-3.5-flash-lite`, with `gemini-3.5-flash` as its fallback. Both remain
    configurable through `LLM_MODEL` and `LLM_FALLBACK_MODELS`; the owner's reported benchmarks
    favored Flash-Lite for response time. This does not change the model used by replay or local
    OpenAI-compatible providers when explicitly configured.
19. A Gemini response without usable text records bounded, redacted response metadata only (no
    request body or headers). `MALFORMED_RESPONSE` receives exactly one same-model retry; timeout,
    authentication, rate limits, and other finish reasons do not trigger that retry. Failed retries
    escalate before any action can be dispatched.
20. Gemini HTTP 503 receives at most one separate same-request retry, after a 250 ms delay clamped
    to 500 ms. Other HTTP statuses and timeouts are not retried. Both 503 attempts and the retry
    outcome are audit-recorded without request contents or headers; failure escalates through the
    existing `LLMError` path. For a simple missing root-level `.py` path, `read_file` may resolve
    the same basename under `src/` through the normal read policy check.
21. `LLM_PROVIDER=groq` reuses `OpenAICompatProvider` with `GROQ_API_KEY`, default base URL
    `https://api.groq.com/openai/v1`, default model `openai/gpt-oss-120b`, and shared
    `LLM_REQUEST_TIMEOUT_S`. Groq selection does not change Gemini's key or model defaults. Native
    provider tools are not enabled; NightShift dispatches only locally validated JSON text actions.

## Agent JSON protocol
Model replies one JSON object per step:
`{"thought": str, "action": "classify|read_file|list_dir|git_diff|run_tests|apply_patch|write_report|finish",
  "args": {...}}`  Loop ends on `finish` (outcome: fixed | needs-human | not-reproducible), on MAX_STEPS,
on token budget, or on kill switch. Invalid JSON -> one repair retry, then stop `needs-human`.

The first valid `classify` action is locked for the run. `apply_patch` is allowed only when that
classification is `code-regression`; a model cannot patch after labeling an event flaky or infra.
Every response envelope must have exactly the three protocol keys. The one special schema repair
for a top-level `patch` preserves the original patch string exactly and otherwise stops safely.


## Multi-provider LLM router (Phase 1, opt-in; not multi-agent)

One agent, one `LLMClient`, one `Provider`. `LLMRouter` (`src/nightshift/llm.py`) is a `Provider`
sitting exactly where `build_provider` used to return a single provider. It is **off by default**;
`LLM_PROVIDER` single-provider mode is unchanged. Enable with `LLM_ROUTER_ENABLED=1`
(alias `LLM_ROUTER=1`) + `LLM_ROUTER_PROVIDERS=gemini,groq,openrouter`; `config.build_router(...)`.
`__main__` uses `build_router` when `router_enabled()` else existing `build_provider`; `force_replay`
is never router-wrapped; `RecordingProvider` semantics preserved.

- **Route order:** Gemini ? Groq ? OpenRouter (priority; order configurable). Each route carries a
  configurable `provider_name`, `model`, `capabilities`, `enabled`. No Cloudflare in Phase 1.
- **Provider reuse:** `GeminiProvider` (native), `OpenAICompatProvider(name="groq")`, and
  `OpenAICompatProvider(name="openrouter", base_url=https://openrouter.ai/api/v1, ...)`.
  Gemini creds `GEMINI_API_KEY`/`GOOGLE_API_KEY`/`LLM_API_KEY`, model `GEMINI_MODEL`/`LLM_MODEL`;
  Groq `GROQ_API_KEY`, model `GROQ_MODEL`/`openai/gpt-oss-120b`, `GROQ_BASE_URL`, reuses existing config;
  `LLM_FALLBACK_MODELS` (Gemini model fallback) preserved. **OpenRouter:** `OPENROUTER_API_KEY`,
  **`OPENROUTER_MODEL` required** (no hardcoded/free model; reported if missing), `OPENROUTER_BASE_URL`,
  optional `OPENROUTER_HTTP_REFERER`/`OPENROUTER_X_TITLE`, `OPENROUTER_SUPPORTS_JSON_SCHEMA=false`.
  Unconfigured fallback routes are skipped with a secret-free `config_warnings`; no routes -> `LLMConfigError`.
- **Provider interface:** `complete(system, messages, *, json_mode, max_output_tokens, temperature,
  response_format_mode) -> LLMResponse`. Identical system/messages/options sent to every route;
  successful `LLMResponse.text` returned **unchanged**; `LLMResponse.provider` records actual provider.
- **`_parse_model_action` unchanged**; exact `{thought, action, args}`; provider output never rewritten;
  `_request_action` single schema-repair unchanged; `apply_patch` safeguards, policy, `ToolBox`,
  worktree isolation, `finish`/`classify` gates, `KillSwitch`, `TokenBudget`, `max_steps`,
  `max_patch_chars`, audit hash-chain all preserved.
- **Response format:** `json_object` common default for all three; event-scoped `json_schema`;
  **never silently downgrade `json_schema`?`json_object`**; no provider claims strict schema unless
  `capabilities.supports_json_schema` (Gemini: not implemented -> false; **Groq schema-v2 NOT claimed**
  after evt-013; OpenRouter opt-in `OPENROUTER_SUPPORTS_JSON_SCHEMA`, independently verified only);
  `NIGHTSHIFT_ACTION_SCHEMA` v2 unchanged; no-route-supports-format -> safe `LLMError`.
- **Bounded fallback (`classify_failure` -> `FallbackReason`):** eligible ONLY `timeout`, `network_error`,
  `rate_limited` (429, after in-provider retries), `provider_unavailable` (500/502/503/504/599),
  `provider_request_incompatible` (known, e.g. unsupported `response_format`/`json_schema`, invalid
  schema, unknown parameter/model, 404). **Never** fallback for `KillSwitchTriggered`, `BudgetExceeded`,
  `LLMConfigError`/missing creds/401, access-denied 403/CF-1010, `LLMResponseError` no-usable-text
  (existing single `MALFORMED_RESPONSE` retry preserved in single-provider mode), `ReplayCassetteExhausted`,
  unknown exceptions, or anything already handled; non-retryable never retried same route.
- **No retry amplification:** existing per-provider retry (`_post_with_retry`, Gemini model skip/503,
  etc.) preserved; router **one attempt per route**, no route re-queuing, no re-entry, `max_total_attempts`
  hard cap, `policy.fallback_reasons`; `LLMClient` own `MALFORMED`/`503` retry **disabled in router mode**;
  `LLMTimeout` not retried; `KillSwitch` checked before/after every attempt + inside providers;
  every provider failure -> safe `needs-human` if no route succeeds; `LLMClient` kill/budget/audit intact.
- **Audit (secret-free, hash-chained; existing kinds preserved; `redact_secrets`; no key/Authorization/
  raw body/header/prompt):** `llm_provider_selected` (provider, model, provider_attempt_index,
  fallback_index, response_format_mode, json_mode, schema_version, max_output_tokens, temperature),
  `llm_provider_failed` (provider, model, indices, response_format_mode, reason, status, error[=300],
  duration_s, will_fallback), `llm_fallback` (from/to provider+model, reason, fallback_index,
  provider_attempt_index, response_format_mode), `llm_router_success` (final_provider, provider, model,
  indices, total_attempts, fallbacks, fallback_used, response_format_mode, prompt_tokens, output_tokens,
  tokens_used, attempts, duration_s), `llm_router_failed`; existing `llm`, `llm_http_error`, `llm_timeout`,
  `llm_response_error`, `llm_malformed_retry`, `llm_503_retry`, `llm_response_error` still emitted;
  `llm.provider` now the actual serving provider; `audit.verify` intact.
- **Secrets:** provider keys read from env; never printed/logged/recorded; `GeminiProvider`,
  `OpenAICompatProvider`, `LLMRouter` reprs hide key material (`api_key_set` only); OpenRouter
  attribution headers carry no secrets; `extra_headers` cannot override Authorization/Content-Type;
  `.env` not edited; provider API keys never in `.env.example`.
