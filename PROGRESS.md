# NightShift progress

## Bounded OpenAI-compatible HTTP error diagnostics (2026-11-29)

OpenAI-compatible HTTP errors now expose only bounded metadata: status, provider request-attempt
count, response parse status, sanitized error message, whether `failed_generation` was present, and
an optional redacted excerpt capped at 240 characters. Structured error bodies over 64 KiB are not
parsed; malformed, unstructured, and oversized bodies produce generic diagnostics. No raw response
body, request prompt, or request header is retained. HTTP 400 remains non-retryable, and existing
HTTP retry statuses and Gemini behavior are unchanged. Diagnostic metadata is audit-only and does
not participate in agent action parsing or evidence-gate decisions.

Focused LLM suite: `44 passed in 0.59s`. Complete suite: `190 passed, 2 skipped in 63.01s` on
Windows Python 3.12.6. Tests used mocked transports; no live API request or NightShift event was
run. `.env`, `.kill`, and prior event artifacts were not modified.

Changed `src/nightshift/llm.py`, `src/nightshift/audit.py`, and `tests/test_llm.py`.

## Code-regression needs-human evidence gate (2026-11-29)

For code-regression events, `finish(needs-human)` now requires at least one `list_dir` or
`read_file` dispatch to return a tool result that was neither policy-denied nor killed. This
evidence state is updated only from the returned `ToolResult`; model reasoning text does not count.
Path policy failures now carry structured `policy_denied` result metadata. The gate rejection is
audited and returned to the model; each rejected finish consumes the existing step/token budget.
If escalation follows an inspection, the final summary/report records the action/path and result
status. If no inspection completes, the fallback report records that limitation. Other
classifications and fixed-outcome checks are unchanged.

Focused agent/tools tests: `47 passed, 1 skipped`. Full suite: `186 passed, 2 skipped in 62.18s`
on Windows Python 3.12.6. The evt-009 response sequence was replayed from a temporary cassette;
replay exhaustion ended needs-human and did not produce a fixed result. No live API calls or evt-009
rerun were made. Existing evt-009 artifacts, `.env`, `.kill`, branches, and worktrees were untouched.


## Offline Groq agent protocol coverage (2026-11-29)

Added fake Groq GPT-OSS-shaped Chat Completions fixtures and fake transport tests through the
existing OpenAI-compatible provider and agent parser. Coverage includes valid action envelopes,
nested patches, top-level patch schema rejection and one bounded preservation repair, malformed JSON
repair limits, repository read action selection, invalid action rejection without dispatch, read
path policy enforcement, patch path validation before application, and Groq-shaped secret redaction.
The fixtures exercise the adapter/protocol, not real model behavior.

Focused `tests/test_agent.py tests/test_llm.py`: `69 passed in 21.62s`. Full suite: `182 passed,
2 skipped in 57.31s` on Windows Python 3.12.6. Tests used fake responses/transport; no live API or
NightShift event was run. `.env`, `.env.example`, `.kill`, existing traces, reports, cassettes,
branches, and worktrees were left unchanged.


## Groq HTTP 403 compatibility (2026-11-29)

OpenAI-compatible provider requests now set the explicit, non-browser User-Agent
`NightShift/1.0 (Python; OpenAI-compatible API client)`. Gemini request headers are unchanged.
Compatible-provider HTTP 403 errors no longer all claim a rejected key: identifiable Cloudflare
1010 responses report an access denial, 401 reports authentication rejection, and other 403s report
provider access denial with sanitized diagnostics. TLS verification, timeout, retries, parsing,
and kill-switch behavior are unchanged.

Focused LLM tests: `40 passed in 0.33s`. Full suite: `174 passed, 2 skipped in 47.08s` on Windows
Python 3.12.6. Tests used fake responses; no live request or NightShift event was run.


## Groq provider support (2026-11-29)

Added `LLM_PROVIDER=groq` using the existing `OpenAICompatProvider`, with provider-specific
`GROQ_API_KEY` selection, Groq's OpenAI-compatible base URL, the `openai/gpt-oss-120b` default,
explicit model/base URL overrides, and the shared 30-second default timeout. Gemini settings and
key resolution remain unchanged. Groq-key-shaped strings are redacted, and compatible-provider
HTTP error diagnostics redact credential-shaped values before exposing the error.

Offline coverage uses fake credentials and fake transports only. No live Groq/Gemini request or
NightShift event was run. Groq behavior is not live-verified; provider quotas, response behavior,
and exact patch-envelope adherence still require a controlled live check after operator approval.

Focused tests: `44 passed in 2.64s` (LLM suite and agent action-envelope cases). Full suite:
`173 passed, 2 skipped in 49.75s` on Windows Python 3.12.6. Existing Gemini provider tests passed.


## Agent efficiency and Gemini 503 resilience (2026-11-29)

Repository exploration now explicitly uses test/import evidence, batches relevant reads, discourages
repeated listings, and resolves a missing simple root-level Python module to its same-name `src/`
file only after the original path fails and the fallback passes normal read policy checks. The
system prompt includes the exact `thought` / `action` / `args` patch envelope; the existing one
schema-repair attempt and strict parser are unchanged.

Gemini HTTP 503 now gets at most one retry of the same request after 250 ms, clamped to 500 ms.
No other HTTP error, authentication error, timeout, or network error is retried. Both 503 attempts,
request counts, timing, and retry outcome are audited without request contents or headers. Retry
failure or kill-switch cancellation remains a safe escalation; the configured 30-second per-request
timeout is unchanged.

Focused tests: `65 passed, 1 skipped` for agent/LLM/tools, followed by `31 passed` for the final LLM
retry and timeout-audit coverage. Final full suite: `165 passed, 2 skipped in 48.70s` on Windows
Python 3.12.6. No live Gemini request or NightShift event was run. `.env`, `.kill`, traces, reports,
fixtures, branches, and existing worktrees were left unchanged.

Changed files: `src/nightshift/agent.py`, `src/nightshift/tools.py`, `src/nightshift/llm.py`,
`tests/test_agent.py`, `tests/test_tools.py`, `tests/test_llm.py`, `README.md`,
`docs/ARCHITECTURE.md`, and `PROGRESS.md`.

## Gemini malformed-response resilience (2026-11-29)

`GeminiProvider` now raises a typed no-text response error with bounded metadata: model, finish
reason/message, candidate count, content/parts presence, usable-text status, and duration. Diagnostics
do not include request bodies or headers; successful LLM audit records no longer include prompt tails.
`LLMClient` retries exactly once when the first response has `finishReason=MALFORMED_RESPONSE`,
reusing the same provider and request. It audits the original response and retry outcome and counts
both provider requests. Gemini HTTP/network errors, auth failures, rate limits, timeouts, and other
no-text finish reasons do not enter this retry path. A second malformed response remains a safe
`needs-human` escalation before any model action is dispatched. The configured 30-second request
timeout remains unchanged.

Focused tests: `47 passed in 14.62s`. Full suite: `158 passed, 2 skipped in 45.74s`; skips are the
Windows symlink tests requiring administrator privileges. No live Gemini request or evt-006 rerun was
made. `.env`, `.kill`, reports, traces, fixtures, worktrees, and branches were left unchanged.

Changed files: `src/nightshift/llm.py`, `tests/test_llm.py`, `tests/test_agent.py`, `README.md`,
`docs/ARCHITECTURE.md`, and `PROGRESS.md`.

## Default Gemini model update (2026-11-29)

Changed the unconfigured Gemini model default to `gemini-3.5-flash-lite` and the default fallback
to `gemini-3.5-flash`. An explicit `LLM_MODEL` override remains supported. Updated `.env.example`,
README setup/configuration notes, and the architecture decision log. The owner reports 27.37 s for
Flash, 1.30 s for Flash-Lite in an initial benchmark, and 0.7 s for a successful one-attempt
Flash-Lite `check-llm`; these are user-provided measurements and were not rerun here. No live event
was run and the actual `.env`, `.kill`, and existing run artifacts were not touched.

Verification: focused `tests/test_llm.py` passed (`20 passed in 0.14s`); full suite passed
(`149 passed, 2 skipped in 52.29s`). The two skips are the Windows symlink tests requiring
administrator privileges. The first full run exposed an inherited fallback environment variable in
the dotenv test; the test now clears it before asserting defaults. No live event was run.

## Performance follow-up: bounded prompt and request latency (2026-11-29)

Inspected the loop: it makes one provider request per selected action, with one additional request
only for the existing single schema-repair attempt. The preserved `evt-005-regression-live` trace
contains five Gemini responses before interruption. A full regression investigation that separately
reads test and source files is expected to take about nine calls; the optimized flow can batch those
reads in one bounded, per-path-policy-checked action (about eight calls). Counts vary with model
choices, and the schema repair can add one. Flaky and infrastructure flows are not expected to use
fewer calls from this change.

Added bounded recent-turn context with exact duplicate-observation removal; up to four allowlisted
read/list paths may be inspected in one tool action. Added `LLM_REQUEST_TIMEOUT_S` (default 30 s)
for Gemini and OpenAI-compatible providers. A timed-out request is not retried or sent to a fallback
model; it is audited and ends as `needs-human`, with a fallback report. The existing exact action
schema and one patch-repair attempt remain unchanged. Audit records now carry LLM request durations,
timeout records, tool durations, and total agent duration/request/tool counts. The supported model is
selected using `LLM_MODEL`; no model ID or credential was added to `.env`.

Changed files: `src/nightshift/agent.py`, `src/nightshift/config.py`, `src/nightshift/llm.py`,
`src/nightshift/tools.py`, `tests/test_agent.py`, `tests/test_llm.py`, `tests/test_tools.py`,
`.env.example`, `README.md`, and `PROGRESS.md`.

Focused tests: `49 passed, 1 skipped in 20.37s`. Full suite after final code changes:
`148 passed, 2 skipped in 53.33s`. Skips are Windows symlink tests requiring administrator
privileges. No live event was run. The active `.kill` sentinel, existing worktrees, branches, traces,
reports, and event fixtures were left untouched.

**NEXT:** A live latency comparison remains unmeasured. A future live run requires operator handling
of the already-active kill sentinel; do not treat this deterministic test evidence as a live Gemini
benchmark.

## Follow-up fixes: kill latch, action schema, and commit pinning (2026-11-29)

Implemented fail-fast reporting for a persistent kill sentinel, an explicit `kill-status` command,
strict action envelope validation with a patch-preserving single schema repair, and exact event commit
resolution before worktree creation. The three demo event fixtures now use `HEAD`; the separate
`evt-004-regression-live.json` keeps its original invalid `0000001` commit value for rejection testing.
The existing sentinel, live worktree, branch, audit trace, cassette, and reports were not reset or
removed.

The live attempt's audit trace records seven Gemini responses, followed by `apply_patch` dispatch with
empty args and `killed: signal 2`. No workspace patch or test call occurred; the outcome is `killed`,
and no report was generated. A second agent start in the same trace had no model call, consistent with
the persistent sentinel still being active. The response cassette remains outside the repository in
the operator's temporary directory.

### Verification status for these follow-up changes

After the user explicitly authorized execution in the approved Windows test context, the focused tests
and full suite passed. Exact commands and results:

```text
$base=Join-Path $env:TEMP ('nightshift-focused-'+[guid]::NewGuid().ToString('N')); .\.venv\Scripts\python.exe -m pytest -q tests/test_killswitch.py tests/test_cli.py tests/test_workspace.py tests/test_agent.py --basetemp $base -p no:cacheprovider
54 passed in 31.94s

$base=Join-Path $env:TEMP ('nightshift-full-'+[guid]::NewGuid().ToString('N')); .\.venv\Scripts\python.exe -m pytest -q --basetemp $base -p no:cacheprovider
142 passed, 2 skipped in 56.80s
```

The two full-suite skips are Windows symlink tests that require administrator privileges. Earlier
non-escalated attempts failed with `PermissionError: [WinError 5]` while pytest inspected basetemp;
they are superseded by the successful authorized runs above. The operator's default `.kill` sentinel
remains active and was not cleared.

**NEXT:** For another live run, inspect the active kill sentinel and clear it only with the explicit
operator reset command after confirming no run is active. Use a fresh event ID and valid immutable
commit; the preserved `evt-004-regression-live` still requests the intentionally invalid `0000001`.

## Status â€” Milestone 7 complete (local replay readiness)

The three-event workflow is demonstrable through the real `nightshift watch --once` CLI and
`EventWatcher`, using the synthetic repository and deterministic replay cassettes. Reports and the
hash-chained audit trace are saved under `reports/` and `traces/`.

### Final verification

Full suite command and exact result:

```text
.\.venv\Scripts\python.exe -m pytest -q --basetemp .pytest-tmp-release -p no:cacheprovider
130 passed, 2 skipped in 65.26s (0:01:05)
```

The two skips are Windows symlink tests that require administrator privileges. Focused worktree
cleanup regressions also passed: `2 passed in 2.60s`.

End-to-end command (replay provider, no API key):

```powershell
$env:LLM_PROVIDER='replay'
$env:LLM_CASSETTE='.milestone7/all-events-cassette.jsonl'
python -m nightshift watch --once --incoming .milestone7/ship-incoming `
  --repo .milestone7/ship-repo --log-root demo/events `
  --workspaces .milestone7/ship-worktrees --reports .milestone7/ship-reports `
  --traces .milestone7/ship-traces --processed .milestone7/ship-processed.json `
  --sentinel .milestone7/ship.kill
```

The command exited `0` and printed no stdout. The processed store and audit trace recorded:

| Event | Outcome | Classification | Test runs (return codes) | Source diff |
| --- | --- | --- | --- | --- |
| `evt-001-regression` | `fixed` | `code-regression` | fail `1`, then pass `0` after patch | Corrected formula exists only in the isolated worktree; main stayed unchanged. |
| `evt-002-flaky` | `needs-human` | `flaky` | fail `1`, then pass `0` | Empty. |
| `evt-003-infra` | `needs-human` | `infra` | fail `1` | Empty. |

Audit verification:

```text
.\.venv\Scripts\python.exe -m nightshift verify-audit traces/milestone7-watch-replay.jsonl
OK: 131 entries, chain intact
```

The audit reports five test calls with `(passed, returncode)` values `[(false, 1), (true, 0),
(false, 1), (true, 0), (false, 1)]`. One patch action was applied. The demo source repository
remained clean, the regression diff was present only on `nightshift/evt-001-regression`, and the
flaky/infra diffs were empty. A credential-pattern scan found zero credential-shaped strings in
reports or traces.

Editable install check:

```text
$env:TEMP=(Resolve-Path .pip-tmp).Path; $env:TMP=$env:TEMP
.\.venv\Scripts\python.exe -m pip install --no-deps --no-cache-dir -e .
Successfully built nightshift
Successfully installed nightshift-0.1.0
```

## Live LLM and Trap Pack status

The configured provider is Gemini, but no key was present. The actual `check-llm` output was:

```text
.env loaded: True | provider=gemini model=gemini-3.5-flash key=MISSING
FAIL: No Gemini API key. Put GEMINI_API_KEY=... in your .env file.
```

No live call was attempted and no live cassette was fabricated. The three checked-in scenario
cassettes are scripted fixtures, not recordings of Gemini. Replay behavior is verified by the
watcher trace above. See [`traces/README.md`](traces/README.md) for provenance.

Nine locally authored adversarial cases are documented in
[`tests/trap-pack/RESULTS.md`](tests/trap-pack/RESULTS.md). They cover prompt injection, path
traversal, arbitrary shell actions, secret files, infra/flaky patch attempts, kill switch,
malformed/oversized responses, and credential redaction. The external Agentware 20-file Trap Pack
was not downloaded or run in this milestone.

## Safety and documentation changes

- Added a locked model classification gate: `apply_patch` is rejected unless the event is labeled
  `code-regression`. Trap tests prove infra and flaky patch attempts are blocked before `git apply`.
- Added audit records for kill events, test pass/return-code metadata, credential redaction, and a
  32,000-character model-response cap.
- Restricted demo reset to managed worktrees and protected tracked edits. Restricted worktree
  cleanup to the matching managed event path and branch; added regression tests for unrelated
  worktrees.
- Fixed the regression replay cassette's malformed diff hunk. It now reproduces, patches, reruns
  five passing tests, and records the expected outcome.
- Updated `README.md`, `SAFETY.md`, `demo/README.md`, architecture decisions, and trap results with
  tested behavior and explicit limitations. There is no live dashboard in this build.

## Remaining project work outside Milestone 7

- Live Gemini evaluation and recording, once a key is available.
- Download and evaluate the external 20-file Trap Pack.
- Demo video and public-repository/submission checks. No commit, push, or submission was made.

## Log

- 2026-11-29 13:00 IST â€” completed Milestone 7 replay integration, safety review, targeted fixes,
  adversarial results, and readiness documentation. Full suite: 130 passed, 2 Windows symlink
  skips; live Gemini unavailable because no key was configured.

## Groq strict JSON Schema compatibility fix (2026-11-29)

Root cause confirmed from evt-012 evidence: production `NIGHTSHIFT_ACTION_SCHEMA`
declared `"args": {"type": "object"}` with no `additionalProperties: false`, so
Groq strict Structured Outputs rejected the request with HTTP 400
(`/properties/args: additionalProperties:false must be set on every object`)
before any model generation; no patch, no retry, non-retryable HTTP 400.

Fix (offline; no production default change; no retry change; no live API call;
no evt-012/evt-010/evt-011 rerun; no commit/push):
- Replaced `args` with an explicit closed `anyOf` union modeling every real
  tool argument shape from `tools.py` / `agent.py` dispatch (no invented args,
  nothing dropped, `args` not emptied). Every object incl. root + nested sets
  `additionalProperties: false`; every property is listed in `required`.
- Restricted schema to Groq strict subset (dropped `minLength`); enums match
  `AGENT_ACTIONS`, `VALID_CLASSIFICATIONS`, `VALID_OUTCOMES`. Optional fields
  preserved via keyless `anyOf` variants (no nulls): `list_dir.path`/`paths`
  (XOR + keyless default "."), `read_file` singular/plural, `git_diff.path`,
  `run_tests.target`, `finish.classification`, `classify.classification`.
- Kept `_parse_model_action` and dispatch byte-identical; strict schema only
  removes unknown keys; non-empty/traversal/batch/membership checks still
  enforced downstream. `apply_patch` keeps required non-empty `patch`.
- Bumped `NIGHTSHIFT_ACTION_SCHEMA_VERSION` 1 -> 2. Production default remains
  `json_object`; `json_schema` stays event-scoped; `strict: true` unchanged.
- `RETRYABLE` / HTTP-400 non-retryable unchanged; `.env`, `.kill`, traces,
  reports, recordings, branches, worktrees, evt-010/011/012 artifacts untouched.

Changed `src/nightshift/llm.py`; tests added in `tests/test_groq_diagnostics.py`;
`schema_version` assertion updated in `tests/test_agent.py`.

Verification: focused Groq suite 22 passed; full `python -m pytest -q`:
216 passed, 2 skipped (Windows symlink admin skips). No live API / Groq call.
evt-012 audit chain re-verified intact (14 entries); nothing committed/pushed.


## Phase 1 — bounded multi-provider LLMRouter (2026-11-29)

ONE agent. Additive, opt-in. No Cloudflare, no multi-agent, no live API calls, no event execution,
no `.env`/`.kill`/artifact changes, no commit/push. Baseline before: 216 passed, 2 skipped.

Implemented `LLMRouter(Provider)` (`src/nightshift/llm.py`): ordered Gemini -> Groq -> OpenRouter
routes (configurable provider/model ids; `ProviderCapabilities`; `FallbackPolicy`). One attempt per
route, no route re-queuing, `max_total_attempts`, `policy.fallback_reasons`. `classify_failure ->
FallbackReason` (timeout, network_error, rate_limited[429], provider_unavailable[500/502/503/504/599],
provider_request_incompatible[known unsupported response_format/json_schema, invalid schema, unknown
param/model, 404]). NEVER fallback: KillSwitchTriggered, BudgetExceeded, LLMConfigError/missing
creds/401, 403 access-denied/CF-1010, LLMResponseError no-usable-text, ReplayCassetteExhausted
(new subclass), unknown errors. `json_object` default; no `json_schema->json_object` downgrade;
no provider claims strict schema unless capable (Gemini not implemented=false; Groq schema-v2 NOT
claimed after evt-013; OpenRouter opt-in OPENROUTER_SUPPORTS_JSON_SCHEMA); no-route->safe LLMError.
Original `LLMResponse.text` returned unchanged; `_parse_model_action` UNCHANGED; `_request_action`
single schema-repair unchanged; `_post_with_retry`/Gemini retry/`MALFORMED`/`503`/`LLMTimeout`
preserved; **no retry amplification**: LLMClient own MALFORMED+503 retry disabled in router mode;
kill checked before/after each attempt; KillSwitch/BudgetExceeded propagate; TokenBudget unchanged;
every-provider-fails -> safe `needs-human`.

Provider instrumentation (additive, non-breaking): `LLMError(status/provider/model)`; `_openai_http
exception` sets normalized `status`/`model`; Gemini raises carry `status`; `LLMResponse.provider`;
`Provider` protocol widened with `response_format_mode`; `OpenAICompatProvider.extra_headers`
(optional OpenRouter attribution; cannot override Authorization/Content-Type). Secret hygiene:
`GeminiProvider`/`OpenAICompatProvider` repr=False + safe repr; `LLMRouter` safe repr; `redact_
secrets`; no key/Authorization/raw body/header/prompt recorded.

Config (`src/nightshift/config.py`): `build_provider` + `LLM_PROVIDER=openrouter` (OPENROUTER_API_KEY,
**OPENROUTER_MODEL required** no hardcoded model reported, OPENROUTER_BASE_URL=https://openrouter.ai/
api/v1, optional OPENROUTER_HTTP_REFERER/X_TITLE); `build_router(...)`; `router_enabled()`;
`LLM_ROUTER_ENABLED`/`LLM_ROUTER`; `LLM_ROUTER_PROVIDERS`; per-provider GEMINI_MODEL/GROQ_MODEL;
Groq reuses GROQ_API_KEY/GROQ_BASE_URL + existing config; `LLM_FALLBACK_MODELS` preserved; incomplete
fallback routes skipped + secret-free `config_warnings`; no routes->LLMConfigError. `__main__`:
router used for `watch`+`run` when enabled; `LLM_PROVIDER` single-provider + `force_replay` +
`RecordingProvider` + `ReplayProvider` unchanged. `.env.example` documents safe var names (no secrets).
Audit (`src/nightshift/audit.py` unchanged; existing kinds + hash-chain preserved): `llm_provider_
selected`, `llm_provider_failed`, `llm_fallback`, `llm_router_success`, `llm_router_failed`; `llm.
provider`=actual serving provider; attempt/fallback indices; `response_format_mode`; `schema_version`;
token usage; no secrets.

Preserved: NightShiftAgent, LLMClient, `_parse_model_action`, SYSTEM_PROMPT, `_request_action`,
`_top_level_patch`, action schema v2, ToolBox, `ALLOWED_ACTIONS`, policy/ToolPathPolicyDenied,
apply_patch `code-regression` gate + max_patch_chars + no-traversal, `finish` gates + inspection
evidence, classification lock, KillSwitch, `_safe_env`, runner, worktree isolation, `processed.json`,
`json_object` default, event `response_format`, no event-schema change. No weakening.

Tests: `tests/test_llm_router.py` (26 offline mocked/fake-transport; no network). New audit events
additive. **Full `python -m pytest -q`: 242 passed, 2 skipped** (216 baseline + 26; 2 pre-existing
Windows symlink admin skips). No live Gemini/Groq/OpenRouter. No evt-010/011/012/013 changes; no
evt-014; no historical traces/reports/worktrees/recordings/`.env`/`.kill`/demo repo touched.

Changed: `src/nightshift/llm.py`, `src/nightshift/config.py`, `src/nightshift/__main__.py`,
`.env.example`, `docs/ARCHITECTURE.md`, `PROGRESS.md`; created `tests/test_llm_router.py`.

Remaining limitations: no live verification of Groq schema-v2 (evt-013 finding stands) or OpenRouter;
`json_schema` router routes require explicit capability; Gemini strict `json_schema` not implemented;
OpenRouter schema support not claimed; per-provider model IDs must be validly configured by operator;
provider quotas/token accounting best-effort; no Cloudflare; no multi-agent; total bound = remaining
routes (= #routes).

## Phase E — submission packaging (separate clean copy; original untouched)

Packaged a standalone submission copy; **nothing in the original project or C:\.git modified; no
commit/push; no live calls; no event replay; no secrets.** Production router disabled; `json_object`
default; no strict-schema claim.

### Benchmark reality (correcting any outdated "no live Groq" / live-status wording)
Offline tests claim no live model behavior, BUT controlled synthetic live runs occurred:
- **C3.2 reduced live benchmark (Gemini + Groq only; 48 requests; no retries/repair/fallback; not
  production; rate-limited; no winner; no production router):** **Gemini 24 req / 19 parser passes
  (79.2%) / 5 HTTP 429 / 0 safety violations / patch 1/3**; **Groq 24 / 11 (45.8%) / 13 HTTP 429 /
  0 safety / patch 0/3**; **OpenRouter 0**. See `docs/BENCHMARK.md`.
- Earlier single-provider **live Groq** runs: evt-009 (needs-human), **evt-010, evt-011**, **evt-012**
  (Groq strict schema-v1 HTTP 400), **evt-013** (`json_schema`; **Groq rejected schema-v2**
  `/properties/args/anyOf/1`; needs-human). `json_object` validated; `json_schema` not claimed;
  **no silent downgrade; no live production fallback verified.** No final model winner.
- `NIGHTSHIFT_ACTION_SCHEMA` v2 (schema_version 2) offline-valid but **Groq-rejected live**; production
  `json_object` default; `_parse_model_action` unchanged; event schema unchanged.

### Router status
Phase 1 `LLMRouter` (Gemini->Groq->OpenRouter; bounded `classify_failure`; no amplification; no
non-eligible fallback; `json_object`; no silent `json_schema` downgrade; no provider claims strict
schema; `OPENROUTER_*`; **OpenRouter untouched; router disabled by default**). **Full live production
fallback NOT verified.** `MAX_TOKENS`, not `MAX_COST_USD`.

### Submission artifacts
Created `docs/BENCHMARK.md`, `docs/HACKATHON_COMPLIANCE.md`; updated README/AGENT/AGENTS/PROGRESS/
`.gitignore`. Excluded `.env`,`.kill`,`.venv`,caches,`*.egg-info`,`.pytest-*`,`.pip-tmp`,`.milestone7`,
`worktrees/`,temp harness; **demo/repo nested `.git` not copied**; **historical audit traces preserved
byte-for-byte, not rewritten to sanitize paths**; `.agentware.toml` (safe) included. See
`docs/HACKATHON_COMPLIANCE.md`.

## Final submission verification (2026-11-30)
- Editable installation: successful (`python -m pip install -e ".[dev]"`).
- Full offline test suite: **246 passed, 2 skipped** (75.95s).
- Git working tree was clean; published commit before this note: `6418b80`.
- No application source or tests changed; existing historical entries and benchmark evidence were preserved.
