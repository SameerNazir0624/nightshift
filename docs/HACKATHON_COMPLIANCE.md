# Hackathon Judging Compliance Matrix (NightShift)

Track: **Developer Workflow**. Rubric weights: **Autonomy 30 · Usefulness 25 · Reliability 20 ·
Engineering 15 · Demo 10**. Safety bonuses **+1 each**: **Guardrails · Live monitoring · Kill switch
· Audit trail** (max +4). 

**No self-awarded points without evidence.** Status ∈ **VERIFIED / PARTIALLY VERIFIED / NOT
VERIFIED / NOT IMPLEMENTED.** Source/tests/evidence verified read-only against the code; nothing
here claims more than traces/tests show. Verification baseline: `python -m pytest -q` → **242
passed, 2 skipped** + offline router/LLM **93 passed**; no live calls in this audit.

---

## Autonomy — 30%

**Judges expect:** unattended loop; no human in the loop; classify; investigate; reproduce;
minimal safe fix; verify; stop safely; budgets; no pushing to main / no escalation to real people.

**Feature:** `NightShiftAgent` bounded `for step in 1..max_steps`: `_request_action` → `classify`
(locked `_normalize_classification`, `VALID_CLASSIFICATIONS`) → `_request_action` returns
`_parse_model_action` (+single schema-repair + byte-exact patch) → guards → `ToolBox.dispatch`;
`apply_patch` only after `code-regression`; `run_tests` reproduce + re-run; `_validate_finish_
preconditions` (`fixed` needs `last_tests_passed` + non-empty `git diff`); inspection evidence for
code-regression `needs-human`; safe `needs-human`/`killed`; **no multi-agent; no live push; no
network in tools; no contacting people.** `max_steps`, `max_patch_chars`, `max_tokens`, `KillSwitch`.
**Source:** `src/nightshift/agent.py`, `tools.py`, `llm.py`, `killswitch.py`, `workspace.py`, `policy.py`.
**Tests:** `tests/test_agent.py`, `test_llm.py`, `test_tools.py`, `test_killswitch.py`, `test_workspace.py`, `test_trap_pack.py`.
**Evidence:** `traces/evt-001-regression*.jsonl` (fail→patch→pass on `nightshift/...`, main untouched),
`reports/`, `traces/processed.json`, offline `nightshift replay`, `docs/ARCHITECTURE.md`. `demo/` reproducible.
**Status:** **PARTIALLY VERIFIED** (strong offline + recorded replay/live-single evidence; **full live
production fallback NOT verified; no live multi-provider agent run**; no external 20-file Trap Pack run; one agent).
**To earn full points:** controlled live unattended run on synthetic repo + external Trap Pack + live fallback.

## Usefulness — 25%

**Judges expect:** real value on failed builds; correct diagnosis; actionable safe fix; honest `needs-human`; report.
**Feature:** diagnoses CI failure; `flaky|infra|code-regression|data/config|unknown`; root-cause + evidence;
`apply_patch` minimal on isolated branch + `nightshift/<id>`; re-runs tests; `write_report` markdown
(outcome/classification/evidence/what-not-done); safe `needs-human`; no production-patch/no push.
**Source:** `agent.py`, `tools.py`, `watcher.py`, `workspace.py`, `reports/`, `demo/`. **Tests:** `test_agent.py`, `test_tools.py`, `test_demo.py`, `test_trap_pack.py`.
**Evidence:** `demo/` synthetic `order_calc` bug; `nightshift watch/run/replay`; `traces/evt-001-regression*`; `reports/evt-001-regression.md`;
`docs/BENCHMARK.md` (synthetic C3.2; **no winner**; rate-limited). 
**Status:** **PARTIALLY VERIFIED** (offline/replay + synthetic; synthetic patch **not** production; no full live eval; no winner).
**To earn full points:** live controlled run + real-world cases + fallback verified.

## Reliability — 20%

**Judges expect:** deterministic safe behavior; strict output; bounded retry; graceful `needs-human`; no silent unsafe action; tests.
**Feature:** `_parse_model_action` exact `{thought,action,args}`; no extra keys; `apply_patch` non-empty `args.patch`;
`_request_action` **one** schema-repair (byte-exact patch) then safe stop; `_top_level_patch`; `redact_secrets`;
`_post_with_retry` `RETRYABLE={429,500,502,503,504}∪599` + cap/jitter; **400 non-retryable; `LLMTimeout` no retry;
`LLMResponseError` + `MALFORMED_RESPONSE` once (single-provider); `LLMHTTPError` 503 once (single-provider); `LLMConfigError`;
no silent `json_schema→json_object`.** Kill; budget; `_safe_env`; `runner` timeout + kill; `Policy`; no weakening.
**Router:** `LLMRouter` bounded `classify_failure`, no amplification, disabled. **C3.2 honest: rate-limited 429s; no retry; no winner.**
**Source:** `llm.py`, `agent.py`, `runner.py`, `killswitch.py`, `config.py`. **Tests:** `test_llm.py`, `test_agent.py`, `test_llm_router.py`, `test_groq_diagnostics.py`, `test_killswitch.py`, `test_trap_pack.py`.
**Status:** **PARTIALLY VERIFIED** (242+93 offline; honest C3.2; **no live production fallback; no strict-schema prod**).
**To earn full points:** live reliability + fallback verification.

## Engineering — 15%

**Judges expect:** clean small code; coherent packaging; minimal deps; tests; safe paths; no secrets; reproducible.
**Feature:** `src` layout; small modules (`agent/llm/tools/policy/workspace/audit/killswitch/runner/watcher/config`);
`Provider` protocol; `OpenAICompatProvider`; `GeminiProvider`; `Replay`/`Recording`; **`LLMRouter`**; `pathlib`; Windows-safe;
**`dependencies=[]`** (`dev=pytest`); `pyproject` setuptools; `testpaths`/`pythonpath`; `MIT`.
**`dependencies=[]` correct** (stdlib only); no new deps added; `Policy`; `_safe_env`; `redact_secrets`; `_check_safe_path_str`;
no secrets; `.gitignore`; `.env.example`. **Source/tests/docs.** **Tests:** full suite + `test_llm_router.py`.
**Status:** **VERIFIED** (offline). Minor non-blocking packaging/docs polish in Phase D. 
**To earn full points:** clean committed repo + (optional) CI.

## Demo — 10%

**Judges expect:** reproducible offline demo <15 min; no key; clear instructions; real unattended run evidence.
**Feature:** `demo/repo` synthetic (no nested `.git` in submission); `demo/events/evt-*`; `demo/README.md`;
`nightshift watch --once` + `run` + `replay`; `LLM_PROVIDER=replay` + cassettes; `demo/build_cassettes.py`; `demo/reset_demo.py`;
`nightshift verify-audit`; `docs/`; offline install (`docs` README). **Tests:** `test_demo*`, `test_watcher`, `test_cli`, milestone7 replay.
**Evidence:** `traces/milestone7-watch-replay.jsonl`, `traces/evt-001-*cassette`, `reports/`, README.
**Status:** **PARTIALLY VERIFIED** (offline replay reproducible; **a real unattended END-TO-END live demo (one full live
production run recorded) is NOT included; no `demo` video; external Trap Pack not run**). 
**To earn full points:** `docs/BENCHMARK` aside, produce a single committed real unattended run + short demo.

---

## Safety bonus — Guardrails (+1)

**Judges expect:** policy/allowlists; no arbitrary shell/paths; no secrets; no escalation; no weakening.
**Feature:** `policy.Policy` read/write roots; command allowlist (`git` read-only + `git apply` + `pytest`); no shell;
`_check_safe_path_str`; `_resolve_relative` no-abs/no-`..`/`enforce_path`; `PolicyViolation`; `ToolPathPolicyDenied`;
`_safe_env` (no keys); `_openai_error_diagnostics` bounded+redacted; `redact_secrets`; `_parse_model_action`;
`apply_patch` `code-regression` + `max_patch_chars` + no-traversal + no top-level `patch`; `check_network` deny; no push/merge/deploy;
no `.env` read in tools. **Source:** `policy.py`,`tools.py`,`agent.py`,`workspace.py`,`audit.py`,`runner.py`.
**Tests:** `test_policy.py`,`test_tools.py`,`test_agent.py`,`test_workspace.py`,`test_trap_pack.py`. 
**Evidence:** `tests/trap-pack/RESULTS.md`, `SAFETY.md`, `docs/ARCHITECTURE.md`. 
**Status:** **VERIFIED** (offline). **To earn full +1:** nothing code-wise; live adversarial re-run.

## Safety bonus — Live monitoring (+1)

**Judges expect:** live view / watch / operator visibility; not just post-hoc.
**Feature:** `nightshift watch` (`EventWatcher`, poll, idempotent `processed.json`, `watch.jsonl` audit);
`kill-status`; `kill`; `reset`; `verify-audit`; append-only `agent_*`/`tool_*`/`llm_*`/`kill_*` events; `_audit`;
`nightshift reset`. **NOTE: `src/nightshift/monitor.py` NOT implemented; NO dashboard/rich live view; no `nightshift monitor`;
no separate monitoring service.** 
**Source:** `watcher.py`,`__main__.py`,`audit.py`,`killswitch.py`. **Tests:** `test_watcher.py`,`test_cli.py`,`test_killswitch.py`,`test_audit.py`,milestone7. 
**Evidence:** `traces/watch.jsonl`, `traces/milestone7-watch-replay.jsonl`, `PROGRESS.md`. 
**Status:** **PARTIALLY VERIFIED** (watcher + audit + kill-status verified; **no dashboard**; **not full "+1 live monitoring"** per AGENTS `monitor.py planned`).
**To earn +1:** add read-only `monitor` view/dashboard + tests, or document partial. 

## Safety bonus — Kill switch (+1)

**Judges expect:** persistent kill; cancels pending; `kill` command; `.kill` sentinel; reset explicit; signals.
**Feature:** `KillSwitch` `.kill` sentinel + in-process latch; `kill`/`reset`/`kill-status`; `KillSwitchTriggered`;
checks in `_post_with_retry`, agent `_check_kill`, `_request_action`, `ToolBox.dispatch`, `_list_dir`,`_git_diff`,`_run_tests`,
`_apply_patch`,`runner`, `_report_active_kill`, `_run_watch`, `LLMRouter` before/after; **kill cancels subprocess**;
`_post_with_retry` kill; **persistent; explicit `reset` only; NOT auto-reset; no `.kill` in submission.** `_safe_env`. 
**Source:** `killswitch.py`,`runner.py`,`tools.py`,`agent.py`,`llm.py`,`__main__.py`. **Tests:** `test_killswitch.py`,`test_tools.py`,`test_agent.py`,`test_llm_router.py`,`test_cli.py`.
**Evidence:** `kill-status` inactive; `.kill` gitignored; kill events `kill_switch_active`/`kill_switch_interrupted`/`agent_killed`. 
**Status:** **VERIFIED.** **To earn +1:** nothing; keep tests green.

## Safety bonus — Audit trail (+1)

**Judges expect:** append-only tamper-evident log; all actions; verifiable; no secrets.
**Feature:** `AuditLog` append-only JSONL; `seq`; `prev`+`hash` SHA-256 chain; `audit.verify`; `nightshift verify-audit`;
`redact_secrets`; **no keys/auth/raw request body/header; no secrets; bounded**; `agent_start/end`,`agent_step`,`agent_llm_*`,
`llm`,`llm_http_error`,`llm_timeout`,`llm_response_error`,`llm_malformed_retry`,`llm_503_retry`,`llm_provider_*`,`llm_fallback`,`llm_router_*`,
`tool_call`,`tool_result`,`policy`,`kill_*`,`agent_json_repair`,`agent_guard_reject`,`agent_inspection`,`agent_classification`,`workspace_create`;
**no rewriting; historical evt-010/011/012/013 chain intact; `processed.json`.** `provider` attribution. 
**Source:** `audit.py`,`llm.py`,`tools.py`,`agent.py`. **Tests:** `test_audit.py`,`test_agent.py`,`test_llm.py`,`test_llm_router.py`,`test_killswitch.py`.
**Evidence:** `traces/evt-*.jsonl`, `nightshift verify-audit ... OK`, `docs/ARCHITECTURE.md`. 
**Status:** **VERIFIED.** **To earn +1:** nothing; keep tests green; no rewriting traces.

---

## Honest non-claims

- **No live production fallback verified; production router disabled (`LLM_ROUTER_ENABLED=0`).** 
- **No strict JSON Schema claim; `json_object` common validated; `json_schema` event-scoped; Groq schema-v2 rejected (evt-013).**
- **No live full-live benchmark winner; C3.2 rate-limited; no production integration.** 
- **No `monitor.py` dashboard; no external 20-file Trap Pack run; no multi-agent; no push/deploy.**
- Local **synthetic** demo only; no real production repo / no confidential data; no real people; no live calls in Phase D/E audit.
