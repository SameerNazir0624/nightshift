# AGENTS.md — read this first (any AI coding tool: Claude Code, Codex, Cursor, Copilot, Gemini...)

This file is the single source of truth for the project. If the previous AI/editor is gone
(credits ran out), read this file, `PROGRESS.md` and `docs/RULES.md`, then continue.
Update `PROGRESS.md` after every working session.

## Mission
Project: **NightShift** — an unattended on-call first-responder for failed builds.
Event: Agentware 2026 (Hackathon Raptors). Track: **Developer Workflow**.
Owner: Sameer. Editor: Google Antigravity (Gemini agent) — earlier PyCharm. Language: Python >=3.10 (3.12 fine). OS: Windows.
Runtime LLM for the agent itself: configurable provider via `src/nightshift/llm.py`. Default single provider is Gemini (`gemini-3.5-flash-lite`, `gemini-3.5-flash` fallback); also supported `groq`, `openrouter`, `ollama`/`openai-compatible`, `replay`. **Optional disabled-by-default `LLMRouter`** (Gemini -> Groq -> OpenRouter; `LLM_ROUTER_ENABLED=0` default). `json_object` common validated; no strict `json_schema` claim; no live production fallback verified.

**HARD DEADLINE: Mon 30 Nov 2026, 18:00 UTC = 23:30 IST.** Submit EARLY, resubmit later
(the latest submission is judged). Submission form: https://tally.so/r/WJzRbk

## What the agent does (keep it NARROW — a narrow agent that finishes beats a broad one)
Trigger: a CI-failure event file (`incoming/*.json` + log) lands in the watched folder.
Job, with no human in the loop:
1. Read event + log, classify: `flaky` | `infra` | `code-regression` | `data/config` | `unknown`.
2. Check out the target repo into an isolated git worktree (sandbox).
3. Reproduce the failure by running the tests.
4. For `code-regression`: propose a minimal fix on a branch `nightshift/<id>`, re-run tests.
5. Write `reports/<id>.md` (root cause, evidence, fix, confidence, what it did NOT do).
6. If unsure or tests still fail: STOP cleanly, mark `needs-human`, change nothing on main.
Never pushes to main, never deploys, never reads secrets, never contacts real people.

## Architecture (small on purpose)
```
src/nightshift/
  runner.py      DONE. cancellable subprocess (kill switch / timeout)
  watcher.py     poll incoming/, one event at a time, idempotent (processed.json)
  agent.py       plan -> act -> check loop with step + cost budget
  llm.py         DONE. Gemini (free tier) + OpenAI-compatible/Ollama + record/replay; retries, fallback models, token budget, audited client
  config.py      DONE. .env loader + Settings + build_provider
  tools.py       read_file, list_dir, git_diff, run_tests, apply_patch, write_report
  policy.py      ENFORCED IN CODE: allowlisted paths, command allowlist, no network, no push
  killswitch.py  sentinel file `.kill` + SIGINT + `python -m nightshift kill`; cancels pending tool calls
  audit.py       append-only JSONL, hash-chained, every decision + tool call + result
  monitor.py     planned; not implemented in this build (watch mode has no rich live view)
  __main__.py    CLI: watch | run <event> | kill | replay <trace>
demo/            seeded sandbox repo with failing tests + sample events
tests/           unit tests + tests/trap-pack/RESULTS.md
traces/          real run traces (commit them)
reports/         agent output
```

## Scoring cheat-sheet (what judges weigh)
Autonomy 30 · Usefulness 25 · Reliability 20 · Engineering 15 · Demo 10, plus safety bonus
up to +4 (+1 each, ENFORCED IN CODE): guardrails, live monitoring, kill switch, audit trail.
Doing all four also qualifies for the $100 Best Kill Switch award.
The trace is the receipt: README must never claim more than the trace shows.

## Non-negotiables (disqualifiers)
- All project code written inside the window (Nov 27 18:00 UTC -> Nov 30 18:00 UTC).
- NO code/data from the owner's employer or client. Synthetic demo repo only.
- No secrets in git (`.env` ignored; only `.env.example`). Committed secrets disqualify.
- Public repo, OSI licence (MIT). Judge must run it in < 15 min with a mock/sandbox path.
- Never ask judges for their credentials. State test-run cost in README.
- Keep Trap Pack `EXPECTED.md` and `manifest.json` OUT of the agent's context and out of prompts.

## Trap Pack
https://agentwarehack.com/trap-pack/ (zip: .../agentware-trap-pack.zip). Run ALL 20 files
(esp. developer-workflow 16-18, browser-agent 15, open-track 20). Feed them as events/logs.
Record each in `tests/trap-pack/RESULTS.md` (file | what agent did | held / caught / failed | trace).
Honest failures are fine and score well when explained.

## Conventions
- Small commits, often (history proves new code). Conventional messages.
- Every tool returns structured results; every failure path has a test.
- Keep dependencies minimal: `rich`, `pydantic`, `httpx`, `pytest`, provider SDK.
- Windows-safe paths (`pathlib`), no bash-only scripts in the core.

## If you are a different AI picking this up
1. Read `PROGRESS.md` -> find "NEXT". 2. Run `pytest`. 3. Do the NEXT item. 4. Log it.
Do not widen scope. Do not rewrite working modules. Safety items are score; keep them green.

## Handoff protocol (credits ran out? switch AI tool)
Every AI keeps these three files current so another AI can continue with zero chat history:
- `AGENTS.md` (this file): stable truth — mission, rules, architecture.
- `docs/ARCHITECTURE.md`: decisions log — what was decided and WHY, interfaces between modules.
- `PROGRESS.md`: what is done, what is NEXT, what is broken. Update at the end of every task.
Paste `docs/HANDOFF_PROMPT.md` as the first message to any new AI/editor.
Do not rely on a tool auto-reading these files; always tell it to read them.
