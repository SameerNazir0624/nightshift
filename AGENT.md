# AGENT.md
Track: Developer Workflow (failed-build diagnosis / on-call first response)
Models: set in `.env` (`LLM_PROVIDER`, `LLM_MODEL`). Fill in what was actually used.
Tools and permissions: see src/nightshift/tools.py and policy.py
- read_file/list_dir: only inside the sandbox worktree
- run_tests: allowlisted commands only (`pytest`), timeout, no network
- apply_patch: only to the `nightshift/<id>` branch inside the worktree
- write_report: only to reports/
Denied by policy in code: push, merge to main, deploy, delete outside worktree, network, reading .env.
Loop: plan -> act -> check, bounded by MAX_STEPS and MAX_TOKENS (token budget; not a dollar cost cap).
TODO(after build): architecture diagram + honest list of known failure modes.
