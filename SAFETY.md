# Safety review

## Enforced controls

1. **Path policy:** resolved reads and writes are allowlisted. Secret-like filenames and `.git`
   writes are denied. Patch headers reject traversal, absolute paths, binary patches, and symlink
   changes.
2. **Command policy:** subprocesses use argv with `shell=False`. The agent can run pytest and a
   limited set of Git inspection/worktree operations. Arbitrary shell commands, push, merge,
   deploy, reset, clean, and network actions are denied.
3. **Isolation:** changes are applied inside `nightshift/<event-id>` Git worktrees. A `fixed`
   result requires tests to pass after the last patch and a nonempty worktree diff. Cleanup refuses
   dirty worktrees and paths that do not match the managed event ID/branch; successful event
   worktrees are retained for review.
   The model's first classification is locked; `apply_patch` is denied unless it is
   `code-regression`.
4. **Credential handling:** tool subprocesses receive a reduced environment without API keys.
   Common API-key/token formats and credential assignments are redacted before prompts and before
   they are written to audit logs, reports, or recording cassettes.
5. **Bounds and cancellation:** event logs, file reads, subprocess output, patches, model responses,
   steps, tokens, tool timeouts, and provider retries have limits. Kill checks run between agent
   steps and during cancellable subprocesses. The sentinel persists across restarts; `run` and
   `watch` report an active latch and stop, and only the explicit `reset` command clears it.
   `kill-status` inspects the latch without changing it.
6. **Audit:** decisions, tool calls/results, and event outcomes are appended to a SHA-256
   hash-chained JSONL trace. Result metadata is bounded; only a short tool-output preview is stored.

## Limits

- This is an application-level policy gate, not an OS sandbox. Tests and configuration code in a
  target repository still execute with the current user's permissions. Use a disposable VM or
  container for untrusted repositories.
- Live Gemini use requires outbound provider access and consumes provider quota. The local demo
  cassettes are scripted fixtures, not live model recordings.
- Event commits are resolved in the configured repository before a worktree is created. Invalid
  and foreign commit IDs are rejected instead of falling back to `HEAD`.
- Model actions require exactly the `thought`, `action`, and `args` keys. A top-level patch gets one
  schema repair; the patch is accepted only if the repair preserves its content exactly.
- There is no live terminal dashboard in this build. Watch mode writes audit events but does not
  display a rich monitoring view.
- Worktrees remain on disk after an event so diffs can be inspected. Remove only known clean
  worktrees; never use broad recursive deletion against a computed path.
