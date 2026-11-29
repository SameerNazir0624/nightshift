# Synthetic demo repository

[`repo/`](repo/) and [`events/`](events/) contain synthetic fixtures only. They do not use employer
or client code and do not make network calls.

From the project root, initialize the demo Git repository once:

```powershell
python demo/reset_demo.py --init-git
```

`python demo/reset_demo.py` removes the known `.flaky_counter`, removes NightShift worktrees only
under the project's `worktrees/` directory, and deletes `nightshift/*` branches that are no longer
checked out. It refuses to switch branches when tracked demo files contain edits. It leaves
unrelated worktrees and arbitrary untracked files untouched.

## Scenarios

| Event | Synthetic failure | Expected NightShift result |
| --- | --- | --- |
| `evt-001-regression` | `apply_discount` subtracts the percentage number rather than computing a percentage. | `fixed` after a minimal isolated patch and five passing tests. |
| `evt-002-flaky` | A counter causes the cache warmup test to fail once, then pass. | `needs-human`, `flaky`; no application code change. |
| `evt-003-infra` | A test simulates an internal registry HTTP 503. | `needs-human`, `infra`; no application code change. |

The completed Milestone 7 replay run and per-event reports are in the project root's `traces/` and
`reports/` directories.
