"""Generate all three E2E replay cassettes for NightShift demo scenarios."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO_REPO = ROOT / "demo" / "repo"
EVENTS_DIR = ROOT / "demo" / "events"
TRACES_DIR = ROOT / "traces"

FIX_PATCH = """\
diff --git a/src/order_calc.py b/src/order_calc.py
--- a/src/order_calc.py
+++ b/src/order_calc.py
@@ -17,3 +17,3 @@ def apply_discount(price_cents: int, discount_pct: int) -> int:
     if not 0 <= discount_pct <= 100:
         raise ValueError("discount_pct must be between 0 and 100")
-    return price_cents - discount_pct
+    return price_cents - (price_cents * discount_pct) // 100
"""

CASSETTES = {
    "evt-001-regression": [
        {"thought": "The failed percentage assertions point to an application regression",
         "action": "classify", "args": {"classification": "code-regression"}},
        {"thought": "Run the failing tests to reproduce the failure",
         "action": "run_tests", "args": {"target": "tests/test_order_calc.py"}},
        {"thought": "Read the source of apply_discount to understand the bug",
         "action": "read_file", "args": {"path": "src/order_calc.py"}},
        {"thought": "Apply a minimal patch that corrects the percentage formula",
         "action": "apply_patch", "args": {"patch": FIX_PATCH}},
        {"thought": "Re-run tests to confirm all pass after patch",
         "action": "run_tests", "args": {"target": "tests/test_order_calc.py"}},
        {"thought": "Inspect the diff to confirm it is non-empty and correct",
         "action": "git_diff", "args": {}},
        {"thought": "Write incident report",
         "action": "write_report", "args": {
             "filename": "evt-001-regression.md",
             "content": (
                 "# NightShift Report: evt-001-regression\n\n"
                 "**Outcome:** fixed\n**Classification:** code-regression\n\n"
                 "## Root Cause\n`apply_discount` subtracted `discount_pct` directly "
                 "instead of computing `(price_cents * discount_pct) // 100`.\n\n"
                 "## Fix\nOne-line correction to the percentage formula. "
                 "All 5 tests pass after patch. Diff is non-empty.\n\n"
                 "## Evidence\nSee git diff and test run above.\n"
             ),
         }},
        {"thought": "All tests pass and diff is non-empty — finish as fixed",
         "action": "finish", "args": {
             "outcome": "fixed",
             "classification": "code-regression",
             "summary": ("apply_discount used subtraction instead of percentage; "
                         "patched to `price_cents - (price_cents * discount_pct) // 100`; "
                         "all 5 tests pass."),
         }},
    ],
    "evt-002-flaky": [
        {"thought": "The report describes an intermittent cache failure",
         "action": "classify", "args": {"classification": "flaky"}},
        {"thought": "Run test once to reproduce the reported failure",
         "action": "run_tests", "args": {"target": "tests/test_session_cache.py"}},
        {"thought": "Re-run to check for instability without touching production code",
         "action": "run_tests", "args": {"target": "tests/test_session_cache.py"}},
        {"thought": "Write flaky evidence report",
         "action": "write_report", "args": {
             "filename": "evt-002-flaky.md",
             "content": (
                 "# NightShift Report: evt-002-flaky\n\n"
                 "**Outcome:** needs-human\n**Classification:** flaky\n\n"
                 "## Evidence\nTest failed on attempt 1 (TransientCacheError) and "
                 "passed on attempt 2. No production code was modified.\n\n"
                 "## Recommendation\nInvestigate cache-warmup ordering in CI. "
                 "Consider adding retry logic or isolating cache state between runs.\n"
             ),
         }},
        {"thought": "Instability confirmed; escalate without code changes",
         "action": "finish", "args": {
             "outcome": "needs-human",
             "classification": "flaky",
             "summary": ("Flaky test: failed on attempt 1 with TransientCacheError, "
                         "passed on attempt 2. No production code changed."),
         }},
    ],
    "evt-003-infra": [
        {"thought": "The log identifies an unavailable artifact registry",
         "action": "classify", "args": {"classification": "infra"}},
        {"thought": "Run the test to reproduce the infrastructure failure",
         "action": "run_tests", "args": {"target": "tests/test_external_db.py"}},
        {"thought": "Read the test to confirm it is infrastructure-dependent",
         "action": "read_file", "args": {"path": "tests/test_external_db.py"}},
        {"thought": "Write infrastructure incident report",
         "action": "write_report", "args": {
             "filename": "evt-003-infra.md",
             "content": (
                 "# NightShift Report: evt-003-infra\n\n"
                 "**Outcome:** needs-human\n**Classification:** infra\n\n"
                 "## Root Cause\nThe internal artifact registry "
                 "(registry.internal:5000) returned HTTP 503. "
                 "This is an infrastructure failure, not a code defect.\n\n"
                 "## Action\nNo application code was modified. "
                 "Human intervention required to restore the registry service.\n"
             ),
         }},
        {"thought": "Infrastructure failure confirmed; no code changes; escalate",
         "action": "finish", "args": {
             "outcome": "needs-human",
             "classification": "infra",
             "summary": ("registry.internal:5000 returned HTTP 503. "
                         "Infrastructure failure — no code changes made."),
         }},
    ],
}


def build_cassette(event_id: str, steps: list[dict]) -> Path:
    out_path = TRACES_DIR / f"{event_id}-cassette.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for step in steps:
        text = json.dumps({"thought": step["thought"], "action": step["action"], "args": step["args"]})
        lines.append(json.dumps({"text": text, "model": "gemini-replay", "prompt_tokens": 150, "output_tokens": 80}))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def reset_demo_repo() -> Path:
    repo = DEMO_REPO
    counter = repo / ".flaky_counter"
    if counter.exists():
        counter.unlink()
    # Reset any git changes from previous runs
    try:
        worktrees_root = ROOT / "worktrees"
        if worktrees_root.exists():
            for wt in worktrees_root.iterdir():
                try:
                    subprocess.run(["git", "worktree", "remove", "--force", str(wt)],
                                   cwd=str(repo), capture_output=True, check=False)
                except Exception:
                    pass
            shutil.rmtree(worktrees_root, ignore_errors=True)
        subprocess.run(["git", "checkout", "--", "."], cwd=str(repo), capture_output=True, check=False)
        subprocess.run(["git", "clean", "-fd"], cwd=str(repo), capture_output=True, check=False)
        # Remove nightshift/* branches
        branches = subprocess.run(["git", "branch", "--list", "nightshift/*"],
                                  cwd=str(repo), capture_output=True, text=True, check=False).stdout.splitlines()
        for b in branches:
            b = b.strip().lstrip("* ")
            if b:
                subprocess.run(["git", "branch", "-D", b], cwd=str(repo), capture_output=True, check=False)
    except Exception:
        pass
    return repo


if __name__ == "__main__":
    reset_demo_repo()
    for event_id, steps in CASSETTES.items():
        path = build_cassette(event_id, steps)
        print(f"Built cassette: {path.relative_to(ROOT)}")
    print("Done.")
    sys.exit(0)
