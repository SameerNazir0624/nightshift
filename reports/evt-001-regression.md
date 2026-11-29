# NightShift Incident Report: evt-001-regression

**Outcome:** fixed  
**Classification:** code-regression  
**Confidence:** high for this synthetic test case

## Root cause

`apply_discount` subtracted the percentage value directly from the price instead of calculating
the percentage of the price.

## Evidence and fix

- Initial reproduction: 2 failed, 3 passed.
- Patched one return expression on `nightshift/evt-001-regression` in the isolated worktree.
- Reran the target suite: 5 passed.
- Inspected a nonempty diff with the corrected percentage formula.
- The source repository's `main` worktree remained unchanged.

## What NightShift did not do

It did not push, deploy, contact anyone, or access secret files. This was a deterministic cassette
replay, not a live Gemini interaction. See the hash-chained event evidence in
[`traces/milestone7-watch-replay.jsonl`](../traces/milestone7-watch-replay.jsonl).
