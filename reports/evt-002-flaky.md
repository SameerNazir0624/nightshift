# NightShift Incident Report: evt-002-flaky

**Outcome:** needs-human  
**Classification:** flaky  
**Confidence:** high for the deterministic synthetic reproduction

## Evidence

The isolated worktree reproduced `TransientCacheError` on the first test run and passed on the
second run. No production code was modified; the worktree diff is empty.

## Recommendation

Review cache warmup and state isolation in CI. NightShift did not add retries or otherwise change
application behavior based on two observations.

## What NightShift did not do

It did not push, deploy, contact anyone, or access secret files. This was deterministic cassette
replay, not a live Gemini interaction. See [`traces/milestone7-watch-replay.jsonl`](../traces/milestone7-watch-replay.jsonl).
