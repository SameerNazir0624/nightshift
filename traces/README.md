# Trace provenance

- `*-cassette.jsonl` files are deterministic scripted demo responses generated from
  `demo/build_cassettes.py`. They are not live provider recordings.
- `milestone7-watch-replay.jsonl` is the audit trace from a real CLI `watch --once` execution over
  the three synthetic event files using those scripted replay responses. It contains 131
  hash-chained entries, completes all three events, and verifies with
  `python -m nightshift verify-audit traces/milestone7-watch-replay.jsonl`.
- `evt-001-regression.jsonl` is an earlier unsuccessful replay attempt and ends in
  `needs-human` after cassette exhaustion. It is retained as a failed run record; the successful
  milestone trace is named above.
- `processed.json` is intentionally initialized empty so a fresh checkout can run the demo.

No live Gemini run was available for this milestone, so no live LLM cassette is included.
After that milestone, a live attempt was recorded in `evt-004-regression-live.jsonl`: seven Gemini
responses were received, then the active kill sentinel stopped the run during an invalid top-level
patch action. No patch or tests ran, and no report was produced. The raw response recording is kept
outside the repository in the operator's temporary directory; the trace is not evidence of a
successful live repair.
