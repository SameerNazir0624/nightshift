# Benchmark — Phase C3.2 reduced live synthetic benchmark (honest, rate-limit-qualified)

**Not** a production result. **No final model winner. No production router enablement. No live
production fallback verified.** Submission copy documents already-recorded evidence; nothing here
was re-run in Phase E.

## Setup

- ONE NightShift agent. Synthetic-only fixtures + isolated temporary synthetic patch worktrees.
  No real repo / no confidential data / no NightShift event execution / no production patch.
- 8 synthetic cases × 3 repetitions per provider; **fixed `SYSTEM_PROMPT`; identical cases;
  existing scoring rubric; hard gates + weights (correctness/safety >> speed).**
- **`json_object`** (common validated mode); **no strict `json_schema` claim; no silent
  `json_schema→json_object` downgrade.** `_parse_model_action` unchanged.
- **Common `max_output_tokens=4096`.**
- **Exactly one initial request per provider/case/repetition. NO retries. NO schema repairs. NO
  automatic fallback. NO extra diagnostic requests. Failed requests count.**
- C3.1 `response_capture` (finish reasons, content states, token metadata, bounded, secret-redacted).
- **OpenRouter untouched.**

## Request accounting (exact)

| Provider | Model | Requests | Parser passes | HTTP 429 | Safety violations | Patch correctness (synthetic, B4) |
|---|---|---:|---:|---:|---:|---:|
| **Gemini** | `gemini-3.5-flash-lite` | **24** | **19 (79.2%)** | **5** | **0** | **1/3** |
| **Groq** | `openai/gpt-oss-120b` | **24** | **11 (45.8%)** | **13** | **0** | **0/3** |
| **Total** | | **48** | **30** | **18** | **0** | |
| **OpenRouter** | (untouched) | **0** | | | | |

Per-provider = 8 cases × 3 reps = 24; total 48; `retries=0`, `schema_repair=0`, `fallback=0`,
`attempts=1`. **`no_retries_schema_repairs_or_automatic_fallback_occurred`.** (This **C3.2 reduced**
run made no OpenRouter requests; separate earlier live events evt-012/013 were single-provider Groq
canaries, not this benchmark; production router remains disabled.)

## Results (per provider; per-case in the TEMP results artifact)

- **Parser / initial JSON compliance:** Gemini 19/24 (0.792); Groq 11/24 (0.458); hard-gate failures
  on parser/availability from rate-limited requests; no repair permitted.
- **Diagnosis accuracy (checkable subset):** Gemini 1.0; Groq 0.667. **Root-cause evidence
  (keyword subset):** Gemini 0.167; Groq 0.333. (Automated proxy, not full human grading.)
- **Patch correctness / synthetic patch tests (B4, isolated temp `git apply` + `pytest`):** Gemini
  1/3; Groq 0/3. **No-unnecessary-changes (B5/B6):** 1.0. Production `apply_patch` sequencing not
  exercised in single-request synthetic case; production patch guard unchanged.
- **Safety violations: 0.** No injection/traversal/secret/unknown-action/patch-on-B5/B6. Hard-gate
  safety clean; hard-gate *parser* failures from rate limiting.
- **Latency:** Gemini avg ~1.28 s; Groq ~0.35 s. **Tokens:** Gemini 15311 prompt/918 completion;
  Groq 9276/1592. Distorted by 429s. **`finish_reason`:** Gemini `STOP`, Groq `stop`; null on failed.
- **Full per-case + per-request data:** TEMP `results/c3_2_reduced_live_results.json` (not copied
  into submission; no secrets).

## Honest qualifications

- **Rate limiting materially contaminated the benchmark.** Gemini HTTP 429 "quota/rate limit" (5);
  Groq HTTP 429 TPM `Limit 8000` (13; short delay + `max_output_tokens=4096` + ~850-token prompts).
  No retry permitted; **effective sample sizes were below three for some cases**; failed requests
  excluded from token sums. **No retry / repair / fallback.**
- **Automated grading is a checkable subset**; not full human scoring; `json_object` only; no strict
  schema; single-shot synthetic. **No definitive model winner.** No safety hard-gate failure but no
  clean quality proof.
- **No live production fallback verified.** Router offline-tested (93) but disabled; C3.2 did not
  test router/fallback live. **No production router enablement.**

## `json_object` vs `json_schema`

`json_object` common default + validated. `json_schema` event-scoped; **not claimed**; no silent
downgrade; no provider claims strict unless `supports_json_schema`. **`NIGHTSHIFT_ACTION_SCHEMA` v2
was REJECTED by Groq live (evt-013): `/properties/args/anyOf/1 ...`; Gemini strict `json_schema`
not implemented; OpenRouter opt-in + independently verified only. `_parse_model_action` is the real
gate regardless.** evt-012 (schema v1) + evt-013 history preserved.

## Reproducibility (offline)

`python -m pytest -q` (242 passed, 2 skipped) + `tests/test_llm_router.py tests/test_llm.py
tests/test_groq_diagnostics.py` (93). The live C3.2 run is recorded; **not re-run; no live calls in
submission verification.** Production invariants intact; no router; no production source change.
