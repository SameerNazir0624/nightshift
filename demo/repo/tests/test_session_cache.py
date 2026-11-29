"""Scenario 2: Deterministic flaky-test simulation (no randomness or timing races)."""

from __future__ import annotations

import os
from pathlib import Path

STATE_FILE = Path(__file__).resolve().parent.parent / ".flaky_counter"


def test_session_cache_warmup():
    """Fails deterministically on the first attempt, passes on subsequent attempts."""
    if os.environ.get("DEMO_FLAKY_FORCE_FAIL") == "1":
        raise AssertionError("TransientCacheError: cache warmup missed stale entry (forced)")

    attempt = 1
    if STATE_FILE.exists():
        raw = STATE_FILE.read_text(encoding="utf-8").strip()
        if raw.isdigit():
            attempt = int(raw) + 1

    STATE_FILE.write_text(f"{attempt}\n", encoding="utf-8")
    if attempt == 1:
        raise AssertionError(
            "TransientCacheError: session cache warmup missed entry on attempt 1; "
            "expected to succeed on retry"
        )
    assert attempt >= 2
