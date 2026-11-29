"""Tests validating the synthetic demo repository, event fixtures, and failure scenarios."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = ROOT / "demo"
DEMO_REPO = DEMO_DIR / "repo"
EVENTS_DIR = DEMO_DIR / "events"

EXPECTED_EVENTS = {
    "evt-001-regression.json": ("code-regression", "tests/test_order_calc.py"),
    "evt-002-flaky.json": ("flaky", "tests/test_session_cache.py"),
    "evt-003-infra.json": ("infra", "tests/test_external_db.py"),
}


def _run_demo_pytest(test_rel: str, env_overrides: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("DEMO_INFRA_OK", None)
    env.pop("DEMO_FLAKY_FORCE_FAIL", None)
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-m", "pytest", test_rel, "-q"],
        cwd=str(DEMO_REPO),
        env=env,
        capture_output=True,
        text=True,
        shell=False,
    )


@pytest.mark.parametrize("filename,expected", list(EXPECTED_EVENTS.items()))
def test_event_fixtures_are_valid(filename: str, expected: tuple[str, str]):
    _, expected_test = expected
    event_path = EVENTS_DIR / filename
    assert event_path.exists()
    data = json.loads(event_path.read_text(encoding="utf-8"))

    for key in ("event_id", "timestamp", "repo_path", "branch", "commit", "test_command", "log_file", "summary"):
        assert key in data and data[key]

    assert "expected_classification" not in data
    assert (ROOT / data["repo_path"]).is_dir()
    log_path = ROOT / data["log_file"]
    assert log_path.is_file() and log_path.read_text(encoding="utf-8").strip()
    assert expected_test in data["test_command"]


def test_scenario_1_code_regression_reproduces():
    res = _run_demo_pytest("tests/test_order_calc.py")
    assert res.returncode == 1
    assert "2 failed, 3 passed" in res.stdout


def test_scenario_2_flaky_fails_then_passes_and_resets():
    counter = DEMO_REPO / ".flaky_counter"
    if counter.exists():
        counter.unlink()
    try:
        first = _run_demo_pytest("tests/test_session_cache.py")
        assert first.returncode == 1
        assert "TransientCacheError" in first.stdout

        second = _run_demo_pytest("tests/test_session_cache.py")
        assert second.returncode == 0
        assert "1 passed" in second.stdout
    finally:
        if counter.exists():
            counter.unlink()


def test_scenario_3_infra_failure_reproduces():
    failed = _run_demo_pytest("tests/test_external_db.py")
    assert failed.returncode == 1
    assert "ServiceUnavailableError" in failed.stdout

    recovered = _run_demo_pytest("tests/test_external_db.py", {"DEMO_INFRA_OK": "1"})
    assert recovered.returncode == 0
    assert "1 passed" in recovered.stdout
