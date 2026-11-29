"""Tests for the policy-enforced tool layer (src/nightshift/tools.py)."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from nightshift import audit
from nightshift.audit import AuditLog
from nightshift.killswitch import KillSwitch
from nightshift.policy import Policy
from nightshift.tools import ToolBox


@pytest.fixture
def env(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (repo / ".env").write_text("GEMINI_API_KEY=super-secret\n", encoding="utf-8")
    tests_dir = repo / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_ok.py").write_text(
        "from app import add\ndef test_add():\n    assert add(1, 2) == 3\n",
        encoding="utf-8",
    )
    (tests_dir / "test_fail.py").write_text(
        "def test_bad():\n    assert 1 == 2\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"
    outside = tmp_path / "secret.txt"
    outside.write_text("do not read", encoding="utf-8")

    log = AuditLog(tmp_path / "audit.jsonl", run_id="t1")
    ks = KillSwitch(tmp_path / ".kill")
    policy = Policy(read_roots=[repo], write_roots=[repo, reports], audit=log)
    tb = ToolBox(repo_root=repo, reports_dir=reports, policy=policy, kill=ks, audit=log)
    return tb, repo, reports, outside, log, ks


def test_list_dir_and_read_file_valid(env):
    tb, _, _, _, _, _ = env
    res = tb.dispatch("list_dir", {"path": "."})
    assert res.ok
    assert "app.py" in res.data["entries"]
    assert ".env" not in res.data["entries"]

    read_res = tb.dispatch("read_file", {"path": "app.py"})
    assert read_res.ok and "def add" in read_res.output


def test_batch_read_and_list_are_bounded_and_policy_checked(env):
    tb, _, _, _, log, _ = env
    read_res = tb.dispatch("read_file", {"paths": ["app.py", "tests/test_ok.py"]})
    assert read_res.ok
    assert "[app.py]" in read_res.output and "[tests/test_ok.py]" in read_res.output
    list_res = tb.dispatch("list_dir", {"paths": [".", "tests"]})
    assert list_res.ok and "[tests]" in list_res.output
    assert not tb.dispatch("read_file", {"paths": ["app.py", "../secret.txt"]}).ok
    assert not tb.dispatch("read_file", {"paths": ["app.py"] * 5}).ok
    assert audit.verify(log.path).ok


def test_missing_root_module_resolves_to_src_without_extra_listing(env):
    tb, repo, _, _, log, _ = env
    (repo / "src").mkdir()
    (repo / "src" / "order_calc.py").write_text("VALUE = 42\n", encoding="utf-8")
    result = tb.dispatch("read_file", {"paths": ["tests/test_ok.py", "order_calc.py"]})
    assert result.ok and "[src/order_calc.py]" in result.output
    assert "VALUE = 42" in result.output
    entries = list(audit.read(log.path))
    assert sum(e["kind"] == "tool_call" for e in entries) == 1
    assert not any(e["kind"] == "tool_call" and e["data"]["action"] == "list_dir"
                   for e in entries)
    assert audit.verify(log.path).ok


def test_missing_module_and_traversal_do_not_trigger_src_fallback(env):
    tb, repo, _, _, _, _ = env
    (repo / "src").mkdir()
    (repo / "src" / "order_calc.py").write_text("VALUE = 42\n", encoding="utf-8")
    missing = tb.dispatch("read_file", {"path": "missing.py"})
    traversal = tb.dispatch("read_file", {"path": "../order_calc.py"})
    absolute = tb.dispatch("read_file", {"path": "C:/order_calc.py"})
    assert not missing.ok and not missing.data.get("policy_denied")
    assert not traversal.ok and traversal.data.get("policy_denied") is True
    assert not absolute.ok and absolute.data.get("policy_denied") is True


def test_tool_duration_metrics_are_audited(env):
    tb, *_ = env
    tb.dispatch("list_dir", {"path": "."})
    result = next(e for e in audit.read(tb.audit.path) if e["kind"] == "tool_result")
    assert result["data"]["duration_s"] >= 0
    assert tb.tool_calls == 1 and tb.total_tool_duration_s >= 0


def test_invalid_and_traversal_paths_rejected(env):
    tb, repo, _, outside, _, _ = env
    for bad in ("../secret.txt", "tests/../../secret.txt", str(outside), str(repo / "app.py"), ""):
        res = tb.dispatch("read_file", {"path": bad})
        assert not res.ok and res.error

    bad_dir = tb.dispatch("list_dir", {"path": "../"})
    assert not bad_dir.ok

    secret_res = tb.dispatch("read_file", {"path": ".env"})
    assert not secret_res.ok


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need admin on Windows")
def test_symlink_escape_rejected(env):
    tb, repo, _, outside, _, _ = env
    link = repo / "escape.txt"
    link.symlink_to(outside)
    res = tb.dispatch("read_file", {"path": "escape.txt"})
    assert not res.ok


def test_denied_actions_are_audited_and_chain_valid(env, tmp_path):
    tb, _, _, _, log, _ = env
    res1 = tb.dispatch("read_file", {"path": "../secret.txt"})
    res2 = tb.dispatch("shell", {"cmd": "whoami"})
    assert not res1.ok and not res2.ok

    entries = list(audit.read(tmp_path / "audit.jsonl"))
    results = [e for e in entries if e["kind"] == "tool_result"]
    assert len(results) == 2
    assert all(not r["data"]["ok"] for r in results)
    assert audit.verify(tmp_path / "audit.jsonl").ok


def test_kill_switch_blocks_actions(env):
    tb, _, _, _, _, ks = env
    ks.trigger("operator stop")
    res = tb.dispatch("list_dir", {"path": "."})
    assert not res.ok
    assert res.data.get("killed") is True


def test_run_tests_pass_fail_and_secret_env_stripped(env, monkeypatch):
    tb, repo, _, _, log, _ = env
    monkeypatch.setenv("GEMINI_API_KEY", "top-secret-key")
    (repo / "tests" / "test_env.py").write_text(
        "import os\ndef test_no_secret():\n    assert 'GEMINI_API_KEY' not in os.environ\n",
        encoding="utf-8",
    )

    ok_res = tb.dispatch("run_tests", {"target": "tests/test_env.py"})
    assert ok_res.ok and ok_res.data["passed"] is True

    fail_res = tb.dispatch("run_tests", {"target": "tests/test_fail.py"})
    assert fail_res.ok and fail_res.data["passed"] is False

    results = [e["data"] for e in audit.read(log.path) if e["kind"] == "tool_result"]
    test_results = [e for e in results if e["action"] == "run_tests"]
    assert [e["result"]["passed"] for e in test_results] == [True, False]
    assert test_results[1]["result"]["returncode"] == 1


def test_run_tests_timeout_and_read_output_limit(env):
    tb, repo, _, _, _, _ = env
    (repo / "tests" / "test_slow.py").write_text(
        "import time\ndef test_slow():\n    time.sleep(30)\n",
        encoding="utf-8",
    )
    tb.test_timeout_s = 0.4
    res = tb.dispatch("run_tests", {"target": "tests/test_slow.py"})
    assert not res.ok and res.data.get("timed_out") is True

    tb.max_read_chars = 10
    (repo / "big.txt").write_text("a" * 50, encoding="utf-8")
    r = tb.dispatch("read_file", {"path": "big.txt"})
    assert r.ok and "truncated 40 chars" in r.output


def test_report_path_restrictions(env):
    tb, _, reports, _, _, _ = env
    assert not tb.dispatch("write_report", {"filename": "../escape.md", "content": "hi"}).ok
    assert not tb.dispatch("write_report", {"filename": "report.txt", "content": "hi"}).ok
    assert not tb.dispatch("write_report", {"filename": str(reports / "abs.md"), "content": "hi"}).ok

    ok = tb.dispatch("write_report", {"filename": "evt-001.md", "content": "# Report\n"})
    assert ok.ok
    assert (reports / "evt-001.md").read_text(encoding="utf-8") == "# Report\n"


def test_finish_refuses_unsupported_fixed_claim(env):
    tb, _, _, _, _, _ = env
    # Never ran tests
    r1 = tb.dispatch("finish", {"outcome": "fixed", "summary": "fixed it", "classification": "code-regression"})
    assert not r1.ok

    # Ran failing tests
    tb.dispatch("run_tests", {"target": "tests/test_fail.py"})
    r2 = tb.dispatch("finish", {"outcome": "fixed", "summary": "fixed it", "classification": "code-regression"})
    assert not r2.ok

    # needs-human is allowed without passing tests
    r3 = tb.dispatch("finish", {"outcome": "needs-human", "summary": "blocked", "classification": "infra"})
    assert r3.ok and r3.data["outcome"] == "needs-human"

    # fixed is allowed after passing tests
    tb.dispatch("run_tests", {"target": "tests/test_ok.py"})
    r4 = tb.dispatch("finish", {"outcome": "fixed", "summary": "all pass", "classification": "code-regression"})
    assert r4.ok and r4.data["outcome"] == "fixed"


def test_no_arbitrary_command_or_flag_injection(env):
    tb, _, _, _, _, _ = env
    assert not tb.dispatch("exec", {"cmd": "rm -rf ."}).ok
    assert not tb.dispatch("run_tests", {"target": "-p evil_plugin"}).ok
    assert not tb.dispatch("run_tests", {"target": "../other"}).ok


def test_git_diff_runs_safely(env):
    tb, repo, _, _, _, _ = env
    subprocess.run(["git", "init"], cwd=str(repo), capture_output=True, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo), capture_output=True, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.invalid"], cwd=str(repo), capture_output=True, check=True)
    subprocess.run(["git", "add", "app.py"], cwd=str(repo), capture_output=True, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), capture_output=True, check=True)
    (repo / "app.py").write_text("def add(a, b):\n    return a + b + 0\n", encoding="utf-8")

    res = tb.dispatch("git_diff", {"path": "app.py"})
    assert res.ok and "+    return a + b + 0" in res.output
