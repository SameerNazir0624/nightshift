"""Deterministic tests for EventWatcher and CLI watch/run/replay commands."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from nightshift import audit
from nightshift.__main__ import EXIT_ESCALATED, EXIT_INVALID_EVENT, EXIT_OK, main
from nightshift.agent import Event, NightShiftAgent
from nightshift.audit import AuditLog
from nightshift.killswitch import KillSwitch
from nightshift.llm import LLMClient, LLMResponse, Message
from nightshift.watcher import EventWatcher, ProcessedStore
from nightshift.workspace import WorkspaceManager

ROOT = Path(__file__).resolve().parent.parent
DEMO_REPO = ROOT / "demo" / "repo"


class ScriptedProvider:
    name = "scripted"

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    def complete(self, system, messages, **kw) -> LLMResponse:
        if not self._responses:
            raise RuntimeError("ScriptedProvider exhausted")
        return LLMResponse(text=self._responses.pop(0), model="scripted-1", prompt_tokens=10, output_tokens=5)


def _step(thought: str, action: str, args: dict) -> str:
    return json.dumps({"thought": thought, "action": action, "args": args})


def _make_git_repo(path: Path) -> Path:
    shutil.copytree(
        DEMO_REPO,
        path,
        ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", ".flaky_counter"),
    )
    for args in (
        ["init", "-b", "main"],
        ["config", "user.name", "Demo"],
        ["config", "user.email", "demo@example.invalid"],
        ["add", "-A"],
        ["commit", "-m", "init"],
    ):
        subprocess.run(["git", *args], cwd=str(path), capture_output=True, check=True)
    return path


def _write_event(incoming: Path, filename: str, event_id: str, repo: Path, log_path: Path) -> Path:
    ev = incoming / filename
    ev.write_text(
        json.dumps({
            "event_id": event_id,
            "timestamp": "2026-11-29T05:00:00Z",
            "repo_path": str(repo),
            "log_file": str(log_path),
            "summary": "build failed",
        }),
        encoding="utf-8",
    )
    return ev


def _make_watcher(tmp_path: Path, repo: Path, provider, *, kill: KillSwitch | None = None):
    incoming = tmp_path / "incoming"
    incoming.mkdir(exist_ok=True)
    processed = tmp_path / "traces" / "processed.json"
    audit_path = tmp_path / "traces" / "watch.jsonl"
    log = AuditLog(audit_path, run_id="w-test")
    ks = kill or KillSwitch(tmp_path / ".kill")

    def factory(repo_root: Path) -> NightShiftAgent:
        from nightshift.llm import TokenBudget
        mgr = WorkspaceManager(repo_root, tmp_path / "worktrees", kill=ks, audit=log)
        client = LLMClient(provider, TokenBudget(10_000), audit=log, kill=ks)
        return NightShiftAgent(client, mgr, tmp_path / "reports", kill=ks, audit=log)

    watcher = EventWatcher(
        incoming,
        processed,
        allowed_repos=[repo],
        allowed_log_roots=[incoming],
        agent_factory=factory,
        base_dir=tmp_path,
        kill=ks,
        audit=log,
        poll_interval_s=0.05,
    )
    return watcher, incoming, processed, audit_path, ks


def test_valid_event_discovery_and_processing(tmp_path):
    repo = _make_git_repo(tmp_path / "repo")
    prov = ScriptedProvider([
        _step("Escalate", "finish", {"outcome": "needs-human", "classification": "infra", "summary": "db down"})
    ])
    watcher, incoming, processed, audit_path, _ = _make_watcher(tmp_path, repo, prov)
    log_file = incoming / "evt-1.log"
    log_file.write_text("ServiceUnavailableError", encoding="utf-8")
    ev_file = _write_event(incoming, "evt-1.json", "evt-1", repo, log_file)

    results = watcher.poll_once()
    assert len(results) == 1
    assert results[0].event_id == "evt-1"
    assert ev_file.exists()  # never deleted or overwritten
    assert ProcessedStore(processed).contains("evt-1")
    assert audit.verify(audit_path).ok


def test_malformed_json_and_schema_rejection(tmp_path):
    repo = _make_git_repo(tmp_path / "repo")
    watcher, incoming, processed, audit_path, _ = _make_watcher(tmp_path, repo, ScriptedProvider([]))
    (incoming / "bad.json").write_text("{not valid json", encoding="utf-8")
    (incoming / "missing.json").write_text(json.dumps({"event_id": "evt-m"}), encoding="utf-8")

    results = watcher.poll_once()
    assert results == []
    assert not ProcessedStore(processed).contains("evt-m")
    entries = [e for e in audit.read(audit_path) if e["kind"] == "event_rejected"]
    assert len(entries) == 2


def test_path_traversal_and_outside_roots_rejected(tmp_path):
    repo = _make_git_repo(tmp_path / "repo")
    outside_repo = _make_git_repo(tmp_path / "outside_repo")
    outside_log = tmp_path / "outside.log"
    outside_log.write_text("secret", encoding="utf-8")

    watcher, incoming, _, audit_path, _ = _make_watcher(tmp_path, repo, ScriptedProvider([]))
    (incoming / "trav.json").write_text(
        json.dumps({
            "event_id": "evt-trav",
            "timestamp": "2026-11-29T05:00:00Z",
            "repo_path": str(repo),
            "log_file": "../outside.log",
        }),
        encoding="utf-8",
    )
    (incoming / "badrepo.json").write_text(
        json.dumps({
            "event_id": "evt-badrepo",
            "timestamp": "2026-11-29T05:00:00Z",
            "repo_path": str(outside_repo),
            "log_file": str(outside_log),
        }),
        encoding="utf-8",
    )

    assert watcher.poll_once() == []
    rejected = [e for e in audit.read(audit_path) if e["kind"] == "event_rejected"]
    assert len(rejected) == 2


def test_duplicate_id_and_restart_persistence(tmp_path):
    repo = _make_git_repo(tmp_path / "repo")
    prov1 = ScriptedProvider([
        _step("Done", "finish", {"outcome": "needs-human", "classification": "unknown", "summary": "ok"})
    ])
    watcher1, incoming, processed, audit_path, _ = _make_watcher(tmp_path, repo, prov1)
    log_file = incoming / "a.log"
    log_file.write_text("error", encoding="utf-8")
    _write_event(incoming, "01.json", "evt-dup", repo, log_file)
    _write_event(incoming, "02.json", "evt-dup", repo, log_file)

    res1 = watcher1.poll_once()
    assert len(res1) == 1

    # Simulate restart with a new EventWatcher reading same processed.json
    watcher2, _, _, _, _ = _make_watcher(tmp_path, repo, ScriptedProvider([]))
    res2 = watcher2.poll_once()
    assert res2 == []
    assert any(e["kind"] == "event_skipped_duplicate" for e in audit.read(audit_path))


def test_interrupted_processing_does_not_mark_completed(tmp_path):
    repo = _make_git_repo(tmp_path / "repo")
    ks = KillSwitch(tmp_path / ".kill")

    class InterruptingProvider:
        name = "interrupt"

        def complete(self, system, messages, **kw):
            ks.trigger("interrupted")
            return LLMResponse(text="{}", model="x", prompt_tokens=1, output_tokens=1)

    watcher, incoming, processed, _, _ = _make_watcher(tmp_path, repo, InterruptingProvider(), kill=ks)
    log_file = incoming / "int.log"
    log_file.write_text("err", encoding="utf-8")
    ev = _write_event(incoming, "int.json", "evt-int", repo, log_file)

    res = watcher.process_file(ev)
    assert res is not None and res.outcome == "killed"
    assert not ProcessedStore(processed).contains("evt-int")


def test_individual_failure_keeps_watcher_alive(tmp_path):
    repo = _make_git_repo(tmp_path / "repo")
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    processed = tmp_path / "traces" / "processed.json"
    log_file = incoming / "e.log"
    log_file.write_text("err", encoding="utf-8")
    _write_event(incoming, "01-fail.json", "evt-fail", repo, log_file)
    _write_event(incoming, "02-ok.json", "evt-ok", repo, log_file)

    call_n = {"n": 0}

    def factory(repo_root: Path):
        call_n["n"] += 1
        if call_n["n"] == 1:
            raise RuntimeError("boom on first event")
        from nightshift.llm import TokenBudget
        prov = ScriptedProvider([
            _step("Escalate", "finish", {"outcome": "needs-human", "classification": "unknown", "summary": "ok"})
        ])
        mgr = WorkspaceManager(repo_root, tmp_path / "worktrees")
        return NightShiftAgent(LLMClient(prov, TokenBudget(10_000)), mgr, tmp_path / "reports")

    watcher = EventWatcher(
        incoming,
        processed,
        allowed_repos=[repo],
        allowed_log_roots=[incoming],
        agent_factory=factory,
        base_dir=tmp_path,
    )
    results = watcher.poll_once()
    assert len(results) == 1 and results[0].event_id == "evt-ok"
    assert not ProcessedStore(processed).contains("evt-fail")
    assert ProcessedStore(processed).contains("evt-ok")


def test_kill_switch_and_ctrl_c_watch_exit(tmp_path):
    repo = _make_git_repo(tmp_path / "repo")
    watcher, _, _, _, ks = _make_watcher(tmp_path, repo, ScriptedProvider([]))
    ks.trigger("stop")
    assert watcher.watch() == 0

    ks.reset()

    def raise_kb():
        raise KeyboardInterrupt()

    watcher.poll_once = raise_kb  # type: ignore[method-assign]
    assert watcher.watch() == 0


def test_cli_replay_run_watch_and_exit_codes(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    repo = _make_git_repo(tmp_path / "repo")
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    log_file = incoming / "evt-cli.log"
    log_file.write_text("assert 980 == 800", encoding="utf-8")
    ev_file = _write_event(incoming, "evt-cli.json", "evt-cli", repo, log_file)

    fix_patch = (
        "diff --git a/src/order_calc.py b/src/order_calc.py\n"
        "--- a/src/order_calc.py\n"
        "+++ b/src/order_calc.py\n"
        "@@ -16,4 +16,4 @@ def apply_discount(price_cents: int, discount_pct: int) -> int:\n"
        '         raise ValueError("price_cents must be non-negative")\n'
        '     if not 0 <= discount_pct <= 100:\n'
        '         raise ValueError("discount_pct must be between 0 and 100")\n'
        "-    return price_cents - discount_pct\n"
        "+    return price_cents - (price_cents * discount_pct) // 100\n"
    )
    cassette = tmp_path / "cassette.jsonl"
    cassette.write_text(
        "\n".join([
            json.dumps({"text": _step("Classify", "classify", {"classification": "code-regression"}), "model": "m", "prompt_tokens": 5, "output_tokens": 5}),
            json.dumps({"text": _step("Patch", "apply_patch", {"patch": fix_patch}), "model": "m", "prompt_tokens": 5, "output_tokens": 5}),
            json.dumps({"text": _step("Test", "run_tests", {"target": "tests/test_order_calc.py"}), "model": "m", "prompt_tokens": 5, "output_tokens": 5}),
            json.dumps({"text": _step("Finish", "finish", {"outcome": "fixed", "classification": "code-regression", "summary": "fixed"}), "model": "m", "prompt_tokens": 5, "output_tokens": 5}),
        ]) + "\n",
        encoding="utf-8",
    )

    rc = main([
        "replay", str(ev_file),
        "--cassette", str(cassette),
        "--repo", str(repo),
        "--log-root", str(incoming),
        "--workspaces", str(tmp_path / "wt"),
        "--reports", str(tmp_path / "rep"),
        "--traces", str(tmp_path / "tr"),
        "--processed", str(tmp_path / "tr" / "processed.json"),
        "--sentinel", str(tmp_path / ".kill"),
    ])
    assert rc == EXIT_OK

    # Escalation exit code
    esc_ev = _write_event(incoming, "evt-esc.json", "evt-esc", repo, log_file)
    esc_cassette = tmp_path / "esc.jsonl"
    esc_cassette.write_text(
        json.dumps({"text": _step("Escalate", "finish", {"outcome": "needs-human", "classification": "infra", "summary": "down"}), "model": "m", "prompt_tokens": 5, "output_tokens": 5}) + "\n",
        encoding="utf-8",
    )
    rc_esc = main([
        "replay", str(esc_ev),
        "--cassette", str(esc_cassette),
        "--repo", str(repo),
        "--log-root", str(incoming),
        "--workspaces", str(tmp_path / "wt"),
        "--reports", str(tmp_path / "rep"),
        "--traces", str(tmp_path / "tr"),
        "--processed", str(tmp_path / "tr" / "processed.json"),
        "--sentinel", str(tmp_path / ".kill"),
    ])
    assert rc_esc == EXIT_ESCALATED

    # Invalid event exit code
    bad_ev = incoming / "bad.json"
    bad_ev.write_text("{bad", encoding="utf-8")
    rc_bad = main([
        "replay", str(bad_ev),
        "--cassette", str(esc_cassette),
        "--repo", str(repo),
        "--traces", str(tmp_path / "tr"),
        "--processed", str(tmp_path / "tr" / "processed.json"),
        "--sentinel", str(tmp_path / ".kill"),
    ])
    assert rc_bad == EXIT_INVALID_EVENT

    # Watch --once exits cleanly with 0
    monkeypatch.setenv("LLM_PROVIDER", "replay")
    monkeypatch.setenv("LLM_CASSETTE", str(esc_cassette))
    rc_watch = main([
        "watch", "--once",
        "--incoming", str(tmp_path / "empty_incoming"),
        "--repo", str(repo),
        "--workspaces", str(tmp_path / "wt"),
        "--reports", str(tmp_path / "rep"),
        "--traces", str(tmp_path / "tr"),
        "--processed", str(tmp_path / "tr" / "processed.json"),
        "--sentinel", str(tmp_path / ".kill"),
    ])
    assert rc_watch == EXIT_OK
