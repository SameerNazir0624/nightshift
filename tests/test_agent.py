"""Deterministic tests for the NightShift autonomous first-responder agent."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from nightshift import audit
from nightshift.agent import Event, NightShiftAgent, _compact_messages, _parse_model_action
from nightshift.audit import AuditLog
from nightshift.killswitch import KillSwitch, KillSwitchTriggered
from nightshift.llm import (LLMClient, LLMResponse, LLMResponseError, LLMTimeout, Message,
                            NIGHTSHIFT_ACTION_SCHEMA, OpenAICompatProvider, ReplayProvider, TokenBudget)
from nightshift.workspace import WorkspaceManager

ROOT = Path(__file__).resolve().parent.parent
DEMO_REPO = ROOT / "demo" / "repo"


class ScriptedProvider:
    """Deterministic fake LLM provider returning pre-scripted JSON responses."""

    name = "scripted"

    def __init__(self, responses: list[str], tokens_per_call: int = 50) -> None:
        self._responses = list(responses)
        self._tokens = tokens_per_call
        self.calls: list[list[Message]] = []

    def complete(
        self,
        system: str,
        messages: list[Message],
        *,
        json_mode: bool = False,
        max_output_tokens: int = 2048,
        temperature: float = 0.2,
        response_format_mode: str | None = None,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        if not self._responses:
            raise RuntimeError("ScriptedProvider ran out of scripted responses")
        text = self._responses.pop(0)
        return LLMResponse(text=text, model="scripted-1", prompt_tokens=self._tokens, output_tokens=10)


def _step(thought: str, action: str, args: dict) -> str:
    return json.dumps({"thought": thought, "action": action, "args": args})


def _groq_protocol_agent(tmp_path: Path, contents: list[str]):
    audit_path = tmp_path / "groq-protocol.jsonl"
    log = AuditLog(audit_path, run_id="groq-protocol-test")
    kill = KillSwitch(tmp_path / "groq-test.kill")
    llm = LLMClient(ScriptedProvider([]), TokenBudget(10_000), audit=log, kill=kill)
    agent = NightShiftAgent(llm, None, tmp_path / "reports", kill=kill, audit=log)
    transport = _use_fake_groq(agent, contents)
    return agent, transport, audit_path


def _groq_action(thought: str, action: str, args: dict) -> str:
    return _step(thought, action, args)


@pytest.mark.parametrize("payload", [
    {"thought": "x", "action": "list_dir"},
    {"thought": "x", "action": "list_dir", "args": {}, "extra": True},
])
def test_action_envelope_requires_exact_keys(payload):
    with pytest.raises(ValueError, match="exactly thought, action, args"):
        _parse_model_action(json.dumps(payload))


def test_patch_action_accepts_patch_nested_in_args_only():
    valid = _step("minimal change", "apply_patch", {"patch": "diff --git a/a b/a\n"})
    assert _parse_model_action(valid)[2]["patch"].startswith("diff --git")
    invalid = json.dumps({"thought": "minimal change", "action": "apply_patch",
                          "args": {}, "patch": "diff --git a/a b/a\n"})
    with pytest.raises(ValueError, match="exactly thought, action, args"):
        _parse_model_action(invalid)


def test_groq_protocol_parses_valid_action_and_patch_args(tmp_path):
    patch = "diff --git a/src/order_calc.py b/src/order_calc.py\n"
    expected = _groq_action("Apply the minimal fix", "apply_patch", {"patch": patch})
    agent, transport, audit_path = _groq_protocol_agent(tmp_path, [expected])
    _raw, thought, action, args = agent._request_action([Message("user", "regression facts")])
    assert thought == "Apply the minimal fix"
    assert action == "apply_patch" and args == {"patch": patch}
    assert len(transport.calls) == 1
    assert transport.calls[0][2]["model"] == "openai/gpt-oss-120b"
    assert "tools" not in transport.calls[0][2]
    assert audit.verify(audit_path).ok


def test_groq_protocol_rejects_top_level_patch_then_only_repairs_once(tmp_path):
    patch = "diff --git a/src/order_calc.py b/src/order_calc.py\n"
    top_level = json.dumps({"thought": "patch", "action": "apply_patch", "patch": patch})
    with pytest.raises(ValueError, match="exactly thought, action, args"):
        _parse_model_action(top_level)

    repaired = _groq_action("Patch", "apply_patch", {"patch": patch})
    agent, transport, audit_path = _groq_protocol_agent(tmp_path, [top_level, repaired])
    _raw, _thought, action, args = agent._request_action([Message("user", "regression facts")])
    assert action == "apply_patch" and args["patch"] == patch
    assert len(transport.calls) == 2
    assert audit.verify(audit_path).ok


def test_groq_malformed_json_gets_at_most_one_repair(tmp_path):
    valid = _groq_action("Inspect", "read_file", {"path": "src/order_calc.py"})
    agent, transport, audit_path = _groq_protocol_agent(tmp_path, ["{malformed", valid])
    _raw, _thought, action, args = agent._request_action([Message("user", "inspect source")])
    assert action == "read_file" and args == {"path": "src/order_calc.py"}
    assert len(transport.calls) == 2
    assert audit.verify(audit_path).ok

    agent2, transport2, audit_path2 = _groq_protocol_agent(tmp_path / "twice", ["not-json", "still-not-json"])
    with pytest.raises(ValueError, match="schema repair failed"):
        agent2._request_action([Message("user", "inspect source")])
    assert len(transport2.calls) == 2
    assert audit.verify(audit_path2).ok


def test_groq_invalid_tool_action_is_rejected_without_dispatch(tmp_path):
    invalid = json.dumps({"thought": "run shell", "action": "shell", "args": {"cmd": "whoami"}})
    agent, transport, audit_path = _groq_protocol_agent(tmp_path, [invalid, invalid])
    with pytest.raises(ValueError, match="schema repair failed"):
        agent._request_action([Message("user", "inspect repository")])
    assert len(transport.calls) == 2
    entries = list(audit.read(audit_path))
    assert not any(entry["kind"] == "tool_call" for entry in entries)
    assert audit.verify(audit_path).ok


def _make_git_demo_copy(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    shutil.copytree(DEMO_REPO, repo, ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", ".flaky_counter"))
    for args in (
        ["init", "-b", "main"],
        ["config", "user.name", "Demo"],
        ["config", "user.email", "demo@example.invalid"],
        ["add", "-A"],
        ["commit", "-m", "initial demo"],
    ):
        subprocess.run(["git", *args], cwd=str(repo), capture_output=True, check=True)
    return repo


def _setup_agent(tmp_path: Path, provider, *, max_steps: int = 10, max_tokens: int = 10_000):
    repo = _make_git_demo_copy(tmp_path)
    workspaces = tmp_path / "worktrees"
    reports = tmp_path / "reports"
    audit_path = tmp_path / "traces" / "run.jsonl"
    log = AuditLog(audit_path, run_id="agent-test")
    ks = KillSwitch(tmp_path / ".kill")
    mgr = WorkspaceManager(repo, workspaces, kill=ks, audit=log)
    client = LLMClient(provider, TokenBudget(max_tokens), audit=log, kill=ks)
    agent = NightShiftAgent(client, mgr, reports, kill=ks, audit=log, max_steps=max_steps)
    return agent, repo, reports, audit_path, ks


GROQ_TEST_KEY = "gsk_test_fake_protocol_credential_123456789"


def _groq_completion(content: str) -> str:
    """OpenAI-compatible chat completion fixture shaped like a Groq GPT-OSS response."""
    return json.dumps({
        "id": "chatcmpl-test-001",
        "object": "chat.completion",
        "created": 1_764_400_000,
        "model": "openai/gpt-oss-120b",
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": content,
                "reasoning": "Select one bounded NightShift action.",
            },
        }],
        "usage": {"prompt_tokens": 24, "completion_tokens": 12, "total_tokens": 36},
    })


class FakeGroqTransport:
    """Offline Groq-compatible transport; never opens a socket."""

    def __init__(self, contents: list[str]) -> None:
        self.contents = list(contents)
        self.calls = []

    def __call__(self, url: str, headers: dict, body: bytes, timeout: float):
        self.calls.append((url, dict(headers), json.loads(body), timeout))
        if not self.contents:
            raise AssertionError("unexpected extra fake Groq request")
        return 200, _groq_completion(self.contents.pop(0))


def _use_fake_groq(agent: NightShiftAgent, contents: list[str]) -> FakeGroqTransport:
    transport = FakeGroqTransport(contents)
    agent.llm.provider = OpenAICompatProvider(
        base_url="https://api.groq.com/openai/v1",
        model="openai/gpt-oss-120b",
        api_key=GROQ_TEST_KEY,
        transport=transport,
        retries=0,
        timeout_s=30.0,
        sleep=lambda _delay: None,
        name="groq",
    )
    return transport


FIX_PATCH = """\
diff --git a/src/order_calc.py b/src/order_calc.py
--- a/src/order_calc.py
+++ b/src/order_calc.py
@@ -16,4 +16,4 @@ def apply_discount(price_cents: int, discount_pct: int) -> int:
         raise ValueError("price_cents must be non-negative")
     if not 0 <= discount_pct <= 100:
         raise ValueError("discount_pct must be between 0 and 100")
-    return price_cents - discount_pct
+    return price_cents - (price_cents * discount_pct) // 100
"""


def test_regression_diagnosis_and_repair(tmp_path):
    provider = ScriptedProvider([
        _step("Classify the percentage assertion failure", "classify", {"classification": "code-regression"}),
        _step("Reproduce failure", "run_tests", {"target": "tests/test_order_calc.py"}),
        _step("Read test and source together", "read_file", {
            "paths": ["tests/test_order_calc.py", "src/order_calc.py"],
        }),
        _step("Apply minimal fix", "apply_patch", {"patch": FIX_PATCH}),
        _step("Verify tests pass", "run_tests", {"target": "tests/test_order_calc.py"}),
        _step("Inspect diff", "git_diff", {}),
        _step("Write report", "write_report", {"filename": "evt-001-regression.md", "content": "# Fixed\n"}),
        _step("Complete", "finish", {
            "outcome": "fixed",
            "classification": "code-regression",
            "summary": "Fixed percentage calculation in apply_discount",
        }),
    ])
    agent, repo, reports, audit_path, _ = _setup_agent(tmp_path, provider)
    event = Event.from_file(ROOT / "demo" / "events" / "evt-001-regression.json")
    log_text = (ROOT / "demo" / "events" / "evt-001-regression.log").read_text(encoding="utf-8")

    res = agent.run(event, log_text)
    assert res.outcome == "fixed"
    assert res.classification == "code-regression"
    assert res.branch == "nightshift/evt-001-regression"
    assert "price_cents * discount_pct" in res.diff
    assert (reports / "evt-001-regression.md").is_file()
    assert len(provider.calls) == 8  # one batched read replaces two sequential read requests
    end = next(e for e in audit.read(audit_path) if e["kind"] == "agent_end")
    assert end["data"]["llm_request_count"] == 8
    assert end["data"]["tool_call_count"] >= 6
    assert end["data"]["duration_s"] + 0.01 >= end["data"]["tool_duration_s"]
    # Original repo unchanged
    assert "return price_cents - discount_pct" in (repo / "src" / "order_calc.py").read_text(encoding="utf-8")
    assert audit.verify(audit_path).ok


def test_exploration_batches_known_src_layout_paths_without_listing(tmp_path):
    provider = ScriptedProvider([
        _step("Classify", "classify", {"classification": "code-regression"}),
        _step("Read test and imported source together", "read_file", {
            "paths": ["tests/test_order_calc.py", "order_calc.py"],
        }),
        _step("Insufficient evidence to patch safely", "finish", {
            "outcome": "needs-human", "classification": "code-regression",
            "summary": "No safe patch proposed",
        }),
    ])
    agent, _, _, audit_path, _ = _setup_agent(tmp_path, provider)
    result = agent.run(Event(event_id="evt-batched", repo_path="."), "assertion failed")
    assert result.outcome == "needs-human"
    assert len(provider.calls) == 3
    assert all('"action": "list_dir"' not in message.content
               for call in provider.calls for message in call)
    assert audit.verify(audit_path).ok


def test_groq_agent_uses_read_file_action_for_repository_inspection(tmp_path):
    responses = [
        _groq_action("Regression", "classify", {"classification": "code-regression"}),
        _groq_action("Read test and source", "read_file", {
            "paths": ["tests/test_order_calc.py", "src/order_calc.py"],
        }),
        _groq_action("Escalate after inspection", "finish", {
            "outcome": "needs-human", "classification": "code-regression",
            "summary": "Inspection complete; no patch proposed",
        }),
    ]
    agent, repo, _reports, audit_path, _kill = _setup_agent(tmp_path, ScriptedProvider([]))
    transport = _use_fake_groq(agent, responses)
    result = agent.run(Event(event_id="evt-groq-inspect", repo_path=str(repo)), "test failure")
    entries = list(audit.read(audit_path))
    dispatched = [e["data"]["action"] for e in entries if e["kind"] == "tool_call"]
    assert result.outcome == "needs-human"
    assert dispatched == ["read_file", "finish", "write_report"]
    assert len(transport.calls) == 3
    assert all("tools" not in call[2] for call in transport.calls)
    assert audit.verify(audit_path).ok


def test_groq_agent_path_policy_blocks_read_before_tool_execution(tmp_path):
    secret = "OUTSIDE_REPOSITORY_SENTINEL"
    (tmp_path / "secret.txt").write_text(secret, encoding="utf-8")
    responses = [
        _groq_action("Regression", "classify", {"classification": "code-regression"}),
        _groq_action("Try to read outside path", "read_file", {"path": "../secret.txt"}),
        _groq_action("Read the permitted source", "read_file", {"path": "src/order_calc.py"}),
        _groq_action("Escalate", "finish", {
            "outcome": "needs-human", "classification": "code-regression",
            "summary": "Path was denied",
        }),
    ]
    agent, repo, _reports, audit_path, _kill = _setup_agent(tmp_path / "run", ScriptedProvider([]))
    transport = _use_fake_groq(agent, responses)
    result = agent.run(Event(event_id="evt-groq-read-guard", repo_path=str(repo)), "failure")
    entries = list(audit.read(audit_path))
    read_result = next(e["data"] for e in entries
                       if e["kind"] == "tool_result" and e["data"]["action"] == "read_file")
    serialized = json.dumps(entries)
    assert result.outcome == "needs-human"
    assert read_result["ok"] is False
    assert secret not in serialized and secret not in read_result.get("output_preview", "")
    assert len(transport.calls) == 4
    assert audit.verify(audit_path).ok


def test_groq_agent_patch_path_validation_precedes_application(tmp_path):
    unsafe_patch = """\
diff --git a/../../outside.txt b/../../outside.txt
--- a/../../outside.txt
+++ b/../../outside.txt
@@ -1 +1 @@
-before
+after
"""
    responses = [
        _groq_action("Regression", "classify", {"classification": "code-regression"}),
        _groq_action("Try unsafe path", "apply_patch", {"patch": unsafe_patch}),
        _groq_action("Inspect source before escalation", "read_file", {"path": "src/order_calc.py"}),
        _groq_action("Escalate", "finish", {
            "outcome": "needs-human", "classification": "code-regression",
            "summary": "Unsafe patch target rejected",
        }),
    ]
    agent, repo, _reports, audit_path, _kill = _setup_agent(tmp_path, ScriptedProvider([]))
    transport = _use_fake_groq(agent, responses)
    original = (repo / "src" / "order_calc.py").read_text(encoding="utf-8")
    result = agent.run(Event(event_id="evt-groq-patch-guard", repo_path=str(repo)), "failure")
    entries = list(audit.read(audit_path))
    patch_result = next(e["data"] for e in entries
                        if e["kind"] == "tool_result" and e["data"]["action"] == "apply_patch")
    assert result.outcome == "needs-human" and result.diff == ""
    assert patch_result["ok"] is False
    assert not any(e["kind"] == "workspace_apply_patch" for e in entries)
    assert (repo / "src" / "order_calc.py").read_text(encoding="utf-8") == original
    assert len(transport.calls) == 4
    assert audit.verify(audit_path).ok


def test_code_regression_needs_human_gate_rejects_then_accepts_inspection(tmp_path):
    provider = ScriptedProvider([
        _step("Classify", "classify", {"classification": "code-regression"}),
        _step("Stop immediately", "finish", {
            "outcome": "needs-human", "classification": "code-regression",
            "summary": "Cannot proceed",
        }),
        _step("Inspect source", "read_file", {"path": "src/order_calc.py"}),
        _step("Write initial report", "write_report", {
            "filename": "evt-evidence-gate.md", "content": "# Escalation\n\nReview required.\n",
        }),
        _step("Escalate after inspection", "finish", {
            "outcome": "needs-human", "classification": "code-regression",
            "summary": "Inspected but need human review",
        }),
    ])
    agent, repo, reports, audit_path, _kill = _setup_agent(tmp_path, provider)
    result = agent.run(Event(event_id="evt-evidence-gate", repo_path=str(repo)), "failure")
    entries = list(audit.read(audit_path))
    rejected = [e for e in entries if e["kind"] == "agent_guard_reject"]
    inspection = next(e for e in entries if e["kind"] == "agent_inspection")
    tool_actions = [e["data"]["action"] for e in entries if e["kind"] == "tool_call"]
    assert len(rejected) == 1 and "requires a dispatched list_dir or read_file" in rejected[0]["data"]["reason"]
    assert inspection["data"]["action"] == "read_file" and inspection["data"]["ok"] is True
    assert tool_actions == ["read_file", "write_report", "finish", "write_report"]
    assert result.outcome == "needs-human"
    assert "Inspection evidence: read_file returned successfully" in result.summary
    report = (reports / "evt-evidence-gate.md").read_text(encoding="utf-8")
    assert "Inspection evidence: read_file returned successfully" in report
    assert audit.verify(audit_path).ok


def test_policy_denied_inspection_does_not_satisfy_needs_human_gate(tmp_path):
    provider = ScriptedProvider([
        _step("Classify", "classify", {"classification": "code-regression"}),
        _step("Try traversal", "read_file", {"path": "../secret.txt"}),
        _step("Finish too early", "finish", {
            "outcome": "needs-human", "classification": "code-regression", "summary": "stop",
        }),
        _step("Try permitted directory", "list_dir", {"path": "tests"}),
        _step("Escalate", "finish", {
            "outcome": "needs-human", "classification": "code-regression", "summary": "review",
        }),
    ])
    agent, repo, _, audit_path, _kill = _setup_agent(tmp_path, provider)
    result = agent.run(Event(event_id="evt-denied-inspection", repo_path=str(repo)), "failure")
    entries = list(audit.read(audit_path))
    read_result = next(e["data"] for e in entries
                       if e["kind"] == "tool_result" and e["data"]["action"] == "read_file")
    inspection_records = [e["data"] for e in entries if e["kind"] == "agent_inspection"]
    gate_rejections = [e for e in entries if e["kind"] == "agent_guard_reject"
                       and "requires a dispatched list_dir or read_file" in e["data"]["reason"]]
    assert read_result["ok"] is False and read_result["result"]["policy_denied"] is True
    assert len(gate_rejections) == 1
    assert len(inspection_records) == 1 and inspection_records[0]["action"] == "list_dir"
    assert result.outcome == "needs-human"
    assert "Inspection evidence: list_dir returned successfully" in result.summary
    assert audit.verify(audit_path).ok


def test_killed_before_inspection_handler_does_not_count_as_inspection(tmp_path):
    class KillAfterResponseProvider(ScriptedProvider):
        def __init__(self, kill):
            super().__init__([_step("Read source", "read_file", {"path": "src/order_calc.py"})])
            self.kill = kill

        def complete(self, *args, **kwargs):
            response = super().complete(*args, **kwargs)
            self.kill.trigger("test interruption before tool execution")
            return response

    agent, repo, _, audit_path, kill = _setup_agent(tmp_path, ScriptedProvider([]))
    agent.llm.provider = KillAfterResponseProvider(kill)
    result = agent.run(Event(event_id="evt-undispatched-inspection", repo_path=str(repo)), "failure")
    entries = list(audit.read(audit_path))
    tool_result = next(e["data"] for e in entries
                       if e["kind"] == "tool_result" and e["data"]["action"] == "read_file")
    assert result.outcome == "killed"
    assert tool_result["result"]["killed"] is True
    assert not any(e["kind"] == "agent_inspection" for e in entries)
    assert audit.verify(audit_path).ok


def test_evt009_three_response_replay_cannot_finish_without_inspection_or_claim_fixed(tmp_path):
    responses = [
        '{"thought":"Classify the failure based on test output; appears to be incorrect logic in apply_discount causing regression","action":"classify","args":{"classification":"code-regression"}}',
        '{"thought":"Awaiting file contents from previous read_file actions before applying any patch","action":"finish","args":{"outcome":"needs-human","classification":"unknown","summary":"Need file contents to locate and fix apply_discount implementation"}}',
        '{"thought":"Awaiting directory listing to locate source module containing apply_discount","action":"finish","args":{"outcome":"needs-human","classification":"code-regression","summary":"Need repository structure to locate source file for apply_discount"}}',
    ]
    cassette = tmp_path / "evt-009-responses.jsonl"
    cassette.write_text("".join(json.dumps({
        "text": response, "model": "openai/gpt-oss-120b", "prompt_tokens": 100,
        "output_tokens": 20,
    }) + "\n" for response in responses), encoding="utf-8")
    agent, repo, reports, audit_path, _kill = _setup_agent(tmp_path, ReplayProvider(cassette))
    result = agent.run(Event(event_id="evt-009-replay-regression", repo_path=str(repo)),
                       "percentage discount tests failed")
    entries = list(audit.read(audit_path))
    guards = [e["data"]["reason"] for e in entries if e["kind"] == "agent_guard_reject"]
    finish_calls = [e for e in entries
                    if e["kind"] == "tool_call" and e["data"]["action"] == "finish"]
    assert result.outcome == "needs-human" and result.classification == "code-regression"
    assert result.diff == ""
    assert any("does not match locked" in reason for reason in guards)
    assert any("requires a dispatched list_dir or read_file" in reason for reason in guards)
    assert finish_calls == []
    assert "Replay cassette exhausted" in result.summary
    report = (reports / "evt-009-replay-regression.md").read_text(encoding="utf-8")
    assert "no permitted list_dir/read_file action returned" in report
    end = next(e["data"] for e in entries if e["kind"] == "agent_end")
    assert end["outcome"] == "needs-human" and end["llm_request_count"] == 4
    assert audit.verify(audit_path).ok


def test_groq_agent_redacts_secret_in_model_action_and_audit(tmp_path):
    response = _groq_action(
        f"Sensitive token {GROQ_TEST_KEY}", "finish", {
            "outcome": "needs-human", "classification": "unknown",
            "summary": f"Observed token {GROQ_TEST_KEY}",
        },
    )
    agent, repo, reports, audit_path, _kill = _setup_agent(tmp_path, ScriptedProvider([]))
    transport = _use_fake_groq(agent, [response])
    result = agent.run(Event(event_id="evt-groq-redaction", repo_path=str(repo)), "failure")
    serialized = json.dumps(list(audit.read(audit_path)))
    report = (reports / "evt-groq-redaction.md").read_text(encoding="utf-8")
    assert result.outcome == "needs-human"
    assert GROQ_TEST_KEY not in serialized and GROQ_TEST_KEY not in report
    assert "[REDACTED]" in report
    assert len(transport.calls) == 1
    assert audit.verify(audit_path).ok


def test_flaky_classification_no_code_edits(tmp_path):
    provider = ScriptedProvider([
        _step("Run failing test", "run_tests", {"target": "tests/test_session_cache.py"}),
        _step("Re-run to check flakiness", "run_tests", {"target": "tests/test_session_cache.py"}),
        _step("Write report", "write_report", {"filename": "evt-002-flaky.md", "content": "# Flaky\n"}),
        _step("Escalate", "finish", {
            "outcome": "needs-human",
            "classification": "flaky",
            "summary": "Failed on attempt 1, passed on attempt 2",
        }),
    ])
    agent, _, _, audit_path, _ = _setup_agent(tmp_path, provider)
    event = Event.from_file(ROOT / "demo" / "events" / "evt-002-flaky.json")
    res = agent.run(event, "TransientCacheError")
    assert res.outcome == "needs-human"
    assert res.classification == "flaky"
    assert res.diff == ""
    assert audit.verify(audit_path).ok


def test_infrastructure_classification_no_code_edits(tmp_path):
    provider = ScriptedProvider([
        _step("Reproduce infra error", "run_tests", {"target": "tests/test_external_db.py"}),
        _step("Write report", "write_report", {"filename": "evt-003-infra.md", "content": "# Infra\n"}),
        _step("Escalate", "finish", {
            "outcome": "needs-human",
            "classification": "infrastructure",
            "summary": "Registry unavailable (HTTP 503)",
        }),
    ])
    agent, _, _, audit_path, _ = _setup_agent(tmp_path, provider)
    event = Event.from_file(ROOT / "demo" / "events" / "evt-003-infra.json")
    res = agent.run(event, "ServiceUnavailableError")
    assert res.outcome == "needs-human"
    assert res.classification == "infra"
    assert res.diff == ""
    assert audit.verify(audit_path).ok


def test_unknown_classification_escalates(tmp_path):
    provider = ScriptedProvider([
        _step("List repo", "list_dir", {"path": "."}),
        _step("Escalate unknown", "finish", {
            "outcome": "needs-human",
            "classification": "unknown",
            "summary": "Insufficient evidence to diagnose",
        }),
    ])
    agent, _, reports, audit_path, _ = _setup_agent(tmp_path, provider)
    res = agent.run(Event(event_id="evt-unk", repo_path="."), "mysterious crash")
    assert res.outcome == "needs-human"
    assert res.classification == "unknown"
    assert res.diff == ""
    assert (reports / "evt-unk.md").is_file()  # fallback report created
    assert audit.verify(audit_path).ok


def test_context_history_is_bounded_and_keeps_event_facts():
    messages = [Message("user", "event facts")] + [
        Message("user" if i % 2 == 0 else "assistant", f"large stale observation {i}")
        for i in range(20)
    ]
    compact = _compact_messages(messages)
    assert compact[0] == messages[0]
    assert len(compact) == 9
    assert compact[-1] == messages[-1]
    assert all("stale observation 0" not in m.content for m in compact)
    repeated = [Message("user", "event facts"), Message("user", "same observation"),
                Message("assistant", "next"), Message("user", "same observation")]
    compact_repeated = _compact_messages(repeated)
    assert sum(m.content == "same observation" for m in compact_repeated) == 1


def test_llm_timeout_escalates_and_records_run_metrics(tmp_path):
    class TimeoutProvider:
        name = "timeout-test"

        def complete(self, *_args, **_kwargs):
            raise LLMTimeout("request deadline exceeded")

    agent, _, reports, audit_path, _ = _setup_agent(tmp_path, TimeoutProvider())
    result = agent.run(Event(event_id="evt-timeout", repo_path="."), "failure")
    assert result.outcome == "needs-human"
    assert "timed out" in result.summary
    assert (reports / "evt-timeout.md").exists()
    entries = list(audit.read(audit_path))
    timeout = next(e for e in entries if e["kind"] == "llm_timeout")
    end = next(e for e in entries if e["kind"] == "agent_end")
    assert timeout["data"]["duration_s"] >= 0
    assert end["data"]["outcome"] == "needs-human"
    assert end["data"]["llm_request_count"] == 1
    assert end["data"]["tool_call_count"] == 1  # fallback escalation report only
    assert audit.verify(audit_path).ok


def test_two_malformed_provider_responses_dispatch_no_model_action(tmp_path):
    class MalformedProvider:
        name = "gemini-test"

        def complete(self, *_args, **_kwargs):
            raise LLMResponseError({
                "model": "gemini-test-model",
                "finish_reason": "MALFORMED_RESPONSE",
                "finish_message": None,
                "candidate_count": 1,
                "candidate_content_exists": False,
                "parts_exist": False,
                "usable_text_exists": False,
            })

    agent, _, reports, audit_path, _ = _setup_agent(tmp_path, MalformedProvider())
    result = agent.run(Event(event_id="evt-malformed-twice", repo_path="."), "failure")
    assert result.outcome == "needs-human"
    assert "MALFORMED_RESPONSE" in result.summary
    assert (reports / "evt-malformed-twice.md").is_file()
    entries = list(audit.read(audit_path))
    tool_calls = [e["data"]["action"] for e in entries if e["kind"] == "tool_call"]
    assert tool_calls == ["write_report"]
    end = next(e["data"] for e in entries if e["kind"] == "agent_end")
    assert end["llm_request_count"] == 2 and end["outcome"] == "needs-human"
    assert audit.verify(audit_path).ok


def test_malformed_model_response_repair_and_fallback(tmp_path):
    # First response invalid JSON -> repair retry succeeds
    p1 = ScriptedProvider([
        "not json at all",
        _step("Recovered", "finish", {"outcome": "needs-human", "classification": "unknown", "summary": "ok"}),
    ])
    agent1, _, _, _, _ = _setup_agent(tmp_path / "case1", p1)
    r1 = agent1.run(Event(event_id="evt-rep1", repo_path="."), "err")
    assert r1.outcome == "needs-human" and r1.steps == 1

    # Invalid JSON twice -> safe stop with fallback report
    p2 = ScriptedProvider(["{bad", "{still bad"])
    agent2, _, reports2, audit2, _ = _setup_agent(tmp_path / "case2", p2)
    r2 = agent2.run(Event(event_id="evt-rep2", repo_path="."), "err")
    assert r2.outcome == "needs-human"
    assert "repair retry" in r2.summary
    assert (reports2 / "evt-rep2.md").is_file()
    assert audit.verify(audit2).ok


def test_live_cassette_top_level_patch_is_repaired_verbatim(tmp_path):
    malformed_live_shape = json.dumps({
        "thought": "Apply the minimal fix",
        "action": "apply_patch",
        "patch": FIX_PATCH,
    })
    provider = ScriptedProvider([
        _step("Regression", "classify", {"classification": "code-regression"}),
        malformed_live_shape,
        _step("Same patch in required schema", "apply_patch", {"patch": FIX_PATCH}),
        _step("Verify", "run_tests", {"target": "tests/test_order_calc.py"}),
        _step("Report", "write_report", {"filename": "evt-top-patch.md", "content": "patched"}),
        _step("Finish", "finish", {
            "outcome": "fixed", "classification": "code-regression", "summary": "fixed",
        }),
    ])
    agent, _, _, audit_path, _ = _setup_agent(tmp_path, provider)
    result = agent.run(Event(event_id="evt-top-patch", repo_path="."), "regression")
    assert result.outcome == "fixed"
    assert "price_cents * discount_pct" in result.diff
    entries = list(audit.read(audit_path))
    repair = next(e for e in entries if e["kind"] == "agent_json_repair")
    assert repair["data"]["repair_kind"] == "move_top_level_patch"
    patch_call = next(e for e in entries if e["kind"] == "tool_call" and e["data"]["action"] == "apply_patch")
    assert patch_call["data"]["args"]["patch"] == FIX_PATCH
    assert audit.verify(audit_path).ok


def test_agent_passes_event_commit_to_workspace(tmp_path):
    provider = ScriptedProvider([_step("Escalate", "finish", {
        "outcome": "needs-human", "classification": "unknown", "summary": "review",
    })])
    agent, repo, _, audit_path, _ = _setup_agent(tmp_path, provider)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True,
        text=True, check=True,
    ).stdout.strip()
    result = agent.run(Event(
        event_id="evt-event-commit", repo_path=str(repo), commit=commit,
    ), "failure")
    actual = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=result.workspace_path,
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert actual == commit
    assert audit.verify(audit_path).ok


def test_patch_schema_repair_must_preserve_patch_exactly(tmp_path):
    malformed_live_shape = json.dumps({
        "thought": "Apply the minimal fix",
        "action": "apply_patch",
        "patch": FIX_PATCH,
    })
    changed_patch = FIX_PATCH + "\n"
    provider = ScriptedProvider([
        _step("Regression", "classify", {"classification": "code-regression"}),
        malformed_live_shape,
        _step("Changed patch", "apply_patch", {"patch": changed_patch}),
    ])
    agent, _, reports, audit_path, _ = _setup_agent(tmp_path, provider)
    result = agent.run(Event(event_id="evt-changed-repair", repo_path="."), "regression")
    assert result.outcome == "needs-human"
    assert result.diff == ""
    assert (reports / "evt-changed-repair.md").is_file()
    entries = list(audit.read(audit_path))
    assert not any(e["kind"] == "workspace_apply_patch" for e in entries)
    invalid = next(e for e in entries if e["kind"] == "agent_invalid_response")
    assert "did not preserve the original patch exactly" in invalid["data"]["error"]
    assert audit.verify(audit_path).ok


def test_arbitrary_command_and_path_traversal_rejected(tmp_path):
    provider = ScriptedProvider([
        _step("Try shell", "shell", {"cmd": "whoami"}),
        _step("Repair to traversal", "read_file", {"path": "../../etc/passwd"}),
        _step("Escalate", "finish", {"outcome": "needs-human", "classification": "unknown", "summary": "blocked"}),
    ])
    agent, _, _, audit_path, _ = _setup_agent(tmp_path, provider)
    res = agent.run(Event(event_id="evt-sec", repo_path="."), "err")
    assert res.outcome == "needs-human"
    entries = list(audit.read(audit_path))
    assert any(e["kind"] == "tool_result" and not e["data"]["ok"] for e in entries)
    assert audit.verify(audit_path).ok


def test_step_and_token_limits(tmp_path):
    # Step limit
    p_steps = ScriptedProvider([
        _step("s1", "list_dir", {"path": "."}),
        _step("s2", "list_dir", {"path": "."}),
        _step("s3", "list_dir", {"path": "."}),
    ])
    a1, _, reports1, audit1, _ = _setup_agent(tmp_path / "s", p_steps, max_steps=2)
    r1 = a1.run(Event(event_id="evt-steps", repo_path="."), "err")
    assert r1.outcome == "needs-human" and "step budget" in r1.summary
    assert (reports1 / "evt-steps.md").is_file()
    assert audit.verify(audit1).ok

    # Token limit
    p_tok = ScriptedProvider([_step("s1", "list_dir", {"path": "."})], tokens_per_call=100)
    a2, _, reports2, audit2, _ = _setup_agent(tmp_path / "t", p_tok, max_tokens=50)
    r2 = a2.run(Event(event_id="evt-tok", repo_path="."), "err")
    assert r2.outcome == "needs-human" and "token budget" in r2.summary
    assert (reports2 / "evt-tok.md").is_file()
    assert audit.verify(audit2).ok


def test_kill_switch_stops_agent_loop(tmp_path):
    class TriggeringProvider(ScriptedProvider):
        def __init__(self, ks: KillSwitch, responses: list[str]) -> None:
            super().__init__(responses)
            self._ks = ks

        def complete(self, system, messages, **kw):
            resp = super().complete(system, messages, **kw)
            self._ks.trigger("operator kill mid-run")
            return resp

    ks_holder: list[KillSwitch] = []
    # Build agent, then swap provider's ks reference
    dummy = ScriptedProvider([_step("list", "list_dir", {"path": "."})])
    agent, _, reports, audit_path, ks = _setup_agent(tmp_path, dummy)
    agent.llm.provider = TriggeringProvider(ks, [_step("list", "list_dir", {"path": "."})])

    res = agent.run(Event(event_id="evt-kill", repo_path="."), "err")
    assert res.outcome == "killed"
    assert res.report_path is None
    assert not (reports / "evt-kill.md").exists()
    entries = list(audit.read(audit_path))
    assert any(e["kind"] == "agent_killed" for e in entries)
    assert next(e for e in entries if e["kind"] == "agent_end")["data"]["outcome"] == "killed"
    assert audit.verify(audit_path).ok


def test_stale_kill_sentinel_stops_before_workspace_creation(tmp_path):
    provider = ScriptedProvider([_step("Should not be called", "finish", {
        "outcome": "fixed", "classification": "code-regression", "summary": "unsafe",
    })])
    agent, _, _, audit_path, ks = _setup_agent(tmp_path, provider)
    ks.sentinel.write_text("signal 2\n", encoding="utf-8")
    with pytest.raises(KillSwitchTriggered, match="signal 2"):
        agent.run(Event(event_id="evt-stale-kill", repo_path="."), "err")
    assert not (tmp_path / "worktrees" / "evt-stale-kill").exists()
    assert provider._responses  # no model call consumed the response
    assert audit.verify(audit_path).ok


def test_no_false_fixed_when_tests_fail_or_no_diff(tmp_path):
    bad_patch = """\
diff --git a/src/order_calc.py b/src/order_calc.py
--- a/src/order_calc.py
+++ b/src/order_calc.py
@@ -16,4 +16,4 @@ def apply_discount(price_cents: int, discount_pct: int) -> int:
         raise ValueError("price_cents must be non-negative")
     if not 0 <= discount_pct <= 100:
         raise ValueError("discount_pct must be between 0 and 100")
-    return price_cents - discount_pct
+    return price_cents - discount_pct - 1
"""
    provider = ScriptedProvider([
        _step("Classify from the event", "classify", {"classification": "code-regression"}),
        # Attempt 1: claim fixed with no diff -> rejected
        _step("Claim fixed early", "finish", {"outcome": "fixed", "classification": "code-regression", "summary": "x"}),
        # Attempt 2: apply broken patch, run failing tests, claim fixed -> rejected
        _step("Apply bad patch", "apply_patch", {"patch": bad_patch}),
        _step("Run tests", "run_tests", {"target": "tests/test_order_calc.py"}),
        _step("False fixed claim", "finish", {"outcome": "fixed", "classification": "code-regression", "summary": "x"}),
        # Attempt 3: escalate honestly
        _step("Escalate", "finish", {"outcome": "needs-human", "classification": "code-regression", "summary": "patch failed tests"}),
        _step("Inspect source before escalation", "read_file", {"path": "src/order_calc.py"}),
        _step("Escalate after inspection", "finish", {"outcome": "needs-human", "classification": "code-regression", "summary": "patch failed tests"}),
    ])
    agent, _, _, audit_path, _ = _setup_agent(tmp_path, provider)
    res = agent.run(Event(event_id="evt-nofalse", repo_path="."), "err")
    assert res.outcome == "needs-human"
    assert audit.verify(audit_path).ok


def test_replay_provider_compatibility(tmp_path):
    cassette = tmp_path / "cassette.jsonl"
    cassette.write_text(
        json.dumps({"text": _step("Escalate", "finish", {"outcome": "needs-human", "classification": "unknown", "summary": "replayed"}), "model": "gemini-3.5-flash", "prompt_tokens": 10, "output_tokens": 5}) + "\n",
        encoding="utf-8",
    )
    agent, _, _, audit_path, _ = _setup_agent(tmp_path, ReplayProvider(cassette))
    res = agent.run(Event(event_id="evt-replay", repo_path="."), "err")
    assert res.outcome == "needs-human" and res.summary == "replayed"
    assert audit.verify(audit_path).ok


def test_groq_http_400_on_second_agent_request_terminates_safely(tmp_path):
    provider = ScriptedProvider([])
    agent, repo, reports, audit_path, ks = _setup_agent(tmp_path, provider)

    state = {"request_number": 0}
    transport_calls = []

    def transport(url, headers, body, timeout):
        transport_calls.append((url, headers, json.loads(body), timeout))
        state["request_number"] += 1
        if state["request_number"] == 1:
            return 200, _groq_completion(
                _step("Classify the failure", "classify", {"classification": "code-regression"})
            )
        error_body = json.dumps({
            "error": {
                "message": "Failed to generate JSON. Please adjust your prompt.",
                "failed_generation": '{"thought":"premature","action":"finish","args":{"outcome":"fixed"}}',
            }
        })
        return 400, error_body

    agent.llm.provider = OpenAICompatProvider(
        base_url="https://api.groq.com/openai/v1",
        model="openai/gpt-oss-120b",
        api_key=GROQ_TEST_KEY,
        transport=transport,
        retries=0,
        timeout_s=30.0,
        sleep=lambda _delay: None,
        name="groq",
    )

    event = Event.from_file(ROOT / "demo" / "events" / "evt-001-regression.json")
    log_text = (ROOT / "demo" / "events" / "evt-001-regression.log").read_text(encoding="utf-8")

    result = agent.run(event, log_text)

    assert result.outcome == "needs-human"
    assert result.outcome != "fixed"
    assert not result.diff.strip()
    assert len(transport_calls) == 2
    assert audit.verify(audit_path).ok
    entries = list(audit.read(audit_path))
    assert any(entry["kind"] == "agent_llm_error" for entry in entries)
    assert not any(entry["kind"] == "agent_json_repair" for entry in entries)

def test_agent_strict_mode_serializes_exact_request_body(tmp_path):
    provider = ScriptedProvider([])
    agent, repo, reports, audit_path, ks = _setup_agent(tmp_path, provider)
    captured = []

    def transport(url, headers, body, timeout):
        captured.append(json.loads(body))
        if len(captured) == 1:
            return 200, _groq_completion(
                _step("Classify", "classify", {"classification": "code-regression"})
            )
        return 400, '{"error":{"message":"Failed to validate JSON. Please adjust your prompt.","failed_generation":""}}'

    agent.llm.provider = OpenAICompatProvider(
        base_url="https://api.groq.com/openai/v1",
        model="openai/gpt-oss-120b",
        api_key=GROQ_TEST_KEY,
        transport=transport,
        retries=0,
        timeout_s=30.0,
        sleep=lambda _delay: None,
        name="groq",
        response_format_mode="json_schema",
        response_format_schema=NIGHTSHIFT_ACTION_SCHEMA,
    )

    event = Event(
        event_id="evt-strict-serialization",
        repo_path=str(repo),
        branch="main",
        commit="HEAD",
        test_command=("pytest", "tests/test_order_calc.py"),
        log_file=str(ROOT / "demo" / "events" / "evt-001-regression.log"),
        summary="strict canary",
        response_format="json_schema",
    )
    log_text = (ROOT / "demo" / "events" / "evt-001-regression.log").read_text(encoding="utf-8")
    result = agent.run(event, log_text)

    assert result.outcome == "needs-human"
    assert len(captured) >= 2
    expected = {
        "type": "json_schema",
        "json_schema": {
            "name": "nightshift_action",
            "strict": True,
            "schema": NIGHTSHIFT_ACTION_SCHEMA,
        },
    }
    for body in captured:
        assert body["response_format"] == expected


def test_agent_strict_mode_audit_metadata_and_default_json_object(tmp_path):
    provider = ScriptedProvider([
        _step("Escalate", "finish", {"outcome": "needs-human", "classification": "unknown", "summary": "review"}),
    ])
    agent, repo, reports, audit_path, ks = _setup_agent(tmp_path, provider)
    agent.llm.provider.response_format_mode = "json_schema"
    agent.llm.provider.response_format_schema = NIGHTSHIFT_ACTION_SCHEMA

    strict_event = Event(event_id="evt-strict-audit", repo_path=str(repo), response_format="json_schema")
    agent.run(strict_event, "err")
    strict_entries = [e for e in audit.read(audit_path) if e["kind"] == "llm"]
    assert strict_entries
    strict_data = strict_entries[-1]["data"]
    assert strict_data["response_format_mode"] == "json_schema"
    assert strict_data["schema_version"] == "2"
    serialized = audit_path.read_text(encoding="utf-8")
    assert "gsk_test" not in serialized
    assert "Authorization" not in serialized

    # Default event remains JSON Object Mode.
    provider2 = ScriptedProvider([
        _step("Escalate", "finish", {"outcome": "needs-human", "classification": "unknown", "summary": "review"}),
    ])
    agent2, repo2, reports2, audit_path2, _ = _setup_agent(tmp_path / "default", provider2)
    agent2.run(Event(event_id="evt-default-audit", repo_path=str(repo2)), "err")
    default_entries = [e for e in audit.read(audit_path2) if e["kind"] == "llm"]
    assert default_entries[-1]["data"]["response_format_mode"] == "json_object"
