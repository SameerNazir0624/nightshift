import json

from nightshift import audit
from nightshift.audit import AuditLog


def test_chain_is_valid(tmp_path):
    log = AuditLog(tmp_path / "t.jsonl", run_id="r1")
    log.record("start", event="e1")
    log.record("tool_call", tool="run_tests")
    log.record("end", outcome="needs-human")
    result = audit.verify(tmp_path / "t.jsonl")
    assert result.ok and result.entries == 3


def test_editing_an_entry_is_detected(tmp_path):
    path = tmp_path / "t.jsonl"
    log = AuditLog(path)
    log.record("a", x=1)
    log.record("b", x=2)
    lines = path.read_text().splitlines()
    tampered = json.loads(lines[0])
    tampered["data"]["x"] = 999
    lines[0] = json.dumps(tampered)
    path.write_text("\n".join(lines) + "\n")
    result = audit.verify(path)
    assert not result.ok and result.bad_seq == 0


def test_deleting_an_entry_is_detected(tmp_path):
    path = tmp_path / "t.jsonl"
    log = AuditLog(path)
    for i in range(4):
        log.record("step", i=i)
    lines = path.read_text().splitlines()
    del lines[1]
    path.write_text("\n".join(lines) + "\n")
    assert not audit.verify(path).ok


def test_reopening_continues_the_chain(tmp_path):
    path = tmp_path / "t.jsonl"
    AuditLog(path, run_id="one").record("a")
    AuditLog(path, run_id="two").record("b")
    result = audit.verify(path)
    assert result.ok and result.entries == 2
    assert [e["run_id"] for e in audit.read(path)] == ["one", "two"]


def test_empty_log_verifies(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    assert audit.verify(path).ok
