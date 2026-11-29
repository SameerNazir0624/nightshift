from nightshift import audit
from nightshift.__main__ import main
from nightshift.audit import AuditLog


def test_kill_and_reset_cli(tmp_path, capsys):
    sentinel = str(tmp_path / ".kill")
    assert main(["kill", "--sentinel", sentinel]) == 0
    assert (tmp_path / ".kill").exists()
    assert main(["kill-status", "--sentinel", sentinel]) == 4
    assert "KILL SWITCH ACTIVE" in capsys.readouterr().err
    assert main(["reset", "--sentinel", sentinel]) == 0
    assert not (tmp_path / ".kill").exists()
    assert "was active" in capsys.readouterr().out
    assert main(["kill-status", "--sentinel", sentinel]) == 0
    assert "inactive" in capsys.readouterr().out


def test_run_reports_stale_kill_switch_without_starting_event(tmp_path, capsys):
    sentinel = tmp_path / ".kill"
    sentinel.write_text("signal 2\n", encoding="utf-8")
    traces = tmp_path / "traces"
    rc = main([
        "run", str(tmp_path / "unused-event.json"),
        "--sentinel", str(sentinel),
        "--traces", str(traces),
        "--processed", str(tmp_path / "processed.json"),
    ])
    assert rc == 4
    assert "KILL SWITCH ACTIVE" in capsys.readouterr().err
    assert sentinel.exists()  # startup never clears the operator's stop request
    entries = list(audit.read(traces / "unused-event.jsonl"))
    assert any(entry["kind"] == "kill_switch_active" for entry in entries)
    assert not any(entry["kind"] == "event_start" for entry in entries)


def test_watch_reports_stale_kill_switch(tmp_path, capsys):
    sentinel = tmp_path / ".kill"
    sentinel.write_text("operator stop\n", encoding="utf-8")
    traces = tmp_path / "traces"
    rc = main([
        "watch", "--once",
        "--incoming", str(tmp_path / "incoming"),
        "--sentinel", str(sentinel),
        "--traces", str(traces),
    ])
    assert rc == 4
    assert "KILL SWITCH ACTIVE" in capsys.readouterr().err
    assert sentinel.exists()
    entries = list(audit.read(traces / "watch.jsonl"))
    assert any(entry["kind"] == "kill_switch_active" for entry in entries)


def test_verify_audit_cli(tmp_path, capsys):
    path = tmp_path / "t.jsonl"
    AuditLog(path).record("a")
    assert main(["verify-audit", str(path)]) == 0
    path.write_text(path.read_text().replace('"a"', '"b"'))
    assert main(["verify-audit", str(path)]) == 1
