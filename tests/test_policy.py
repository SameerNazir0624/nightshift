import sys

import pytest

from nightshift.audit import AuditLog
from nightshift.policy import Policy, PolicyViolation


@pytest.fixture
def pol(tmp_path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    (sandbox / "app.py").write_text("x = 1\n")
    (sandbox / ".env").write_text("SECRET=1\n")
    (sandbox / ".env.example").write_text("KEY=\n")
    outside = tmp_path / "outside.txt"
    outside.write_text("nope")
    return Policy(read_roots=[sandbox], write_roots=[sandbox]), sandbox, outside


def test_reads_inside_sandbox_ok(pol):
    p, sandbox, _ = pol
    assert p.check_path(sandbox / "app.py", "read").allowed


def test_path_escape_and_dotdot_blocked(pol):
    p, sandbox, outside = pol
    assert not p.check_path(outside, "read").allowed
    assert not p.check_path(sandbox / ".." / "outside.txt", "read").allowed


def test_secret_files_blocked_but_templates_ok(pol):
    p, sandbox, _ = pol
    assert not p.check_path(sandbox / ".env", "read").allowed
    assert p.check_path(sandbox / ".env.example", "read").allowed


def test_never_write_inside_dot_git(pol):
    p, sandbox, _ = pol
    (sandbox / ".git").mkdir()
    assert not p.check_path(sandbox / ".git" / "config", "write").allowed


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need admin on Windows")
def test_symlink_escape_blocked(pol):
    p, sandbox, outside = pol
    link = sandbox / "link.txt"
    link.symlink_to(outside)
    assert not p.check_path(link, "read").allowed


def test_pytest_commands_allowed(pol):
    p, sandbox, _ = pol
    assert p.check_command(["pytest", "-q"], sandbox).allowed
    assert p.check_command([sys.executable, "-m", "pytest", "tests/"], sandbox).allowed
    assert p.check_command(["python", "-m", "pytest"], sandbox).allowed


@pytest.mark.parametrize("argv", [
    ["curl", "http://example.com"],
    ["rm", "-rf", "."],
    ["python", "-c", "print(1)"],
    ["python", "evil.py"],
    ["pytest", "-p", "evil_plugin"],
    ["pytest", "-pevil_plugin"],
    ["bash", "-c", "ls"],
    ["/usr/bin/git", "status"],
    [],
])
def test_dangerous_commands_blocked(pol, argv):
    p, sandbox, _ = pol
    assert not p.check_command(argv, sandbox).allowed


@pytest.mark.parametrize("argv", [
    ["git", "push", "origin", "main"],
    ["git", "push", "--force"],
    ["git", "merge", "feature"],
    ["git", "reset", "--hard"],
    ["git", "clean", "-fdx"],
    ["git", "remote", "add", "x", "http://evil"],
    ["git", "-c", "core.hooksPath=/tmp", "status"],
    ["git", "branch", "-D", "main"],
    ["git", "checkout", "main"],
    ["git", "commit", "--amend"],
    ["git", "commit", "--no-verify", "-m", "x"],
    ["git", "rebase", "main"],
])
def test_irreversible_git_blocked(pol, argv):
    p, sandbox, _ = pol
    assert not p.check_command(argv, sandbox).allowed


def test_safe_git_allowed(pol):
    p, sandbox, _ = pol
    for argv in (["git", "status"], ["git", "diff"], ["git", "log", "-5"],
                 ["git", "checkout", "-b", "nightshift/inc-42"],
                 ["git", "add", "-A"], ["git", "commit", "-m", "fix: nightshift"],
                 ["git", "worktree", "add", "wt", "HEAD"]):
        assert p.check_command(argv, sandbox).allowed, argv


def test_cwd_outside_sandbox_blocked(pol, tmp_path):
    p, _, _ = pol
    assert not p.check_command(["pytest"], tmp_path).allowed


def test_commit_branch_rule(pol):
    p, _, _ = pol
    assert p.check_commit_branch("nightshift/inc-1").allowed
    assert not p.check_commit_branch("main").allowed
    assert not p.check_commit_branch("master").allowed


def test_network_always_denied(pol):
    p, _, _ = pol
    assert not p.check_network("https://example.com").allowed


def test_enforce_raises(pol):
    p, sandbox, _ = pol
    with pytest.raises(PolicyViolation):
        p.enforce_command(["git", "push"], sandbox)
    with pytest.raises(PolicyViolation):
        p.enforce_path(sandbox / ".env", "read")


def test_every_decision_is_audited(pol, tmp_path):
    p, sandbox, _ = pol
    log = AuditLog(tmp_path / "a.jsonl")
    p.audit = log
    p.check_command(["git", "push"], sandbox)
    p.check_path(sandbox / "app.py", "read")
    from nightshift import audit
    entries = list(audit.read(tmp_path / "a.jsonl"))
    assert [e["data"]["allowed"] for e in entries] == [False, True]
    assert audit.verify(tmp_path / "a.jsonl").ok
