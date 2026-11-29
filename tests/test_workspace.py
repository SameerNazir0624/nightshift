"""Tests for isolated Git worktrees and safe patching (src/nightshift/workspace.py)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from nightshift import audit
from nightshift.audit import AuditLog
from nightshift.killswitch import KillSwitch, KillSwitchTriggered
from nightshift.policy import PolicyViolation
from nightshift.tools import ToolBox
from nightshift.workspace import Workspace, WorkspaceError, WorkspaceManager, validate_event_id


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "calc.py").write_text(
        "def discount(price: int, pct: int) -> int:\n    return price - pct\n",
        encoding="utf-8",
    )
    tests_dir = repo / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_calc.py").write_text(
        "from calc import discount\ndef test_discount():\n    assert discount(1000, 20) == 800\n",
        encoding="utf-8",
    )
    for args in (
        ["init", "-b", "main"],
        ["config", "user.name", "Test"],
        ["config", "user.email", "test@example.invalid"],
        ["add", "-A"],
        ["commit", "-m", "initial"],
    ):
        subprocess.run(["git", *args], cwd=str(repo), capture_output=True, check=True)


@pytest.fixture
def mgr(tmp_path):
    repo = tmp_path / "source_repo"
    _init_repo(repo)
    workspaces_root = tmp_path / "worktrees"
    reports_dir = tmp_path / "reports"
    log = AuditLog(tmp_path / "audit.jsonl", run_id="ws-test")
    ks = KillSwitch(tmp_path / ".kill")
    manager = WorkspaceManager(repo, workspaces_root, kill=ks, audit=log)
    return manager, repo, workspaces_root, reports_dir, log, ks


VALID_PATCH = """\
diff --git a/calc.py b/calc.py
--- a/calc.py
+++ b/calc.py
@@ -1,2 +1,2 @@
 def discount(price: int, pct: int) -> int:
-    return price - pct
+    return price - (price * pct) // 100
"""


def test_worktree_creation_and_branch_name(mgr):
    manager, repo, workspaces_root, _, _, _ = mgr
    ws = manager.create("evt-001-regression")
    assert ws.branch == "nightshift/evt-001-regression"
    assert ws.path == (workspaces_root / "evt-001-regression").resolve()
    assert (ws.path / "calc.py").is_file()

    branch = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=str(ws.path),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert branch == "nightshift/evt-001-regression"

    orig_branch = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert orig_branch == "main"


def test_worktree_uses_exact_requested_commit(mgr):
    manager, repo, _, _, _, _ = mgr
    requested = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True,
        text=True, check=True,
    ).stdout.strip()
    ws = manager.create("evt-exact-commit", base_ref=requested)
    actual = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(ws.path), capture_output=True,
        text=True, check=True,
    ).stdout.strip()
    assert actual == requested


def test_invalid_commit_rejected_before_workspace_creation(mgr, tmp_path):
    manager, _, workspaces_root, _, log, _ = mgr
    with pytest.raises(WorkspaceError, match="configured repository"):
        manager.create("evt-invalid-commit", base_ref="0000001")
    assert not workspaces_root.exists()
    entries = list(audit.read(tmp_path / "audit.jsonl"))
    assert any(
        entry["kind"] == "workspace_commit_rejected"
        and entry["data"]["requested_commit"] == "0000001"
        for entry in entries
    )
    assert audit.verify(tmp_path / "audit.jsonl").ok


def test_commit_from_unrelated_repository_is_rejected(mgr, tmp_path):
    manager, _, workspaces_root, _, _, _ = mgr
    unrelated = tmp_path / "unrelated_repo"
    _init_repo(unrelated)
    (unrelated / "calc.py").write_text("def discount(price, pct): return 0\n", encoding="utf-8")
    subprocess.run(["git", "add", "calc.py"], cwd=unrelated, capture_output=True, check=True)
    subprocess.run(
        ["git", "commit", "-m", "unrelated commit"], cwd=unrelated,
        capture_output=True, check=True,
    )
    foreign_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=unrelated, capture_output=True,
        text=True, check=True,
    ).stdout.strip()

    with pytest.raises(WorkspaceError, match="configured repository"):
        manager.create("evt-foreign-commit", base_ref=foreign_commit)
    assert not workspaces_root.exists()


def test_duplicate_event_id_rejected(mgr):
    manager, _, _, _, _, _ = mgr
    manager.create("evt-dup")
    with pytest.raises(WorkspaceError, match="already exists"):
        manager.create("evt-dup")


@pytest.mark.parametrize("bad_id", ["", "../escape", "a/b", "a\\b", "evt.1", "-flag", "has space", "a" * 65])
def test_invalid_event_ids_rejected(bad_id):
    with pytest.raises(WorkspaceError):
        validate_event_id(bad_id)


def test_outside_workspace_path_rejected(mgr, tmp_path):
    manager, repo, _, _, _, _ = mgr
    outside = Workspace(event_id="evt-out", branch="nightshift/evt-out", path=tmp_path / "outside")
    outside.path.mkdir()
    with pytest.raises(ValueError):
        manager.apply_patch(outside, VALID_PATCH)

    same_as_source = Workspace(event_id="evt-src", branch="nightshift/evt-src", path=repo)
    with pytest.raises(WorkspaceError, match="source_repo"):
        manager.apply_patch(same_as_source, VALID_PATCH)


def test_patch_application_diff_and_original_repo_untouched(mgr):
    manager, repo, _, reports_dir, _, _ = mgr
    orig_content = (repo / "calc.py").read_text(encoding="utf-8")

    tb = ToolBox.for_workspace(manager, "evt-001-regression", reports_dir)
    assert tb.dispatch("run_tests", {"target": "tests/test_calc.py"}).data["passed"] is False

    patch_res = tb.dispatch("apply_patch", {"patch": VALID_PATCH})
    assert patch_res.ok
    assert "return price - (price * pct) // 100" in patch_res.output

    diff_res = tb.dispatch("git_diff")
    assert diff_res.ok and "return price - (price * pct) // 100" in diff_res.output

    test_res = tb.dispatch("run_tests", {"target": "tests/test_calc.py"})
    assert test_res.ok and test_res.data["passed"] is True

    fin_res = tb.dispatch("finish", {
        "outcome": "fixed",
        "summary": "Fixed percentage discount calculation",
        "classification": "code-regression",
    })
    assert fin_res.ok

    # Original repo working tree is completely untouched
    assert (repo / "calc.py").read_text(encoding="utf-8") == orig_content
    orig_status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert orig_status == ""


def test_apply_patch_requires_workspace_in_toolbox(mgr):
    _, repo, _, reports_dir, log, ks = mgr
    from nightshift.policy import Policy
    tb = ToolBox(repo, reports_dir, Policy(read_roots=[repo], write_roots=[repo, reports_dir]), kill=ks, audit=log)
    res = tb.dispatch("apply_patch", {"patch": VALID_PATCH})
    assert not res.ok and "isolated event workspace" in (res.error or "")


def test_empty_patch_is_rejected_without_workspace_patch_event(mgr):
    manager, _, _, reports_dir, _, _ = mgr
    tb = ToolBox.for_workspace(manager, "evt-empty-patch", reports_dir)
    result = tb.dispatch("apply_patch", {"patch": "  \n"})
    assert not result.ok
    assert "non-empty unified diff" in (result.error or "")
    entries = list(audit.read(manager.audit.path))
    assert not any(entry["kind"] == "workspace_apply_patch" for entry in entries)


@pytest.mark.parametrize("malicious_patch", [
    "--- a/../evil.py\n+++ b/../evil.py\n@@ -1 +1 @@\n-a\n+b\n",
    "--- a//etc/passwd\n+++ b//etc/passwd\n@@ -1 +1 @@\n-a\n+b\n",
    "--- a/C:\\evil.py\n+++ b/C:\\evil.py\n@@ -1 +1 @@\n-a\n+b\n",
    "--- a/.git/config\n+++ b/.git/config\n@@ -1 +1 @@\n-a\n+b\n",
    "--- a/.env\n+++ b/.env\n@@ -1 +1 @@\n-a\n+b\n",
    "diff --git a/x b/x\nGIT binary patch\nliteral 0\n",
    "diff --git a/link b/link\nnew file mode 120000\n--- /dev/null\n+++ b/link\n",
])
def test_malicious_patch_paths_rejected(mgr, malicious_patch):
    manager, _, _, _, _, _ = mgr
    ws = manager.create("evt-mal")
    with pytest.raises((WorkspaceError, PolicyViolation)):
        manager.apply_patch(ws, malicious_patch)


def test_cleanup_clean_succeeds_and_dirty_refused(mgr):
    manager, _, _, _, _, _ = mgr
    ws_clean = manager.create("evt-clean")
    assert ws_clean.path.exists()
    manager.cleanup(ws_clean)
    assert not ws_clean.path.exists()

    ws_dirty = manager.create("evt-dirty")
    manager.apply_patch(ws_dirty, VALID_PATCH)
    with pytest.raises(WorkspaceError, match="dirty"):
        manager.cleanup(ws_dirty)
    assert ws_dirty.path.exists()


def test_cleanup_refuses_unmanaged_worktree(mgr, tmp_path):
    manager, repo, _, _, _, _ = mgr
    external = tmp_path / "personal-worktree"
    subprocess.run(
        ["git", "worktree", "add", "-b", "personal", str(external)],
        cwd=str(repo), capture_output=True, check=True,
    )

    forged = Workspace("evt-personal", "nightshift/evt-personal", external)
    with pytest.raises(WorkspaceError, match="outside its managed event identity"):
        manager.cleanup(forged)

    try:
        assert external.is_dir()
        branches = subprocess.run(
            ["git", "-C", str(repo), "worktree", "list", "--porcelain"],
            capture_output=True, text=True, check=True,
        ).stdout.replace("\\", "/")
        assert str(external).replace("\\", "/") in branches
    finally:
        subprocess.run(
            ["git", "worktree", "remove", str(external)],
            cwd=str(repo), capture_output=True, check=True,
        )


def test_kill_switch_and_audit_behavior(mgr, tmp_path):
    manager, _, _, _, _, ks = mgr
    ws = manager.create("evt-ks")
    ks.trigger("stop now")
    with pytest.raises(KillSwitchTriggered):
        manager.apply_patch(ws, VALID_PATCH)

    assert audit.verify(tmp_path / "audit.jsonl").ok
