from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from demo import reset_demo


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


def test_demo_reset_preserves_external_worktrees_and_tracked_edits(tmp_path, monkeypatch):
    repo = tmp_path / "demo" / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "NightShift Test")
    _git(repo, "config", "user.email", "test@example.invalid")
    (repo / "source.py").write_text("seed\n", encoding="utf-8")
    _git(repo, "add", "source.py")
    _git(repo, "commit", "-m", "seed")

    external_worktree = tmp_path / "personal-worktree"
    _git(repo, "worktree", "add", "-b", "personal", str(external_worktree))
    monkeypatch.setattr(reset_demo, "REPO_DIR", repo)
    monkeypatch.setattr(reset_demo, "DEMO_DIR", repo.parent)

    (repo / "source.py").write_text("user edit\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="tracked changes"):
        reset_demo.reset_state()

    assert (repo / "source.py").read_text(encoding="utf-8") == "user edit\n"
    assert external_worktree.is_dir()
    assert subprocess.run(
        ["git", "-C", str(external_worktree), "branch", "--show-current"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip() == "personal"
