"""Initialize or reset the synthetic NightShift demo repository."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
REPO_DIR = DEMO_DIR / "repo"


def _git(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(REPO_DIR),
        capture_output=True,
        text=True,
        check=True,
        shell=False,
    )


def reset_state(init_git: bool = False) -> None:
    """Remove transient demo state and optionally initialize/reset git."""
    counter = REPO_DIR / ".flaky_counter"
    if counter.exists():
        counter.unlink()

    git_dir = REPO_DIR / ".git"
    if init_git and not git_dir.exists():
        _git(["init", "-b", "main"])
        _git(["config", "user.name", "NightShift Demo"])
        _git(["config", "user.email", "demo@example.invalid"])
        _git(["add", "-A"])
        _git(["commit", "-m", "chore: initial seeded demo repo"])
        return

    if git_dir.exists():
        # Refuse to reset anything if tracked source edits are present.
        status = _git(["status", "--porcelain"]).stdout.splitlines()
        if any(not line.startswith("?? ") for line in status):
            raise RuntimeError("demo repo has tracked changes; refusing to reset them")

        # Only remove NightShift worktrees stored under this project's known worktrees/ folder.
        # A repository may also have developer worktrees elsewhere; leave those untouched.
        project_root = DEMO_DIR.parent.resolve()
        managed_worktrees = (project_root / "worktrees").resolve()
        wt_list = subprocess.run(
            ["git", "worktree", "list", "--porcelain"],
            cwd=str(REPO_DIR), capture_output=True, text=True, check=False,
        )
        for line in wt_list.stdout.splitlines():
            if line.startswith("worktree "):
                wt_path = Path(line[len("worktree "):].strip()).resolve()
                try:
                    wt_path.relative_to(managed_worktrees)
                    managed = wt_path != managed_worktrees
                except ValueError:
                    managed = False
                if managed:
                    subprocess.run(
                        ["git", "worktree", "remove", "--force", str(wt_path)],
                        cwd=str(REPO_DIR), capture_output=True, check=False,
                    )

        _git(["checkout", "main"])

        # Do not delete arbitrary untracked files during a demo reset.
        branches = _git(["branch", "--list", "nightshift/*"]).stdout.splitlines()
        for raw in branches:
            branch = raw.strip().lstrip("+* ")
            if branch:
                subprocess.run(
                    ["git", "branch", "-D", branch],
                    cwd=str(REPO_DIR), capture_output=True, check=False,
                )


def main() -> int:
    parser = argparse.ArgumentParser(description="Reset the NightShift synthetic demo repository.")
    parser.add_argument(
        "--init-git",
        action="store_true",
        help="Initialize demo/repo as a standalone git repository if not already initialized.",
    )
    args = parser.parse_args()
    reset_state(init_git=args.init_git)
    print(f"Demo reset complete: {REPO_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
