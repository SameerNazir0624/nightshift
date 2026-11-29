"""Isolated Git worktree and safe patch management for NightShift."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import runner
from .audit import AuditLog, redact_secrets
from .killswitch import KillSwitch, KillSwitchTriggered
from .policy import BRANCH_PREFIX, Policy, PolicyViolation

EVENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

_SAFE_ENV_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "COMSPEC",
    "WINDIR",
    "PATHEXT",
    "TEMP",
    "TMP",
    "HOME",
    "USERPROFILE",
    "LANG",
    "LC_ALL",
)


def _safe_env() -> dict[str, str]:
    return {k: os.environ[k] for k in _SAFE_ENV_KEYS if k in os.environ}


class WorkspaceError(Exception):
    """Raised when worktree creation, patching, or cleanup fails."""


@dataclass(frozen=True)
class Workspace:
    """Represents an isolated Git worktree for a single CI event."""

    event_id: str
    branch: str
    path: Path


def validate_event_id(event_id: str) -> str:
    """Validate event_id for safe use in branch names and directory paths."""
    if not isinstance(event_id, str) or not EVENT_ID_RE.match(event_id):
        raise WorkspaceError(
            f"invalid event_id {event_id!r}: must match {EVENT_ID_RE.pattern}"
        )
    return event_id


def _validate_patch_path(raw: str, worktree: Path, policy: Policy) -> Path:
    cleaned = raw.strip()
    if not cleaned:
        raise WorkspaceError("empty path in patch header")
    if cleaned.startswith(("/", "\\")) or (len(cleaned) >= 2 and cleaned[1] == ":"):
        raise WorkspaceError(f"absolute path not allowed in patch: {raw!r}")
    rel = Path(cleaned)
    if rel.is_absolute() or rel.anchor:
        raise WorkspaceError(f"absolute path not allowed in patch: {raw!r}")
    if ".." in rel.parts:
        raise WorkspaceError(f"path traversal ('..') not allowed in patch: {raw!r}")
    if ".git" in rel.parts:
        raise WorkspaceError(f"'.git' modification not allowed in patch: {raw!r}")

    resolved = policy.enforce_path(worktree / rel, mode="write")
    try:
        resolved.relative_to(worktree)
    except ValueError as exc:
        raise WorkspaceError(f"patch target escapes worktree: {raw!r}") from exc
    return resolved


def validate_patch_text(patch_text: str, worktree: Path, policy: Policy) -> list[Path]:
    """Validate unified diff headers so no path escapes the worktree."""
    if not isinstance(patch_text, str) or not patch_text.strip():
        raise WorkspaceError("patch text must be non-empty")

    wt_resolved = worktree.resolve()
    targets: list[Path] = []
    for line in patch_text.splitlines():
        if line == "GIT binary patch":
            raise WorkspaceError("binary patches are not allowed")
        if line.startswith(("new file mode 120000", "deleted file mode 120000")):
            raise WorkspaceError("symlink mode changes are not allowed in patches")

        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) < 4:
                raise WorkspaceError(f"malformed diff header: {line!r}")
            for side, prefix in ((parts[2], "a/"), (parts[3], "b/")):
                if not side.startswith(prefix):
                    raise WorkspaceError(f"unexpected diff path prefix in {line!r}")
                targets.append(_validate_patch_path(side[len(prefix):], wt_resolved, policy))
        elif line.startswith(("--- ", "+++ ")):
            path_part = line[4:].split("\t", 1)[0].strip()
            if path_part == "/dev/null":
                continue
            if path_part.startswith(("a/", "b/")):
                path_part = path_part[2:]
            targets.append(_validate_patch_path(path_part, wt_resolved, policy))
        elif line.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
            path_part = line.split(" ", 2)[2].strip()
            targets.append(_validate_patch_path(path_part, wt_resolved, policy))

    if not targets:
        raise WorkspaceError("patch contains no file targets")
    return targets


class WorkspaceManager:
    """Creates, patches, inspects, and cleans up isolated per-event Git worktrees."""

    def __init__(
        self,
        source_repo: str | Path,
        workspaces_root: str | Path,
        *,
        kill: KillSwitch | None = None,
        audit: AuditLog | None = None,
        git_timeout_s: float = 20.0,
    ) -> None:
        self.source_repo = Path(source_repo).resolve()
        self.workspaces_root = Path(workspaces_root).resolve()
        self.kill = kill
        self.audit = audit
        self.git_timeout_s = git_timeout_s
        # Policy for git worktree management against source_repo and workspaces_root.
        self._mgr_policy = Policy(
            read_roots=[self.source_repo, self.workspaces_root],
            write_roots=[self.source_repo, self.workspaces_root],
            audit=self.audit,
        )

    def _audit(self, kind: str, **data: Any) -> None:
        if self.audit is not None:
            self.audit.record(kind, **data)

    def _check_kill(self) -> None:
        if self.kill is not None:
            self.kill.check()

    def _run_git(self, argv: list[str], cwd: Path, policy: Policy | None = None) -> runner.RunResult:
        self._check_kill()
        active_policy = policy or self._mgr_policy
        active_policy.enforce_command(argv, cwd)
        res = runner.run(
            argv,
            cwd=cwd,
            timeout_s=self.git_timeout_s,
            kill=self.kill,
            env=_safe_env(),
        )
        if res.killed:
            raise KillSwitchTriggered("killed during git operation")
        if res.timed_out:
            raise WorkspaceError(f"git command timed out: {' '.join(argv)}")
        return res

    def _worktree_path(self, event_id: str) -> Path:
        validate_event_id(event_id)
        wt_path = (self.workspaces_root / event_id).resolve()
        try:
            wt_path.relative_to(self.workspaces_root)
        except ValueError as exc:
            raise WorkspaceError(f"worktree path escapes workspaces_root: {wt_path}") from exc
        if wt_path == self.source_repo or wt_path == self.workspaces_root:
            raise WorkspaceError("invalid worktree path")
        return wt_path

    def worktree_policy(self, workspace: Workspace, reports_dir: str | Path | None = None) -> Policy:
        """Build a strict Policy scoped only to the isolated worktree (never source_repo)."""
        write_roots = [workspace.path]
        if reports_dir is not None:
            write_roots.append(Path(reports_dir).resolve())
        return Policy(read_roots=[workspace.path], write_roots=write_roots, audit=self.audit)

    def _resolve_commit(self, event_id: str, requested: str) -> str:
        """Resolve a commit inside source_repo before creating any workspace artifacts."""
        result = self._run_git(
            ["git", "rev-parse", "--verify", "--quiet", f"{requested}^{{commit}}"],
            cwd=self.source_repo,
        )
        resolved = result.stdout.strip()
        if result.returncode != 0 or not re.fullmatch(r"[0-9a-fA-F]{40,64}", resolved):
            reason = "requested commit does not resolve to a commit in the configured repository"
            self._audit(
                "workspace_commit_rejected",
                event_id=event_id,
                requested_commit=redact_secrets(requested[:128]),
                reason=reason,
            )
            raise WorkspaceError(reason)
        return resolved

    def create(self, event_id: str, base_ref: str = "HEAD") -> Workspace:
        """Create a worktree from an exact commit in the configured source repository."""
        validate_event_id(event_id)
        cleaned_ref = base_ref.strip() if isinstance(base_ref, str) else ""
        if not cleaned_ref or cleaned_ref.startswith("-"):
            reason = "requested commit is empty or has an invalid option prefix"
            self._audit(
                "workspace_commit_rejected",
                event_id=event_id,
                requested_commit=redact_secrets(str(base_ref)[:128]),
                reason=reason,
            )
            raise WorkspaceError(reason)

        # Resolve first: an invalid event commit must not create even the workspace root.
        resolved_commit = self._resolve_commit(event_id, cleaned_ref)

        wt_path = self._worktree_path(event_id)
        branch = f"{BRANCH_PREFIX}{event_id}"

        self._audit("workspace_create", event_id=event_id, branch=branch, path=str(wt_path))
        self.workspaces_root.mkdir(parents=True, exist_ok=True)

        if wt_path.exists():
            raise WorkspaceError(f"workspace already exists for event {event_id!r}")

        branch_check = self._run_git(
            ["git", "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}"],
            cwd=self.source_repo,
        )
        if branch_check.returncode == 0:
            raise WorkspaceError(f"branch already exists for event {event_id!r}: {branch}")

        res = self._run_git(
            ["git", "worktree", "add", "-b", branch, str(wt_path), resolved_commit],
            cwd=self.source_repo,
        )
        if res.returncode != 0:
            raise WorkspaceError(f"git worktree add failed: {res.stderr or res.stdout}")

        return Workspace(event_id=event_id, branch=branch, path=wt_path)

    def apply_patch(self, workspace: Workspace, patch_text: str) -> str:
        """Validate and apply a unified diff inside the isolated worktree, returning git diff."""
        wt_path = workspace.path.resolve()
        if wt_path == self.source_repo:
            raise WorkspaceError("refusing to apply patch to source_repo")
        wt_path.relative_to(self.workspaces_root)

        policy = self.worktree_policy(workspace)
        validate_patch_text(patch_text, wt_path, policy)

        patch_file = wt_path / ".nightshift_tmp.patch"
        policy.enforce_path(patch_file, mode="write")
        self._audit("workspace_apply_patch", event_id=workspace.event_id, branch=workspace.branch)

        try:
            normalized = patch_text if patch_text.endswith("\n") else patch_text + "\n"
            patch_file.write_text(normalized, encoding="utf-8")

            check_res = self._run_git(
                ["git", "apply", "--check", patch_file.name],
                cwd=wt_path,
                policy=policy,
            )
            if check_res.returncode != 0:
                raise WorkspaceError(f"patch check failed: {check_res.stderr or check_res.stdout}")

            apply_res = self._run_git(
                ["git", "apply", patch_file.name],
                cwd=wt_path,
                policy=policy,
            )
            if apply_res.returncode != 0:
                raise WorkspaceError(f"patch apply failed: {apply_res.stderr or apply_res.stdout}")
        finally:
            if patch_file.exists():
                patch_file.unlink()

        return self.diff(workspace)

    def diff(self, workspace: Workspace) -> str:
        """Return `git diff` inside the isolated worktree."""
        wt_path = workspace.path.resolve()
        policy = self.worktree_policy(workspace)
        res = self._run_git(["git", "diff"], cwd=wt_path, policy=policy)
        if res.returncode != 0:
            raise WorkspaceError(f"git diff failed: {res.stderr or res.stdout}")
        return res.stdout

    def is_dirty(self, workspace: Workspace) -> bool:
        """Return True if the worktree has uncommitted or untracked changes."""
        wt_path = workspace.path.resolve()
        policy = self.worktree_policy(workspace)
        res = self._run_git(["git", "status", "--porcelain"], cwd=wt_path, policy=policy)
        if res.returncode != 0:
            raise WorkspaceError(f"git status failed: {res.stderr or res.stdout}")
        return bool(res.stdout.strip())

    def cleanup(self, workspace: Workspace) -> None:
        """Remove a clean worktree. Refuses to delete if uncommitted changes exist."""
        wt_path = workspace.path.resolve()
        expected_path = self._worktree_path(workspace.event_id)
        expected_branch = f"{BRANCH_PREFIX}{workspace.event_id}"
        if wt_path != expected_path or workspace.branch != expected_branch:
            self._audit("workspace_cleanup_refused", event_id=workspace.event_id,
                        reason="workspace identity does not match managed event path/branch")
            raise WorkspaceError("refusing to clean up a worktree outside its managed event identity")
        if not wt_path.exists():
            raise WorkspaceError(f"workspace does not exist: {wt_path}")
        if self.is_dirty(workspace):
            self._audit("workspace_cleanup_refused", event_id=workspace.event_id, reason="dirty")
            raise WorkspaceError(
                f"refusing to delete dirty worktree for {workspace.event_id!r}"
            )
        self._audit("workspace_cleanup", event_id=workspace.event_id, path=str(wt_path))
        res = self._run_git(["git", "worktree", "remove", str(wt_path)], cwd=self.source_repo)
        if res.returncode != 0:
            raise WorkspaceError(f"git worktree remove failed: {res.stderr or res.stdout}")
