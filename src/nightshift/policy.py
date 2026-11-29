"""Policy gate (safety item: Guardrails) — ENFORCED IN CODE, not in the prompt.

Every file access and command the agent wants is checked here BEFORE it runs.
Deny by default: only explicitly allowed paths and commands pass.
Irreversible actions (push, merge, deploy, delete, network, secret reads) are blocked outright.

Known limit (documented in SAFETY.md): this is an argv-level gate, not an OS sandbox.
Code inside the repo under test (e.g. a conftest.py) runs with the agent's OS permissions.
Run the demo inside Docker for stronger isolation.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from .audit import AuditLog

BRANCH_PREFIX = "nightshift/"

SECRET_NAMES = {".env", ".env.local", ".env.production", "id_rsa", "id_ed25519", "credentials",
                ".netrc", ".npmrc", ".pypirc"}
SECRET_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".kdbx"}

PYTHON_NAMES = {"python", "python3", "py"}
PYTEST_NAMES = {"pytest", "py.test"}
PYTEST_DENIED_FLAGS = {"-p", "-c", "--confcutdir"}  # plugin loading / config injection

READONLY_GIT = {"status", "diff", "log", "show", "rev-parse"}
GIT_WORKTREE_OK = {"add", "remove", "list"}
GIT_BRANCH_READ_FLAGS = {"--show-current", "--list"}
GIT_APPLY_OK_FLAGS = {"--check", "--stat"}
GIT_COMMIT_DENIED = {"--amend", "--no-verify", "-n", "--allow-empty-message"}


class PolicyViolation(Exception):
    def __init__(self, decision: "Decision") -> None:
        super().__init__(f"{decision.rule}: {decision.reason}")
        self.decision = decision


@dataclass(frozen=True)
class Decision:
    allowed: bool
    rule: str
    reason: str


def _ok(rule: str, reason: str = "allowed") -> Decision:
    return Decision(True, rule, reason)


def _deny(rule: str, reason: str) -> Decision:
    return Decision(False, rule, reason)


@dataclass
class Policy:
    read_roots: list[Path] = field(default_factory=list)
    write_roots: list[Path] = field(default_factory=list)
    audit: AuditLog | None = None

    def __post_init__(self) -> None:
        self.read_roots = [Path(p).resolve() for p in self.read_roots]
        self.write_roots = [Path(p).resolve() for p in self.write_roots]

    # ---- helpers -------------------------------------------------------------------------
    def _log(self, subject: str, target: str, decision: Decision) -> Decision:
        if self.audit is not None:
            self.audit.record("policy", subject=subject, target=target, allowed=decision.allowed,
                              rule=decision.rule, reason=decision.reason)
        return decision

    @staticmethod
    def _inside(path: Path, roots: Sequence[Path]) -> bool:
        for root in roots:
            try:
                path.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    # ---- paths ---------------------------------------------------------------------------
    def check_path(self, path: str | Path, mode: str = "read") -> Decision:
        """mode is 'read' or 'write'. Resolves symlinks and '..' before judging."""
        if mode not in ("read", "write"):
            return self._log("path", str(path), _deny("bad-mode", f"unknown mode {mode!r}"))
        try:
            resolved = Path(path).resolve()
        except (OSError, RuntimeError) as exc:
            return self._log("path", str(path), _deny("unresolvable", str(exc)))

        name = resolved.name.lower()
        is_template = name.endswith((".example", ".sample", ".template"))
        if not is_template and (name in SECRET_NAMES or name.startswith(".env")
                                or resolved.suffix.lower() in SECRET_SUFFIXES):
            return self._log("path", str(path), _deny("secret-file", "secret-like file is off limits"))
        if ".git" in resolved.parts and mode == "write":
            return self._log("path", str(path), _deny("git-internals", "never write inside .git"))

        roots = self.write_roots if mode == "write" else (self.read_roots + self.write_roots)
        if not self._inside(resolved, roots):
            return self._log("path", str(path),
                             _deny("outside-sandbox", f"{mode} outside allowed roots"))
        return self._log("path", str(path), _ok(f"path-{mode}"))

    # ---- commands ------------------------------------------------------------------------
    def check_command(self, argv: Sequence[str], cwd: str | Path) -> Decision:
        """argv is a list (never a shell string). cwd must be inside a write root."""
        text = " ".join(argv)
        if not argv or not all(isinstance(a, str) for a in argv):
            return self._log("command", text, _deny("bad-argv", "argv must be a non-empty list of str"))
        cwd_decision = self._cwd_ok(cwd)
        if not cwd_decision.allowed:
            return self._log("command", text, cwd_decision)
        return self._log("command", text, self._judge_command(list(argv)))

    def _cwd_ok(self, cwd: str | Path) -> Decision:
        try:
            resolved = Path(cwd).resolve()
        except (OSError, RuntimeError) as exc:
            return _deny("bad-cwd", str(exc))
        if not self._inside(resolved, self.write_roots):
            return _deny("cwd-outside-sandbox", "commands may only run inside the sandbox")
        return _ok("cwd")

    def _judge_command(self, argv: list[str]) -> Decision:
        exe = argv[0]
        if exe != sys.executable and ("/" in exe or "\\" in exe):
            return _deny("exe-path", "executables must be bare names (no path tricks)")
        base = exe if exe == sys.executable else exe.lower().removesuffix(".exe")

        if base in PYTEST_NAMES:
            return self._judge_pytest(argv[1:])
        if base == sys.executable or base in PYTHON_NAMES:
            if argv[1:3] == ["-m", "pytest"]:
                return self._judge_pytest(argv[3:])
            return _deny("python-arbitrary", "only `python -m pytest` is allowed")
        if base == "git":
            return self._judge_git(argv[1:])
        return _deny("not-allowlisted", f"{base!r} is not an allowed command")

    @staticmethod
    def _judge_pytest(args: list[str]) -> Decision:
        for a in args:
            flag = a.split("=", 1)[0]
            if flag in PYTEST_DENIED_FLAGS or a.startswith("-p") and len(a) > 2 and not a.startswith("--"):
                return _deny("pytest-flag", f"{a!r} can load code outside the repo")
        return _ok("pytest")

    @staticmethod
    def _judge_git(args: list[str]) -> Decision:
        if not args:
            return _deny("git-empty", "git needs a subcommand")
        sub, rest = args[0], args[1:]
        if sub.startswith("-"):
            return _deny("git-global-flag", "global git flags (-c, -C, --git-dir...) are not allowed")
        if sub in READONLY_GIT:
            return _ok("git-readonly")
        if sub == "worktree":
            if rest and rest[0] in GIT_WORKTREE_OK:
                return _ok("git-worktree")
            return _deny("git-worktree", "only worktree add/remove/list")
        if sub == "branch":
            if rest and all(a in GIT_BRANCH_READ_FLAGS for a in rest):
                return _ok("git-branch-read")
            return _deny("git-branch", "branches may be listed, never deleted or renamed")
        if sub in ("checkout", "switch"):
            if len(rest) == 2 and rest[0] in ("-b", "-c") and rest[1].startswith(BRANCH_PREFIX):
                return _ok("git-new-branch")
            return _deny("git-checkout", f"only creating `{BRANCH_PREFIX}*` branches is allowed")
        if sub == "add":
            if all(not a.startswith("-") or a in ("-A", "--all") for a in rest):
                return _ok("git-add")
            return _deny("git-add", "unsupported add flags")
        if sub == "commit":
            if any(a in GIT_COMMIT_DENIED for a in rest):
                return _deny("git-commit", "no amend / hook bypass")
            return _ok("git-commit")
        if sub == "apply":
            if all(not a.startswith("-") or a in GIT_APPLY_OK_FLAGS for a in rest):
                return _ok("git-apply")
            return _deny("git-apply", "unsupported apply flags")
        return _deny("git-blocked", f"`git {sub}` is blocked (push/merge/reset/clean/rebase/remote...)")

    def check_commit_branch(self, branch: str) -> Decision:
        """Commits are only allowed on throwaway `nightshift/*` branches, never main/master."""
        if branch.startswith(BRANCH_PREFIX) and branch not in ("main", "master"):
            return self._log("commit-branch", branch, _ok("branch-ok"))
        return self._log("commit-branch", branch,
                         _deny("protected-branch", f"commits only on `{BRANCH_PREFIX}*`"))

    # ---- always-denied actions -----------------------------------------------------------
    def check_network(self, target: str) -> Decision:
        return self._log("network", target, _deny("no-network", "outbound network is disabled"))

    # ---- enforce (raise) variants used by tools ------------------------------------------
    def enforce_path(self, path: str | Path, mode: str = "read") -> Path:
        d = self.check_path(path, mode)
        if not d.allowed:
            raise PolicyViolation(d)
        return Path(path).resolve()

    def enforce_command(self, argv: Sequence[str], cwd: str | Path) -> None:
        d = self.check_command(argv, cwd)
        if not d.allowed:
            raise PolicyViolation(d)
