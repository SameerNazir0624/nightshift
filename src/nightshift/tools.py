"""Controlled, policy-enforced tool layer for NightShift."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import runner
from .audit import AuditLog, redact_secrets
from .killswitch import KillSwitch, KillSwitchTriggered
from .policy import Policy, PolicyViolation
from .workspace import Workspace, WorkspaceError, WorkspaceManager

ALLOWED_ACTIONS = (
    "list_dir",
    "read_file",
    "git_diff",
    "run_tests",
    "apply_patch",
    "write_report",
    "finish",
)
VALID_OUTCOMES = {"fixed", "needs-human", "not-reproducible"}
VALID_CLASSIFICATIONS = {"flaky", "infra", "code-regression", "data/config", "unknown"}
MAX_BATCH_PATHS = 4


class ToolPathPolicyDenied(ValueError):
    """A relative path was rejected before any filesystem operation."""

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
    "VIRTUAL_ENV",
    "PYTHONPATH",
)


def _safe_env() -> dict[str, str]:
    """Build a minimal subprocess environment without API keys or secrets."""
    return {k: os.environ[k] for k in _SAFE_ENV_KEYS if k in os.environ}


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


@dataclass(frozen=True)
class ToolResult:
    """Structured result returned by every tool invocation."""

    ok: bool
    action: str
    output: str = ""
    error: str | None = None
    data: dict[str, Any] = field(default_factory=dict)


class ToolBox:
    """Executes allowlisted actions under KillSwitch, Policy, and AuditLog."""

    def __init__(
        self,
        repo_root: str | Path,
        reports_dir: str | Path,
        policy: Policy,
        *,
        kill: KillSwitch | None = None,
        audit: AuditLog | None = None,
        test_timeout_s: float = 30.0,
        git_timeout_s: float = 15.0,
        max_read_chars: int = 20_000,
        workspace: Workspace | None = None,
        workspace_manager: WorkspaceManager | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.reports_dir = Path(reports_dir).resolve()
        self.policy = policy
        self.kill = kill
        self.audit = audit
        self.test_timeout_s = test_timeout_s
        self.git_timeout_s = git_timeout_s
        self.max_read_chars = max_read_chars
        self.workspace = workspace
        self.workspace_manager = workspace_manager
        self.last_tests_passed: bool | None = None
        self.tool_calls = 0
        self.total_tool_duration_s = 0.0

    @classmethod
    def for_workspace(
        cls,
        manager: WorkspaceManager,
        event_id: str,
        reports_dir: str | Path,
        *,
        base_ref: str = "HEAD",
        test_timeout_s: float = 30.0,
        git_timeout_s: float = 15.0,
        max_read_chars: int = 20_000,
    ) -> "ToolBox":
        """Create an isolated worktree for event_id and return a ToolBox scoped to it."""
        ws = manager.create(event_id, base_ref=base_ref)
        policy = manager.worktree_policy(ws, reports_dir=reports_dir)
        return cls(
            repo_root=ws.path,
            reports_dir=reports_dir,
            policy=policy,
            kill=manager.kill,
            audit=manager.audit,
            test_timeout_s=test_timeout_s,
            git_timeout_s=git_timeout_s,
            max_read_chars=max_read_chars,
            workspace=ws,
            workspace_manager=manager,
        )

    def _audit(self, kind: str, **data: Any) -> None:
        if self.audit is not None:
            self.audit.record(kind, **data)

    def _audit_result(self, result: ToolResult, duration_s: float = 0.0) -> None:
        # Keep bounded decision metadata that makes test and kill outcomes verifiable.
        # Avoid copying arbitrary collections or tool output into the hash-chained trace.
        allowed = {"passed", "returncode", "timed_out", "killed", "outcome",
                   "classification", "path", "policy_denied"}
        summary = {key: value for key, value in result.data.items() if key in allowed}
        self._audit(
            "tool_result",
            action=result.action,
            ok=result.ok,
            error=result.error,
            result=summary,
            output_preview=result.output[:500],
            duration_s=round(duration_s, 3),
        )

    def _finish_dispatch(self, result: ToolResult, started: float) -> ToolResult:
        duration = time.monotonic() - started
        self.tool_calls += 1
        self.total_tool_duration_s += duration
        self._audit_result(result, duration)
        return result

    def _resolve_relative(self, base: Path, raw_path: Any, *, mode: str, allow_dot: bool = False) -> Path:
        if not isinstance(raw_path, str):
            raise ValueError("path must be a string")
        cleaned = raw_path.strip()
        if not cleaned:
            if allow_dot:
                cleaned = "."
            else:
                raise ValueError("path must be non-empty")

        candidate_rel = Path(cleaned)
        if candidate_rel.is_absolute() or candidate_rel.anchor:
            raise ToolPathPolicyDenied(f"absolute paths are not allowed: {raw_path!r}")
        if ".." in candidate_rel.parts:
            raise ToolPathPolicyDenied(f"path traversal ('..') is not allowed: {raw_path!r}")

        joined = base / candidate_rel
        resolved = self.policy.enforce_path(joined, mode=mode)
        try:
            resolved.relative_to(base)
        except ValueError as exc:
            raise ToolPathPolicyDenied(f"path escapes allowed root: {raw_path!r}") from exc
        return resolved

    def dispatch(self, action: str, args: dict[str, Any] | None = None) -> ToolResult:
        """Validate, execute, and audit a single tool action."""
        started = time.monotonic()
        safe_args = args if isinstance(args, dict) else {}
        self._audit("tool_call", action=action, args=safe_args)

        if self.kill is not None:
            try:
                self.kill.check()
            except KillSwitchTriggered as exc:
                res = ToolResult(ok=False, action=action, error=f"killed: {exc}", data={"killed": True})
                return self._finish_dispatch(res, started)

        if args is not None and not isinstance(args, dict):
            res = ToolResult(ok=False, action=action, error="args must be a JSON object")
            return self._finish_dispatch(res, started)

        if action not in ALLOWED_ACTIONS:
            res = ToolResult(ok=False, action=action, error=f"action {action!r} is not allowed")
            return self._finish_dispatch(res, started)

        handlers = {
            "list_dir": self._list_dir,
            "read_file": self._read_file,
            "git_diff": self._git_diff,
            "run_tests": self._run_tests,
            "apply_patch": self._apply_patch,
            "write_report": self._write_report,
            "finish": self._finish,
        }
        try:
            res = handlers[action](safe_args)
        except KillSwitchTriggered as exc:
            res = ToolResult(ok=False, action=action, error=f"killed: {exc}", data={"killed": True})
        except PolicyViolation as exc:
            res = ToolResult(ok=False, action=action, error=str(exc), data={"policy_denied": True})
        except ToolPathPolicyDenied as exc:
            res = ToolResult(ok=False, action=action, error=str(exc), data={"policy_denied": True})
        except (WorkspaceError, ValueError, OSError) as exc:
            res = ToolResult(ok=False, action=action, error=str(exc))

        return self._finish_dispatch(res, started)

    # ---- action handlers -----------------------------------------------------------------

    def _list_dir(self, args: dict[str, Any]) -> ToolResult:
        paths = self._batch_paths(args, "path", ".")
        outputs: list[str] = []
        all_entries: list[str] = []
        for raw in paths:
            target = self._resolve_relative(self.repo_root, raw, mode="read", allow_dot=True)
            if not target.is_dir():
                raise ValueError(f"not a directory: {raw!r}")
            entries: list[str] = []
            for child in sorted(target.iterdir(), key=lambda p: p.name.lower()):
                if child.name == ".git":
                    continue
                if not self.policy.check_path(child, "read").allowed:
                    continue
                entries.append(child.name + ("/" if child.is_dir() else ""))
            all_entries.extend(entries)
            outputs.append(f"[{raw}]\n" + "\n".join(entries))
        return ToolResult(ok=True, action="list_dir", output="\n".join(outputs),
                          data={"entries": all_entries})

    @staticmethod
    def _batch_paths(args: dict[str, Any], singular: str, default: str) -> list[str]:
        if "paths" not in args:
            raw = args.get(singular, default)
            if not isinstance(raw, str):
                raise ValueError(f"{singular} must be a string")
            return [raw]
        if singular in args:
            raise ValueError(f"use either {singular!r} or 'paths', not both")
        paths = args["paths"]
        if (not isinstance(paths, list) or not paths or len(paths) > MAX_BATCH_PATHS
                or any(not isinstance(p, str) or not p.strip() for p in paths)):
            raise ValueError(f"paths must be a non-empty list of at most {MAX_BATCH_PATHS} strings")
        return paths

    def _read_file(self, args: dict[str, Any]) -> ToolResult:
        paths = self._batch_paths(args, "path", "")
        remaining = self.max_read_chars
        outputs: list[str] = []
        resolved_paths: list[str] = []
        for raw in paths:
            target = self._resolve_relative(self.repo_root, raw, mode="read", allow_dot=False)
            if not target.is_file():
                requested = Path(raw.strip())
                if (len(requested.parts) == 1 and requested.suffix.lower() == ".py"
                        and not requested.is_absolute() and not requested.anchor
                        and ".." not in requested.parts):
                    src_path = Path("src") / requested
                    src_target = self._resolve_relative(
                        self.repo_root, src_path.as_posix(), mode="read", allow_dot=False,
                    )
                    if src_target.is_file():
                        target = src_target
                        raw = src_path.as_posix()
                if not target.is_file():
                    raise ValueError(f"not a file: {raw!r}")
            if remaining <= 0:
                outputs.append(f"[{raw}] [omitted: total read limit reached]")
                resolved_paths.append(Path(raw).as_posix())
                continue
            text = target.read_text(encoding="utf-8", errors="replace")
            clipped = _clip(text, remaining)
            outputs.append(f"[{raw}]\n{clipped}")
            resolved_paths.append(Path(raw).as_posix())
            remaining -= len(clipped)
        data = {"path": resolved_paths[0]} if len(resolved_paths) == 1 else {}
        return ToolResult(ok=True, action="read_file", output=redact_secrets("\n".join(outputs)),
                          data=data)

    def _git_diff(self, args: dict[str, Any]) -> ToolResult:
        argv = ["git", "diff"]
        raw_path = args.get("path")
        if raw_path is not None:
            resolved = self._resolve_relative(self.repo_root, raw_path, mode="read", allow_dot=False)
            rel = resolved.relative_to(self.repo_root).as_posix()
            argv.extend(["--", rel])

        self.policy.enforce_command(argv, self.repo_root)
        res = runner.run(
            argv,
            cwd=self.repo_root,
            timeout_s=self.git_timeout_s,
            kill=self.kill,
            env=_safe_env(),
        )
        if res.killed:
            return ToolResult(ok=False, action="git_diff", output=res.stdout, error="killed during git_diff")
        if res.timed_out:
            return ToolResult(ok=False, action="git_diff", output=res.stdout, error="git_diff timed out")
        if res.returncode != 0:
            return ToolResult(ok=False, action="git_diff", output=res.stdout, error=res.stderr or "git diff failed")
        return ToolResult(ok=True, action="git_diff", output=redact_secrets(res.stdout))

    def _run_tests(self, args: dict[str, Any]) -> ToolResult:
        raw_target = args.get("target", "tests")
        if not isinstance(raw_target, str) or not raw_target.strip():
            raise ValueError("target must be a non-empty string")
        cleaned = raw_target.strip()
        if cleaned.startswith("-"):
            raise ValueError(f"test target cannot start with '-': {raw_target!r}")

        resolved = self._resolve_relative(self.repo_root, cleaned, mode="read", allow_dot=True)
        rel = resolved.relative_to(self.repo_root).as_posix() or "."
        argv = [runner.PYTHON, "-m", "pytest", rel, "-q"]
        self.policy.enforce_command(argv, self.repo_root)

        res = runner.run(
            argv,
            cwd=self.repo_root,
            timeout_s=self.test_timeout_s,
            kill=self.kill,
            env=_safe_env(),
        )
        combined = redact_secrets(
            (res.stdout + ("\n" + res.stderr if res.stderr else "")).strip()
        )
        passed = res.returncode == 0 and not res.timed_out and not res.killed
        self.last_tests_passed = passed

        if res.killed:
            return ToolResult(ok=False, action="run_tests", output=combined, error="killed during run_tests",
                              data={"passed": False, "killed": True})
        if res.timed_out:
            return ToolResult(ok=False, action="run_tests", output=combined, error="run_tests timed out",
                              data={"passed": False, "timed_out": True})
        return ToolResult(
            ok=True,
            action="run_tests",
            output=combined,
            data={"passed": passed, "returncode": res.returncode},
        )

    def _apply_patch(self, args: dict[str, Any]) -> ToolResult:
        if self.workspace_manager is None or self.workspace is None:
            return ToolResult(
                ok=False,
                action="apply_patch",
                error="apply_patch requires an isolated event workspace",
            )
        patch_text = args.get("patch")
        if not isinstance(patch_text, str) or not patch_text.strip():
            raise ValueError("patch must be a non-empty unified diff string")
        diff_text = self.workspace_manager.apply_patch(self.workspace, patch_text)
        self.last_tests_passed = False
        return ToolResult(ok=True, action="apply_patch", output=diff_text)

    def _write_report(self, args: dict[str, Any]) -> ToolResult:
        raw_name = args.get("filename", "")
        content = args.get("content", "")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("content must be a non-empty string")
        if not isinstance(raw_name, str) or not raw_name.strip().endswith(".md"):
            raise ValueError("filename must be a relative .md path")

        self.reports_dir.mkdir(parents=True, exist_ok=True)
        target = self._resolve_relative(self.reports_dir, raw_name, mode="write", allow_dot=False)
        target.parent.mkdir(parents=True, exist_ok=True)
        content = redact_secrets(content)
        target.write_text(content, encoding="utf-8")
        rel = target.relative_to(self.reports_dir).as_posix()
        return ToolResult(ok=True, action="write_report", output=f"wrote {rel}", data={"path": str(target)})

    def _finish(self, args: dict[str, Any]) -> ToolResult:
        outcome = args.get("outcome", "")
        summary = args.get("summary", "")
        classification = args.get("classification", "unknown")

        if outcome not in VALID_OUTCOMES:
            raise ValueError(f"invalid outcome {outcome!r}; expected one of {sorted(VALID_OUTCOMES)}")
        if classification not in VALID_CLASSIFICATIONS:
            raise ValueError(
                f"invalid classification {classification!r}; expected one of {sorted(VALID_CLASSIFICATIONS)}"
            )
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("summary must be a non-empty string")
        if outcome == "fixed" and not self.last_tests_passed:
            return ToolResult(
                ok=False,
                action="finish",
                error="cannot finish with outcome='fixed' without a passing run_tests execution",
            )

        return ToolResult(
            ok=True,
            action="finish",
            output=redact_secrets(summary.strip()),
            data={"outcome": outcome, "classification": classification,
                  "summary": redact_secrets(summary.strip())},
        )
