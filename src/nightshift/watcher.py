"""Sequential incoming-event watcher with strict validation and durable idempotency."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from .agent import AgentResult, Event, NightShiftAgent
from .audit import AuditLog
from .killswitch import KillSwitch, KillSwitchTriggered
from .llm import NIGHTSHIFT_ACTION_SCHEMA
from .policy import Policy, PolicyViolation
from .workspace import WorkspaceError, WorkspaceManager, validate_event_id

DEFAULT_POLL_INTERVAL_S = 1.0
DEFAULT_MAX_LOG_BYTES = 256_000


class EventValidationError(ValueError):
    """Raised when an incoming event file fails schema or safety validation."""


@dataclass(frozen=True)
class ValidatedEvent:
    """Validated event paired with its resolved repo path and loaded log text."""

    source_file: Path
    event: Event
    repo_root: Path
    log_text: str


class ProcessedStore:
    """Durable JSON record of completed event IDs (atomic write + fsync)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._records: dict[str, dict[str, Any]] = self._load()

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        recs = data.get("processed", {})
        return dict(recs) if isinstance(recs, dict) else {}

    def contains(self, event_id: str) -> bool:
        return event_id in self._records

    def get(self, event_id: str) -> dict[str, Any] | None:
        return self._records.get(event_id)

    def mark_completed(self, result: AgentResult, source_file: Path) -> None:
        self._records[result.event_id] = {
            "outcome": result.outcome,
            "classification": result.classification,
            "summary": result.summary,
            "report_path": result.report_path,
            "source_file": str(source_file),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        payload = json.dumps({"processed": self._records}, indent=2, sort_keys=True) + "\n"
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)


def _check_safe_path_str(raw: Any, field_name: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise EventValidationError(f"{field_name} must be a non-empty string")
    p = Path(raw.strip())
    if ".." in p.parts:
        raise EventValidationError(f"{field_name} must not contain '..': {raw!r}")
    return p


def load_and_validate_event(
    event_file: str | Path,
    *,
    allowed_repos: Sequence[Path],
    allowed_log_roots: Sequence[Path],
    base_dir: Path | None = None,
    policy_audit: AuditLog | None = None,
    max_log_bytes: int = DEFAULT_MAX_LOG_BYTES,
) -> ValidatedEvent:
    """Parse and strictly validate an event JSON file and load its build log safely."""
    ef = Path(event_file)
    try:
        raw_text = ef.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, ValueError) as exc:
        raise EventValidationError(f"malformed event JSON in {ef.name}: {exc}") from exc

    if not isinstance(data, dict):
        raise EventValidationError("event JSON root must be an object")

    for req in ("event_id", "repo_path", "timestamp", "log_file"):
        if req not in data or not isinstance(data[req], str) or not data[req].strip():
            raise EventValidationError(f"missing or invalid required field {req!r}")

    try:
        event_id = validate_event_id(data["event_id"])
    except WorkspaceError as exc:
        raise EventValidationError(str(exc)) from exc

    timestamp = data["timestamp"].strip()
    root_dir = (base_dir or Path.cwd()).resolve()

    repo_rel = _check_safe_path_str(data["repo_path"], "repo_path")
    repo_candidate = (repo_rel if repo_rel.is_absolute() else root_dir / repo_rel)
    repo_policy = Policy(read_roots=list(allowed_repos), write_roots=[], audit=policy_audit)
    try:
        repo_root = repo_policy.enforce_path(repo_candidate, mode="read")
    except PolicyViolation as exc:
        raise EventValidationError(f"repo_path not allowlisted: {exc}") from exc
    if not repo_root.is_dir():
        raise EventValidationError(f"repo_path does not exist: {repo_root}")

    log_rel = _check_safe_path_str(data["log_file"], "log_file")
    if log_rel.is_absolute():
        log_candidate = log_rel
    else:
        # Prefer relative to base_dir; fall back to event file's directory if present there.
        log_candidate = root_dir / log_rel
        if not log_candidate.exists() and (ef.parent / log_rel).exists():
            log_candidate = ef.parent / log_rel

    log_policy = Policy(read_roots=list(allowed_log_roots), write_roots=[], audit=policy_audit)
    try:
        log_path = log_policy.enforce_path(log_candidate, mode="read")
    except PolicyViolation as exc:
        raise EventValidationError(f"log_file outside allowed roots: {exc}") from exc
    if not log_path.is_file():
        raise EventValidationError(f"log_file does not exist: {log_path}")

    raw_bytes = log_path.read_bytes()[:max_log_bytes]
    log_text = raw_bytes.decode("utf-8", errors="replace")

    test_cmd_raw = data.get("test_command", ("pytest", "tests"))
    if not isinstance(test_cmd_raw, list) or not all(isinstance(x, str) for x in test_cmd_raw):
        if not isinstance(test_cmd_raw, tuple):
            raise EventValidationError("test_command must be a list of strings")
    branch = data.get("branch", "main")
    commit = data.get("commit", "HEAD")
    response_format = data.get("response_format", "json_object")
    summary = data.get("summary", "")
    if not isinstance(branch, str) or not isinstance(commit, str) or not isinstance(summary, str):
        raise EventValidationError("branch, commit, and summary must be strings")
    if not isinstance(response_format, str) or response_format not in ("json_object", "json_schema"):
        raise EventValidationError("response_format must be 'json_object' or 'json_schema'")
    if response_format == "json_schema" and NIGHTSHIFT_ACTION_SCHEMA is None:
        raise EventValidationError("json_schema response format is unavailable")

    event = Event(
        event_id=event_id,
        repo_path=str(repo_root),
        branch=branch,
        commit=commit,
        test_command=tuple(str(x) for x in test_cmd_raw),
        log_file=str(log_path),
        summary=summary,
        response_format=response_format,
    )
    return ValidatedEvent(source_file=ef.resolve(), event=event, repo_root=repo_root, log_text=log_text)


AgentFactory = Callable[[Path], NightShiftAgent]


class EventWatcher:
    """Polls incoming/ sequentially, validates events, and invokes NightShiftAgent."""

    def __init__(
        self,
        incoming_dir: str | Path,
        processed_file: str | Path,
        *,
        allowed_repos: Sequence[str | Path],
        allowed_log_roots: Sequence[str | Path] | None = None,
        agent_factory: AgentFactory,
        base_dir: str | Path | None = None,
        kill: KillSwitch | None = None,
        audit: AuditLog | None = None,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
        max_log_bytes: int = DEFAULT_MAX_LOG_BYTES,
    ) -> None:
        self.incoming_dir = Path(incoming_dir).resolve()
        self.store = ProcessedStore(processed_file)
        self.allowed_repos = [Path(p).resolve() for p in allowed_repos]
        default_logs = [self.incoming_dir]
        if allowed_log_roots:
            default_logs.extend(Path(p).resolve() for p in allowed_log_roots)
        self.allowed_log_roots = default_logs
        self.agent_factory = agent_factory
        self.base_dir = Path(base_dir).resolve() if base_dir is not None else Path.cwd().resolve()
        self.kill = kill
        self.audit = audit
        self.poll_interval_s = poll_interval_s
        self.max_log_bytes = max_log_bytes
        self._seen_files: set[str] = set()

    def _audit(self, kind: str, **data: Any) -> None:
        if self.audit is not None:
            self.audit.record(kind, **data)

    def _check_kill(self) -> None:
        if self.kill is not None:
            self.kill.check()

    def _sleep_interruptible(self, seconds: float) -> None:
        deadline = time.monotonic() + max(0.0, seconds)
        while time.monotonic() < deadline:
            self._check_kill()
            time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))

    def process_file(self, event_file: Path) -> AgentResult | None:
        """Validate and process a single event file. Returns AgentResult or None if skipped/rejected."""
        self._check_kill()
        self._audit("event_discovered", file=str(event_file))

        try:
            validated = load_and_validate_event(
                event_file,
                allowed_repos=self.allowed_repos,
                allowed_log_roots=self.allowed_log_roots,
                base_dir=self.base_dir,
                policy_audit=self.audit,
                max_log_bytes=self.max_log_bytes,
            )
        except EventValidationError as exc:
            self._audit("event_rejected", file=str(event_file), reason=str(exc))
            return None

        ev = validated.event
        if self.store.contains(ev.event_id):
            self._audit("event_skipped_duplicate", event_id=ev.event_id, file=str(event_file))
            return None

        self._audit("event_validated", event_id=ev.event_id, repo=str(validated.repo_root))
        self._audit("event_start", event_id=ev.event_id)

        try:
            agent = self.agent_factory(validated.repo_root)
            result = agent.run(ev, validated.log_text)
        except KillSwitchTriggered:
            self._audit("event_interrupted", event_id=ev.event_id, reason="kill switch")
            raise
        except Exception as exc:
            self._audit("event_failed", event_id=ev.event_id, error=str(exc))
            return None

        if result.outcome == "killed":
            self._audit("event_interrupted", event_id=ev.event_id, reason=result.summary)
            return result

        self.store.mark_completed(result, validated.source_file)
        self._audit(
            "event_completed",
            event_id=ev.event_id,
            outcome=result.outcome,
            classification=result.classification,
            report_path=result.report_path,
        )
        return result

    def poll_once(self) -> list[AgentResult]:
        """Scan incoming_dir once and process new *.json files sequentially."""
        self._check_kill()
        self.incoming_dir.mkdir(parents=True, exist_ok=True)
        results: list[AgentResult] = []
        processed_name = self.store.path.name

        for path in sorted(self.incoming_dir.glob("*.json"), key=lambda p: p.name):
            self._check_kill()
            if path.name == processed_name:
                continue
            key = str(path.resolve())
            if key in self._seen_files:
                continue
            self._seen_files.add(key)
            res = self.process_file(path)
            if res is not None:
                results.append(res)
        return results

    def watch(self, *, max_polls: int | None = None) -> int:
        """Poll continuously until KillSwitch, KeyboardInterrupt, or max_polls."""
        polls = 0
        try:
            while True:
                self._check_kill()
                self.poll_once()
                polls += 1
                if max_polls is not None and polls >= max_polls:
                    return 0
                self._sleep_interruptible(self.poll_interval_s)
        except (KillSwitchTriggered, KeyboardInterrupt):
            return 0
