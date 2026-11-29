"""CLI: watch | run | replay | kill | kill-status | reset | verify-audit | check-llm."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import audit
from .agent import AgentResult, NightShiftAgent
from .audit import AuditLog, redact_secrets
from .config import Settings, build_provider, build_router, load_dotenv, router_enabled
from .killswitch import KillSwitch, KillSwitchTriggered
from .llm import LLMClient, LLMError, Message, RecordingProvider, ReplayProvider, TokenBudget
from .watcher import EventValidationError, EventWatcher, ProcessedStore, load_and_validate_event
from .workspace import WorkspaceManager

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_INVALID_EVENT = 2
EXIT_ESCALATED = 3
EXIT_KILLED = 4


def _outcome_exit_code(outcome: str) -> int:
    if outcome == "fixed":
        return EXIT_OK
    if outcome == "killed":
        return EXIT_KILLED
    if outcome in ("needs-human", "not-reproducible"):
        return EXIT_ESCALATED
    return EXIT_ERROR


def _active_kill_reason(kill: KillSwitch) -> str | None:
    try:
        kill.check()
    except KillSwitchTriggered as exc:
        return redact_secrets(str(exc))
    return None


def _report_active_kill(kill: KillSwitch, audit_log: AuditLog) -> bool:
    reason = _active_kill_reason(kill)
    if reason is None:
        return False
    audit_log.record("kill_switch_active", sentinel=str(kill.sentinel), reason=reason)
    print(
        f"KILL SWITCH ACTIVE ({kill.sentinel}). No event was started. "
        f"Inspect the audit trace, then explicitly run `python -m nightshift reset --sentinel {kill.sentinel}`.",
        file=sys.stderr,
    )
    return True


def _add_runtime_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--repo", action="append", dest="repos", default=None,
                   help="allowlisted repository path (repeatable; default: demo/repo)")
    p.add_argument("--log-root", action="append", dest="log_roots", default=None,
                   help="allowlisted log root (repeatable; default: demo/events)")
    p.add_argument("--workspaces", default="worktrees")
    p.add_argument("--reports", default="reports")
    p.add_argument("--traces", default="traces")
    p.add_argument("--processed", default="traces/processed.json")
    p.add_argument("--sentinel", default=".kill")


def _build_agent_for_repo(
    repo_root: Path,
    *,
    settings: Settings,
    provider,
    workspaces_dir: str | Path,
    reports_dir: str | Path,
    audit_log: AuditLog,
    kill: KillSwitch,
) -> NightShiftAgent:
    mgr = WorkspaceManager(repo_root, workspaces_dir, kill=kill, audit=audit_log)
    client = LLMClient(provider, TokenBudget(settings.max_tokens), audit=audit_log, kill=kill)
    return NightShiftAgent(
        client,
        mgr,
        reports_dir,
        kill=kill,
        audit=audit_log,
        max_steps=settings.max_steps,
    )


def _run_single_event(args: argparse.Namespace, *, force_replay: bool = False) -> int:
    load_dotenv(".env")
    settings = Settings.from_env()
    ks = KillSwitch(args.sentinel)
    ks.install_signal_handlers()

    repos = [Path(r) for r in (args.repos or ["demo/repo"])]
    event_path = Path(args.event_file)
    log_roots = [event_path.resolve().parent, *[Path(r) for r in (args.log_roots or ["demo/events"])]]

    trace_path = Path(args.traces) / f"{event_path.stem}.jsonl"
    audit_log = AuditLog(trace_path)
    if _report_active_kill(ks, audit_log):
        return EXIT_KILLED
    store = ProcessedStore(args.processed)

    try:
        validated = load_and_validate_event(
            event_path,
            allowed_repos=repos,
            allowed_log_roots=log_roots,
            base_dir=Path.cwd(),
            policy_audit=audit_log,
        )
    except EventValidationError as exc:
        audit_log.record("event_rejected", file=str(event_path), reason=str(exc))
        print(f"INVALID EVENT: {exc}", file=sys.stderr)
        return EXIT_INVALID_EVENT

    if store.contains(validated.event.event_id):
        print(json.dumps({"event_id": validated.event.event_id, "status": "already_processed"}))
        return EXIT_OK

    try:
        if force_replay:
            cassette = getattr(args, "cassette", None) or settings.cassette
            provider = ReplayProvider(cassette)
        elif router_enabled():
            provider = build_router(settings, kill=ks, audit=audit_log)   # Gemini -> Groq -> OpenRouter
        else:
            provider = build_provider(settings, kill=ks)
            record_path = getattr(args, "record", None)
            if record_path:
                provider = RecordingProvider(provider, Path(record_path))
    except (LLMError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_ERROR

    agent = _build_agent_for_repo(
        validated.repo_root,
        settings=settings,
        provider=provider,
        workspaces_dir=args.workspaces,
        reports_dir=args.reports,
        audit_log=audit_log,
        kill=ks,
    )
    try:
        result: AgentResult = agent.run(validated.event, validated.log_text)
    except KillSwitchTriggered as exc:
        audit_log.record("kill_switch_interrupted", event_id=validated.event.event_id,
                         reason=redact_secrets(str(exc)))
        print(f"KILL SWITCH ACTIVE: event {validated.event.event_id} was interrupted.", file=sys.stderr)
        return EXIT_KILLED
    except Exception as exc:
        audit_log.record("event_failed", event_id=validated.event.event_id, error=str(exc))
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_ERROR

    if result.outcome != "killed":
        store.mark_completed(result, validated.source_file)

    print(json.dumps({
        "event_id": result.event_id,
        "outcome": result.outcome,
        "classification": result.classification,
        "summary": result.summary,
        "report_path": result.report_path,
        "trace": str(trace_path),
    }))
    if result.outcome == "killed":
        print(
            f"KILL SWITCH ACTIVE ({ks.sentinel}); event {validated.event.event_id} was interrupted. "
            f"Inspect the trace and explicitly reset before restarting.",
            file=sys.stderr,
        )
    return _outcome_exit_code(result.outcome)


def _run_watch(args: argparse.Namespace) -> int:
    load_dotenv(".env")
    settings = Settings.from_env()
    ks = KillSwitch(args.sentinel)
    ks.install_signal_handlers()

    audit_log = AuditLog(Path(args.traces) / "watch.jsonl")
    if _report_active_kill(ks, audit_log):
        return EXIT_KILLED
    try:
        if router_enabled():
            provider = build_router(settings, kill=ks, audit=audit_log)   # Gemini -> Groq -> OpenRouter
        else:
            provider = build_provider(settings, kill=ks)
    except (LLMError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_ERROR

    repos = [Path(r) for r in (args.repos or ["demo/repo"])]
    log_roots = [Path(r) for r in (args.log_roots or ["demo/events"])]

    def factory(repo_root: Path) -> NightShiftAgent:
        return _build_agent_for_repo(
            repo_root,
            settings=settings,
            provider=provider,
            workspaces_dir=args.workspaces,
            reports_dir=args.reports,
            audit_log=audit_log,
            kill=ks,
        )

    watcher = EventWatcher(
        args.incoming,
        args.processed,
        allowed_repos=repos,
        allowed_log_roots=log_roots,
        agent_factory=factory,
        base_dir=Path.cwd(),
        kill=ks,
        audit=audit_log,
        poll_interval_s=args.poll_interval,
    )
    max_polls = 1 if args.once else None
    result = watcher.watch(max_polls=max_polls)
    reason = _active_kill_reason(ks)
    if reason is not None:
        audit_log.record("kill_switch_active", sentinel=str(ks.sentinel), reason=reason)
        print(f"KILL SWITCH ACTIVE ({ks.sentinel}); watch stopped.", file=sys.stderr)
        return EXIT_KILLED
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nightshift")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_kill = sub.add_parser("kill", help="engage the kill switch (stops the running agent)")
    p_kill.add_argument("--sentinel", default=".kill")
    p_kill.add_argument("--reason", default="manual kill from CLI")

    p_reset = sub.add_parser("reset", help="clear the kill switch")
    p_reset.add_argument("--sentinel", default=".kill")

    p_kill_status = sub.add_parser("kill-status", help="report whether the kill switch is active")
    p_kill_status.add_argument("--sentinel", default=".kill")

    p_verify = sub.add_parser("verify-audit", help="check an audit trace has not been tampered with")
    p_verify.add_argument("trace")

    sub.add_parser("check-llm", help="test your LLM key/model with one tiny call (run this first)")

    p_watch = sub.add_parser("watch", help="monitor incoming/ for CI failure events")
    p_watch.add_argument("--incoming", default="incoming")
    p_watch.add_argument("--poll-interval", type=float, default=1.0)
    p_watch.add_argument("--once", action="store_true", help="poll once and exit")
    _add_runtime_args(p_watch)

    p_run = sub.add_parser("run", help="process one incoming event JSON file immediately")
    p_run.add_argument("event_file")
    p_run.add_argument("--record", default=None, help="optional cassette path to record LLM responses")
    _add_runtime_args(p_run)

    p_replay = sub.add_parser("replay", help="replay one event deterministically from a recorded cassette")
    p_replay.add_argument("event_file")
    p_replay.add_argument("--cassette", default=None, help="cassette JSONL path")
    _add_runtime_args(p_replay)

    args = parser.parse_args(argv)

    if args.cmd == "kill":
        KillSwitch(args.sentinel).trigger(args.reason)
        print(f"kill switch ENGAGED ({args.sentinel})")
        return EXIT_OK
    if args.cmd == "reset":
        ks = KillSwitch(args.sentinel)
        was_active = ks.is_set()
        ks.reset()
        print(f"kill switch cleared (was {'active' if was_active else 'inactive'}): {args.sentinel}")
        return EXIT_OK
    if args.cmd == "kill-status":
        ks = KillSwitch(args.sentinel)
        reason = _active_kill_reason(ks)
        if reason is None:
            print(f"kill switch inactive: {args.sentinel}")
            return EXIT_OK
        print(
            f"KILL SWITCH ACTIVE: {args.sentinel} (reason not echoed; reset explicitly after review)",
            file=sys.stderr,
        )
        return EXIT_KILLED
    if args.cmd == "verify-audit":
        result = audit.verify(args.trace)
        if result.ok:
            print(f"OK: {result.entries} entries, chain intact")
            return EXIT_OK
        print(f"TAMPERED/INVALID after {result.entries} good entries: {result.error} "
              f"(seq {result.bad_seq})")
        return EXIT_ERROR
    if args.cmd == "check-llm":
        return check_llm()
    if args.cmd == "watch":
        return _run_watch(args)
    if args.cmd == "run":
        return _run_single_event(args, force_replay=False)
    if args.cmd == "replay":
        return _run_single_event(args, force_replay=True)
    return 2


def check_llm() -> int:
    loaded = load_dotenv(".env")
    s = Settings.from_env()
    print(f".env loaded: {loaded} | provider={s.provider} model={s.model} "
          f"key={'set' if s.api_key else 'MISSING'}")
    try:
        provider = build_provider(s)
        t0 = time.monotonic()
        resp = provider.complete("You are a health check.", [Message("user", "Reply with exactly: OK")],
                                 max_output_tokens=64)
    except LLMError as exc:
        print(f"FAIL: {exc}")
        return 1
    print(f"PASS: model={resp.model} reply={resp.text.strip()[:40]!r} "
          f"tokens={resp.prompt_tokens}+{resp.output_tokens} "
          f"time={time.monotonic() - t0:.1f}s attempts={resp.attempts}")
    skipped = getattr(provider, "skipped", {})
    if skipped:
        print(f"note: skipped models -> {skipped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
