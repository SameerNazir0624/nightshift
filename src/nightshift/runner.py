"""Cancellable subprocess runner. Pending tool calls are killed when the switch is pulled."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .killswitch import KillSwitch

MAX_OUTPUT_CHARS = 20_000


@dataclass(frozen=True)
class RunResult:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    killed: bool = False
    duration_s: float = 0.0


def _terminate(proc: subprocess.Popen) -> None:
    """Forcefully terminate proc (and its process tree/group) without raising."""
    try:
        if os.name == "nt":
            res = subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                check=False,
                timeout=5.0,
            )
            if res.returncode != 0 or proc.poll() is None:
                proc.kill()
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError, subprocess.SubprocessError):
        try:
            proc.kill()
        except OSError:
            pass


def _decode_partial(data: str | bytes | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def _terminate_and_collect(proc: subprocess.Popen, timeout_s: float = 2.0) -> tuple[str, str]:
    """Terminate proc, reap it, and collect output within a bounded timeout."""
    _terminate(proc)
    try:
        out, err = proc.communicate(timeout=timeout_s)
        return out or "", err or ""
    except subprocess.TimeoutExpired as exc:
        try:
            proc.kill()
        except OSError:
            pass
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass
        try:
            proc.wait(timeout=timeout_s)
        except (subprocess.TimeoutExpired, OSError):
            pass
        return _decode_partial(exc.stdout), _decode_partial(exc.stderr)


def _clip(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + f"\n...[truncated {len(text) - MAX_OUTPUT_CHARS} chars]"


def run(
    argv: Sequence[str],
    cwd: str | Path,
    timeout_s: float = 120.0,
    kill: KillSwitch | None = None,
    env: dict[str, str] | None = None,
) -> RunResult:
    """Run argv (never through a shell). Stops on timeout or when the kill switch is set."""
    popen_kwargs: dict = {}
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    start = time.monotonic()
    proc = subprocess.Popen(
        list(argv),
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
        env=env,
        **popen_kwargs,
    )
    out, err = "", ""
    while True:
        try:
            out, err = proc.communicate(timeout=0.1)
            return RunResult(proc.returncode, _clip(out or ""), _clip(err or ""),
                             duration_s=time.monotonic() - start)
        except subprocess.TimeoutExpired:
            pass
        if kill is not None and kill.is_set():
            out, err = _terminate_and_collect(proc)
            return RunResult(None, _clip(out), _clip(err), killed=True,
                             duration_s=time.monotonic() - start)
        if time.monotonic() - start > timeout_s:
            out, err = _terminate_and_collect(proc)
            return RunResult(None, _clip(out), _clip(err), timed_out=True,
                             duration_s=time.monotonic() - start)


PYTHON = sys.executable
