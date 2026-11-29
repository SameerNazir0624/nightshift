"""Persistent kill switch (safety item: Kill Switch).

One action stops everything, mid-run. Three ways to pull it:
  1. `python -m nightshift kill`   (writes the sentinel file from any terminal)
  2. create the `.kill` file by hand
  3. Ctrl+C / SIGTERM in the running process
Running tool calls poll `is_set()` and are cancelled, not finished (see runner.py).
The sentinel intentionally survives process exit; only an explicit operator reset clears it.
"""

from __future__ import annotations

import signal
import threading
from pathlib import Path


class KillSwitchTriggered(Exception):
    """Raised at every checkpoint once the kill switch is engaged."""


class KillSwitch:
    def __init__(self, sentinel: str | Path = ".kill") -> None:
        self.sentinel = Path(sentinel)
        self._event = threading.Event()
        self.reason: str | None = None

    def is_set(self) -> bool:
        return self._event.is_set() or self.sentinel.exists()

    def trigger(self, reason: str = "manual") -> None:
        self.reason = reason
        self._event.set()
        try:
            self.sentinel.write_text(reason + "\n", encoding="utf-8")
        except OSError:
            pass  # the in-process event is enough to stop this process

    def reset(self) -> None:
        """Explicitly clear this process latch and remove the persistent sentinel."""
        self._event.clear()
        self.reason = None
        try:
            self.sentinel.unlink()
        except FileNotFoundError:
            pass

    def check(self) -> None:
        """Call before every step and tool call."""
        if self.is_set():
            if self.reason is None and self.sentinel.exists():
                try:
                    self.reason = self.sentinel.read_text(encoding="utf-8").strip() or "sentinel file"
                except OSError:
                    self.reason = "sentinel file"
            raise KillSwitchTriggered(self.reason or "kill switch engaged")

    def install_signal_handlers(self) -> None:
        """Ctrl+C / SIGTERM (and Ctrl+Break on Windows) engage the switch. Main thread only."""

        def _handler(signum, _frame):  # noqa: ANN001
            self.trigger(f"signal {signum}")

        for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            sig = getattr(signal, name, None)
            if sig is not None:
                signal.signal(sig, _handler)
