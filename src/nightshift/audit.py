"""Append-only, hash-chained audit trail (safety item: Audit Trail).

Every decision, tool call and result is one JSON line. Each line carries the hash of the
previous line, so editing or deleting any earlier line is detectable with `verify()`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

GENESIS = "0" * 64

_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_-]{6,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"\bgsk_[A-Za-z0-9_-]{12,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{12,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(
        r'''(?i)(\b(?:authorization|proxy-authorization|x-api-key|x-goog-api-key)["']?\s*[:=]\s*["']?)[^,;"'}\r\n]+'''
    ),
    re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(r"(?i)(\b(?:api[_-]?key|access[_-]?token|secret|password)\s*[=:]\s*)[^\s,;]+"),
)


def redact_secrets(text: str) -> str:
    """Redact common credential formats before they enter prompts or artifacts."""
    safe = text
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            safe = pattern.sub(lambda match: match.group(1) + "[REDACTED]", safe)
        else:
            safe = pattern.sub("[REDACTED]", safe)
    return safe


def _redact(value: Any) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact(item) for item in value)
    if isinstance(value, dict):
        return {key: _redact(item) for key, item in value.items()}
    return value


def _canonical(obj: dict[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _digest(prev: str, body: dict[str, Any]) -> str:
    return hashlib.sha256((prev + "\n" + _canonical(body)).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    entries: int
    error: str | None = None
    bad_seq: int | None = None


class AuditLog:
    """Append-only JSONL log. Safe to reopen: it continues the existing chain."""

    def __init__(self, path: str | Path, run_id: str | None = None) -> None:
        self.path = Path(path)
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq, self._prev = self._resume()

    def _resume(self) -> tuple[int, str]:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return 0, GENESIS
        last = None
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    last = line
        if last is None:
            return 0, GENESIS
        entry = json.loads(last)
        return int(entry["seq"]) + 1, str(entry["hash"])

    def record(self, kind: str, **data: Any) -> dict[str, Any]:
        """Append one entry and flush it to disk before returning."""
        with self._lock:
            data = _redact(data)
            body = {
                "seq": self._seq,
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "run_id": self.run_id,
                "kind": kind,
                "data": data,
                "prev": self._prev,
            }
            digest = _digest(self._prev, body)
            entry = {**body, "hash": digest}
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(_canonical(entry) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            self._seq += 1
            self._prev = digest
            return entry


def read(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield entries in order (used by `replay`)."""
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def verify(path: str | Path) -> VerifyResult:
    """Recompute the chain. Detects edits, deletions, reordering and truncated middles."""
    prev = GENESIS
    count = 0
    try:
        for expected_seq, entry in enumerate(read(path)):
            stored_hash = entry.get("hash")
            body = {k: v for k, v in entry.items() if k != "hash"}
            if entry.get("seq") != expected_seq:
                return VerifyResult(False, count, "sequence gap or reorder", entry.get("seq"))
            if entry.get("prev") != prev:
                return VerifyResult(False, count, "broken chain link", entry.get("seq"))
            if _digest(prev, body) != stored_hash:
                return VerifyResult(False, count, "entry was modified", entry.get("seq"))
            prev = stored_hash
            count += 1
    except (json.JSONDecodeError, OSError) as exc:
        return VerifyResult(False, count, f"unreadable log: {exc}")
    return VerifyResult(True, count)
