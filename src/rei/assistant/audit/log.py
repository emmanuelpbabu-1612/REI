"""Append-only hash-chained JSONL audit log."""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..config.paths import ensure_private_dir
from ..core.clock import Clock, SystemClock
from ..memory.secrets import SecretDetector
from .chain import GENESIS_HASH, ChainStatus, canonical_json, entry_hash, verify_chain


@dataclass(frozen=True)
class AuditEvent:
    trace_id: str
    modality: str = "text"
    tool: str = ""
    redacted_args: dict[str, Any] | None = None
    policy_decision: str = ""
    effective_tier: int = 0
    confirmation_channel: str = ""
    result_status: str = ""
    duration_ms: float = 0.0
    timestamp: float = 0.0
    reason: str = ""
    extra: dict[str, Any] | None = None

    def to_payload(self, detector: SecretDetector) -> dict[str, Any]:
        raw = asdict(self)
        return detector.redact_value(raw)


class AuditLog:
    """Tamper-evident append-only log at 0600 with file locking."""

    def __init__(
        self,
        path: Path | str,
        *,
        clock: Clock | None = None,
        detector: SecretDetector | None = None,
    ) -> None:
        self.path = Path(path)
        self.clock = clock or SystemClock()
        self.detector = detector or SecretDetector()

    def _ensure_file(self) -> None:
        ensure_private_dir(self.path.parent)
        if not self.path.exists():
            fd = os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600)
            os.close(fd)
        os.chmod(self.path, 0o600)

    def _read_entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        entries: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                entries.append(json.loads(line))
        return entries

    def append(self, event: AuditEvent | dict[str, Any]) -> dict[str, Any]:
        if isinstance(event, dict):
            payload = self.detector.redact_value(dict(event))
        else:
            payload = event.to_payload(self.detector)
        if not payload.get("timestamp"):
            payload["timestamp"] = self.clock.now()
        self._ensure_file()
        with self.path.open("a+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                handle.seek(0)
                lines = [line for line in handle.read().splitlines() if line.strip()]
                if lines:
                    prev_hash = json.loads(lines[-1]).get("hash", GENESIS_HASH)
                else:
                    prev_hash = GENESIS_HASH
                entry = {
                    "payload": payload,
                    "prev_hash": prev_hash,
                    "hash": entry_hash(prev_hash, payload),
                }
                handle.seek(0, os.SEEK_END)
                handle.write(canonical_json(entry) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return entry

    def iter_entries(self) -> Iterator[dict[str, Any]]:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield json.loads(line)

    def verify(self) -> ChainStatus:
        try:
            entries = list(self.iter_entries())
        except (json.JSONDecodeError, OSError) as exc:
            count = 0
            try:
                count = sum(
                    1 for line in self.path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                )
            except OSError:
                pass
            return ChainStatus(
                ok=False,
                count=count,
                first_bad_index=count,
                reason=f"unreadable log: {exc}",
            )
        return verify_chain(entries)

    def tail(self, n: int = 20) -> list[dict[str, Any]]:
        if n <= 0:
            return []
        entries = list(self.iter_entries())
        return entries[-n:]
