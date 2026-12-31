"""SQLite FTS5 backed memory store with secret rejection."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.clock import Clock, SystemClock
from .secrets import SecretDetector

_SCHEMA_PATH = Path(__file__).with_name("schema.sql")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


class MemoryErrorBase(RuntimeError):
    """Base class for memory store errors."""


class MemoryWriteRejected(MemoryErrorBase):
    """Raised when a write looks secret-bearing or is unconfirmed."""


class MemoryNotFound(MemoryErrorBase):
    """Raised when a memory id does not exist."""


@dataclass
class MemoryItem:
    kind: str
    key: str
    value: str
    source: str = ""
    provenance: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0
    confirmed_by_user: bool = True
    sensitivity: str = "normal"
    expires_at: float | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "key": self.key,
            "value": self.value,
            "source": self.source,
            "provenance": self.provenance,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "confirmed_by_user": self.confirmed_by_user,
            "sensitivity": self.sensitivity,
            "expires_at": self.expires_at,
        }


class MemoryStore:
    """Small, user-confirmed, secret-free memory store."""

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
        self._conn: sqlite3.Connection | None = None

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.path.parent, 0o700)
        except OSError:  # pragma: no cover - best effort on odd filesystems
            pass
        existed = self.path.exists()
        if not existed:
            self.path.touch(mode=0o600)
        os.chmod(self.path, 0o600)
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
        conn.commit()
        self._conn = conn
        try:
            os.chmod(self.path, 0o600)
        except OSError:  # pragma: no cover
            pass

    def _connection(self) -> sqlite3.Connection:
        if self._conn is None:
            self.initialize()
        assert self._conn is not None
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _check_text(self, *, key: str, value: str) -> None:
        if not key.strip():
            raise MemoryWriteRejected("memory key must not be empty")
        if not value.strip():
            raise MemoryWriteRejected("memory value must not be empty")
        for field_name, text in (("key", key), ("value", value)):
            if self.detector.contains_secret(text):
                raise MemoryWriteRejected(
                    f"memory {field_name} appears to contain a secret"
                )

    def put(self, item: MemoryItem) -> str:
        if not item.confirmed_by_user:
            raise MemoryWriteRejected(
                "memory writes require explicit user confirmation"
            )
        self._check_text(key=item.key, value=item.value)
        now = self.clock.now()
        if item.created_at == 0.0:
            item.created_at = now
        item.updated_at = now
        conn = self._connection()
        conn.execute(
            """
            INSERT INTO memories (
                id, kind, key, value, source, provenance, created_at,
                updated_at, confirmed_by_user, sensitivity, expires_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item.id,
                item.kind,
                item.key,
                item.value,
                item.source,
                item.provenance,
                item.created_at,
                item.updated_at,
                int(item.confirmed_by_user),
                item.sensitivity,
                item.expires_at,
            ),
        )
        conn.commit()
        return item.id

    def _row_to_item(self, row: sqlite3.Row) -> MemoryItem:
        return MemoryItem(
            id=row["id"],
            kind=row["kind"],
            key=row["key"],
            value=row["value"],
            source=row["source"],
            provenance=row["provenance"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            confirmed_by_user=bool(row["confirmed_by_user"]),
            sensitivity=row["sensitivity"],
            expires_at=row["expires_at"],
        )

    def get(self, item_id: str) -> MemoryItem:
        row = self._connection().execute(
            "SELECT * FROM memories WHERE id = ?", (item_id,)
        ).fetchone()
        if row is None:
            raise MemoryNotFound(item_id)
        return self._row_to_item(row)

    def list(self, kind: str | None = None) -> list[MemoryItem]:
        conn = self._connection()
        now = self.clock.now()
        if kind is None:
            rows = conn.execute(
                "SELECT * FROM memories WHERE expires_at IS NULL OR expires_at > ? "
                "ORDER BY created_at, id",
                (now,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM memories WHERE kind = ? "
                "AND (expires_at IS NULL OR expires_at > ?) "
                "ORDER BY created_at, id",
                (kind, now),
            ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def search(self, query: str, limit: int = 5) -> list[MemoryItem]:
        tokens = _TOKEN_RE.findall(query)
        if not tokens:
            return []
        # Quote every token so user input cannot inject FTS operators.
        match = " AND ".join(f'"{token}"' for token in tokens[:20])
        rows = self._connection().execute(
            "SELECT m.* FROM memories_fts f JOIN memories m ON m.rowid = f.rowid "
            "WHERE memories_fts MATCH ? "
            "AND (m.expires_at IS NULL OR m.expires_at > ?) "
            "ORDER BY bm25(memories_fts), m.created_at LIMIT ?",
            (match, self.clock.now(), max(1, int(limit))),
        ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def edit(
        self,
        item_id: str,
        value: str,
        *,
        key: str | None = None,
        confirmed_by_user: bool = True,
    ) -> None:
        existing = self.get(item_id)
        if not confirmed_by_user:
            raise MemoryWriteRejected("memory edits require user confirmation")
        new_key = existing.key if key is None else key
        self._check_text(key=new_key, value=value)
        conn = self._connection()
        conn.execute(
            "UPDATE memories SET key = ?, value = ?, updated_at = ?, "
            "confirmed_by_user = 1 WHERE id = ?",
            (new_key, value, self.clock.now(), item_id),
        )
        conn.commit()

    def delete(self, item_id: str) -> None:
        conn = self._connection()
        cursor = conn.execute("DELETE FROM memories WHERE id = ?", (item_id,))
        conn.commit()
        if cursor.rowcount == 0:
            raise MemoryNotFound(item_id)

    def export_json(self) -> str:
        return json.dumps(
            [item.to_dict() for item in self.list()],
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )

    def wipe(self) -> None:
        conn = self._connection()
        conn.execute("DELETE FROM memories")
        conn.commit()
        conn.execute("VACUUM")
