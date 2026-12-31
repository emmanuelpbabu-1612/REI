"""Canonical JSON hashing and chain verification for audit entries."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

GENESIS_HASH = "0" * 64


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    )


def entry_hash(prev_hash: str, payload: dict[str, Any]) -> str:
    material = prev_hash + canonical_json(payload)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ChainStatus:
    ok: bool
    count: int
    first_bad_index: int | None = None
    reason: str = ""


def verify_chain(entries: list[dict[str, Any]]) -> ChainStatus:
    prev = GENESIS_HASH
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            return ChainStatus(
                ok=False, count=len(entries), first_bad_index=index,
                reason="entry is not an object",
            )
        claimed_prev = entry.get("prev_hash")
        claimed_hash = entry.get("hash")
        payload = entry.get("payload")
        if claimed_prev != prev:
            return ChainStatus(
                ok=False,
                count=len(entries),
                first_bad_index=index,
                reason="prev_hash mismatch",
            )
        if not isinstance(payload, dict):
            return ChainStatus(
                ok=False,
                count=len(entries),
                first_bad_index=index,
                reason="payload missing or not an object",
            )
        expected = entry_hash(prev, payload)
        if claimed_hash != expected:
            return ChainStatus(
                ok=False,
                count=len(entries),
                first_bad_index=index,
                reason="hash mismatch",
            )
        prev = expected
    return ChainStatus(ok=True, count=len(entries))
