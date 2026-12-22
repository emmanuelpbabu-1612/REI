"""Development / held-out split protection and append-only audit ledger."""

from __future__ import annotations

import json
import sys
import warnings
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from rei.evaluation.datasets.base import EvalItem

Purpose = Literal["tuning", "final"]
DEFAULT_LEDGER_PATH = Path("data/local/heldout_ledger.jsonl")


class HeldOutAccessError(PermissionError):
    """Raised when evaluation violates development/held-out split discipline."""


def _is_held_out(split: str | None) -> bool:
    return split is not None and split.lower() in ("held_out", "held-out", "heldout", "test")


def read_ledger(ledger_path: Path = DEFAULT_LEDGER_PATH) -> list[dict[str, Any]]:
    """Read existing JSONL ledger entries (empty list if file does not exist)."""
    path = Path(ledger_path)
    if not path.exists():
        return []
    entries: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            entries.append(json.loads(line))
    return entries


def check_split_access(
    items: Iterable[EvalItem],
    *,
    purpose: Purpose,
    config_id: str | None = None,
    n_configs: int = 1,
) -> bool:
    """Enforce split protection rules. Returns ``True`` if any item is held-out."""
    if purpose not in ("tuning", "final"):
        raise ValueError(f"purpose must be 'tuning' or 'final', got {purpose!r}.")

    held_out_ids = [item.file_id for item in items if _is_held_out(item.split)]
    if not held_out_ids:
        return False

    if purpose == "tuning":
        raise HeldOutAccessError(
            "Refusing tuning run on held-out split item(s): "
            f"{', '.join(held_out_ids[:5])}. Use the development split for tuning."
        )

    if not config_id:
        raise HeldOutAccessError(
            "Final evaluation on held-out data requires an explicit --config-id <hash>."
        )

    if n_configs > 1:
        raise HeldOutAccessError(
            f"Final held-out evaluation refuses parameter sweeps ({n_configs} configs). "
            "Freeze a single configuration first."
        )

    return True


def append_ledger_entry(
    *,
    config_hash: str,
    engine: str,
    git_commit: str | None = None,
    git_dirty: bool | None = None,
    argv: Sequence[str] | None = None,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    warn_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Append a held-out evaluation record and warn on duplicate config hashes."""
    path = Path(ledger_path)
    existing = read_ledger(path)
    seen_hashes = {entry.get("config_hash") for entry in existing}
    if config_hash in seen_hashes:
        msg = (
            f"WARNING: config_hash {config_hash} has already been evaluated on the "
            f"held-out split (ledger: {path})."
        )
        if warn_fn is not None:
            warn_fn(msg)
        else:
            warnings.warn(msg, UserWarning, stacklevel=2)

    entry = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "config_hash": config_hash,
        "engine": engine,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "command": list(argv) if argv is not None else list(sys.argv),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry
