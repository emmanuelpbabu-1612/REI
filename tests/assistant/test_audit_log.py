"""Acceptance 6: audit append, hash chain, tamper detection."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from rei.assistant.audit.chain import (
    GENESIS_HASH,
    canonical_json,
    entry_hash,
    verify_chain,
)
from rei.assistant.audit.log import AuditEvent, AuditLog
from rei.assistant.core.clock import FakeClock


def _event(trace: str, tool: str = "fake_echo", **overrides) -> AuditEvent:
    kwargs = {
        "trace_id": trace,
        "tool": tool,
        "policy_decision": "allow",
        "result_status": "ok",
        "timestamp": 100.0,
        "reason": "test",
    }
    kwargs.update(overrides)
    return AuditEvent(**kwargs)


def test_append_chain_order_tail_and_permissions(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path, clock=FakeClock(100.0))
    assert log.verify().ok
    assert log.verify().count == 0
    assert list(log.iter_entries()) == []
    for index in range(5):
        entry = log.append(_event(f"t{index}"))
        assert entry["payload"]["trace_id"] == f"t{index}"
    status = log.verify()
    assert status.ok is True
    assert status.count == 5
    entries = list(log.iter_entries())
    assert [e["payload"]["trace_id"] for e in entries] == [f"t{i}" for i in range(5)]
    assert entries[0]["prev_hash"] == GENESIS_HASH
    assert entries[1]["prev_hash"] == entries[0]["hash"]
    assert path.stat().st_mode & 0o777 == 0o600
    assert [e["payload"]["trace_id"] for e in log.tail(2)] == ["t3", "t4"]
    assert log.tail(0) == []
    assert len(log.tail(100)) == 5


def test_dict_event_redaction_and_timestamp(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit.jsonl", clock=FakeClock(55.0))
    entry = log.append(
        {
            "trace_id": "secret-trace",
            "tool": "demo",
            "redacted_args": {"password": "hunter2", "token": "ghp_" + "a" * 36},
        }
    )
    payload = entry["payload"]
    assert payload["timestamp"] == 55.0
    assert "hunter2" not in canonical_json(payload)
    assert "ghp_" not in canonical_json(payload)
    assert log.verify().ok


def test_tamper_edit_is_detected_at_exact_index(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    for index in range(4):
        log.append(_event(f"t{index}"))
    lines = path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[2])
    tampered["payload"]["result_status"] = "forged"
    lines[2] = canonical_json(tampered)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    status = log.verify()
    assert status.ok is False
    assert status.first_bad_index == 2
    assert "hash mismatch" in status.reason


def test_tamper_delete_and_reorder_detected(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    for index in range(4):
        log.append(_event(f"t{index}"))
    lines = path.read_text(encoding="utf-8").splitlines()

    path.write_text("\n".join([lines[0], lines[2], lines[3]]) + "\n", encoding="utf-8")
    deleted = log.verify()
    assert deleted.ok is False
    assert deleted.first_bad_index == 1

    path.write_text("\n".join([lines[1], lines[0], lines[2], lines[3]]) + "\n", encoding="utf-8")
    reordered = log.verify()
    assert reordered.ok is False
    assert reordered.first_bad_index == 0


def test_malformed_log_line_fails_verify(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    path.write_text("{not json}\n", encoding="utf-8")
    log = AuditLog(path)
    status = log.verify()
    assert status.ok is False
    assert status.count == 1


def test_verify_chain_unit_cases() -> None:
    status = verify_chain([{"bad": "entry"}])
    assert status.ok is False and status.first_bad_index == 0
    payload = {"a": 1}
    digest = entry_hash(GENESIS_HASH, payload)
    good = [{"payload": payload, "prev_hash": GENESIS_HASH, "hash": digest}]
    assert verify_chain(good).ok
    wrong_prev = [{"payload": payload, "prev_hash": "x", "hash": digest}]
    assert verify_chain(wrong_prev).reason == "prev_hash mismatch"
    not_object = [{"payload": "nope", "prev_hash": GENESIS_HASH, "hash": digest}]
    assert verify_chain(not_object).reason.startswith("payload")
    listing = verify_chain(["nope"])  # type: ignore[list-item]
    assert listing.reason == "entry is not an object"


def test_concurrent_appends_keep_chain_valid(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)

    def worker(worker_id: int) -> None:
        for index in range(10):
            log.append(_event(f"w{worker_id}-{index}", timestamp=float(index)))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    status = log.verify()
    assert status.ok is True
    assert status.count == 40
