"""Tests for held-out split protection and append-only ledger."""

import json

import numpy as np
import pytest

from rei.evaluation.datasets.base import EvalItem, FrameMaskTruth
from rei.evaluation.evaluator import EngineSpec, Evaluator, VadOutput
from rei.evaluation.guard import HeldOutAccessError, read_ledger


def _held_out_item(tmp_path):
    wav = tmp_path / "h1.wav"
    wav.write_bytes(b"stub")
    return EvalItem(
        dataset="ava_speech",
        file_id="h1",
        audio_path=wav,
        truth=FrameMaskTruth(np.asarray([True, False])),
        split="held_out",
    )


def _stub_infer(path, spec):
    return VadOutput(np.asarray([True, False]), 16000, 20, 20, 0.04)


def test_tuning_on_held_out_is_refused(tmp_path):
    item = _held_out_item(tmp_path)
    spec = EngineSpec(engine="energy", threshold_db=-40.0)
    ev = Evaluator(infer=_stub_infer, ledger_path=tmp_path / "ledger.jsonl")
    with pytest.raises(HeldOutAccessError, match="tuning"):
        ev.run([item], [spec], purpose="tuning")
    assert not (tmp_path / "ledger.jsonl").exists()


def test_final_on_held_out_requires_config_id_and_single_config(tmp_path):
    item = _held_out_item(tmp_path)
    s1 = EngineSpec(engine="energy", threshold_db=-40.0)
    s2 = EngineSpec(engine="energy", threshold_db=-35.0)
    ev = Evaluator(infer=_stub_infer, ledger_path=tmp_path / "ledger.jsonl")

    with pytest.raises(HeldOutAccessError, match="config-id"):
        ev.run([item], [s1], purpose="final")

    with pytest.raises(HeldOutAccessError, match="sweeps"):
        ev.run([item], [s1, s2], purpose="final", config_id=s1.short_hash)


def test_final_on_held_out_writes_ledger_and_warns_on_repeat(tmp_path):
    item = _held_out_item(tmp_path)
    spec = EngineSpec(engine="energy", threshold_db=-40.0)
    ledger = tmp_path / "ledger.jsonl"
    warnings_seen: list[str] = []
    ev = Evaluator(infer=_stub_infer, ledger_path=ledger, warn_fn=warnings_seen.append)

    ev.run([item], [spec], purpose="final", config_id=spec.config_hash)
    entries = read_ledger(ledger)
    assert len(entries) == 1
    assert entries[0]["config_hash"] == spec.config_hash
    assert entries[0]["engine"] == "energy"
    assert warnings_seen == []

    # Second run on same frozen config hash warns clearly.
    ev.run([item], [spec], purpose="final", config_id=spec.config_hash)
    assert len(read_ledger(ledger)) == 2
    assert len(warnings_seen) == 1
    assert "already been evaluated" in warnings_seen[0]
    # Valid JSONL format
    for line in ledger.read_text(encoding="utf-8").splitlines():
        json.loads(line)
