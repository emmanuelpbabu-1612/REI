"""Tests for strict JSON reporting, fingerprints, atomic writes, CSV, and terminal output."""

import json
import math

import numpy as np
import pytest

from rei.evaluation.datasets.base import EvalItem, FrameMaskTruth
from rei.evaluation.evaluator import EngineSpec, Evaluator, VadOutput
from rei.evaluation.reporting import (
    REPORT_TOP_LEVEL_KEYS,
    ReportExistsError,
    build_report,
    dumps_strict_json,
    format_terminal_report,
    report_fingerprint,
    write_csv,
    write_report_atomic,
)


def _run_stub(tmp_path):
    wav = tmp_path / "c1.wav"
    wav.write_bytes(b"stub")
    item = EvalItem(
        dataset="syn",
        file_id="c1",
        audio_path=wav,
        truth=FrameMaskTruth(np.asarray([False, False])),  # recall/f1 undefined -> null
        split="development",
    )
    spec = EngineSpec(engine="energy", threshold_db=-40.0)
    ev = Evaluator(infer=lambda p, s: VadOutput(np.asarray([False, False]), 16000, 20, 20, 0.04))
    return ev.run([item], [spec], purpose="tuning")


def test_report_schema_strict_json_and_fingerprint(tmp_path):
    r1 = build_report(_run_stub(tmp_path))
    r2 = build_report(_run_stub(tmp_path))

    assert tuple(r1.keys()) == REPORT_TOP_LEVEL_KEYS
    assert r1["schema_version"] == "rei.eval.report/1"
    # Undefined metrics are None (serialized as JSON null), never NaN/Infinity.
    assert r1["per_file"][0]["metrics"]["recall"] is None
    raw = dumps_strict_json(r1)
    assert "NaN" not in raw and "Infinity" not in raw
    parsed = json.loads(raw)
    assert parsed["per_file"][0]["metrics"]["recall"] is None
    # Deterministic fingerprint ignores timestamp, argv, and runtime.
    assert report_fingerprint(r1) == report_fingerprint(r2)

    # Sanitizer converts NaN/Inf to None
    sanitized = dumps_strict_json({"a": math.nan, "b": math.inf, "c": -math.inf})
    assert json.loads(sanitized) == {"a": None, "b": None, "c": None}


def test_atomic_write_no_overwrite_csv_and_terminal(tmp_path):
    report = build_report(_run_stub(tmp_path))
    out_json = tmp_path / "rep.json"
    write_report_atomic(out_json, report)
    assert out_json.exists()
    with pytest.raises(ReportExistsError):
        write_report_atomic(out_json, report)
    write_report_atomic(out_json, report, overwrite=True)

    out_csv = tmp_path / "rep.csv"
    write_csv(out_csv, report)
    lines = out_csv.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    term = format_terminal_report(report)
    assert "PROTOCOL: purpose=tuning" in term
    assert "POOLED RESULTS" in term
    assert "—" in term  # undefined recall rendered cleanly
