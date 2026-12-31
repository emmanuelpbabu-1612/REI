"""Offline tests for Milestone 3 evaluation modules."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from rei.evaluation.alignment import run_lag_scan
from rei.evaluation.analysis import export_error_runs, interval_length_stratification
from rei.evaluation.baselines import compute_sanity_baselines
from rei.evaluation.cache import (
    clear_cache,
    make_cached_infer,
    make_parallel_precomputed_infer,
)
from rei.evaluation.datasets.ava_acquire import LockMismatchError, verify_wav
from rei.evaluation.datasets.ava_adapter import AVAAdapter
from rei.evaluation.datasets.base import EvalItem, IntervalTruth
from rei.evaluation.evaluator import EngineSpec, Evaluator, default_infer
from rei.evaluation.guard import HeldOutAccessError
from rei.evaluation.intervals import LabeledInterval
from rei.evaluation.reporting import build_report, report_fingerprint
from rei.evaluation.stats import paired_block_bootstrap_diff
from rei.evaluation.tuning import (
    expand_protocol_grid,
    load_frozen_configs,
    load_tuning_protocol,
    save_frozen_configs,
    select_and_lovo,
)


def _synth_wav(path, sr=16000, duration_s=1.0):
    t = np.arange(round(sr * duration_s), dtype=np.float32) / sr
    half = len(t) // 2
    tone = 0.5 * np.sin(2.0 * np.pi * 440.0 * t[: len(t) - half])
    samples = np.concatenate([np.zeros(half, dtype=np.float32), tone])
    sf.write(path, samples, sr, subtype="PCM_16")
    return path


def test_sanity_baselines_closed_form():
    item = EvalItem(
        dataset="syn",
        file_id="v1",
        audio_path=None,
        truth=IntervalTruth(
            (
                LabeledInterval(0.0, 0.5, "NO_SPEECH", False),
                LabeledInterval(0.5, 1.0, "CLEAN_SPEECH", True),
            )
        ),
        split="development",
        expected_duration_s=1.0,
    )
    b = compute_sanity_baselines([item], frame_ms=20, seed=123, jitter_frames=(1, 2))
    assert b["all_speech"]["recall"] == pytest.approx(1.0)
    assert b["all_speech"]["fpr"] == pytest.approx(1.0)
    assert b["all_speech"]["f1"] == pytest.approx(2 * 0.5 / 1.5)
    assert b["all_non_speech"]["recall"] == pytest.approx(0.0)
    assert b["all_non_speech"]["precision"] is None
    assert b["all_non_speech"]["f1"] is None
    assert b["oracle_with_jitter"]["+1"]["f1"] < 1.0
    assert b["oracle_with_jitter"]["+2"]["f1"] < b["oracle_with_jitter"]["+1"]["f1"]


def test_lag_scan_recovers_shift_confirms_aligned_and_refuses_heldout():
    # 500 frames @ 20ms = 10s; speech in [2.0, 4.0) and [6.0, 8.0)
    truth_ivs = (
        LabeledInterval(0.0, 2.0, "NO_SPEECH", False),
        LabeledInterval(2.0, 4.0, "CLEAN_SPEECH", True),
        LabeledInterval(4.0, 6.0, "NO_SPEECH", False),
        LabeledInterval(6.0, 8.0, "CLEAN_SPEECH", True),
        LabeledInterval(8.0, 10.0, "NO_SPEECH", False),
    )
    item_dev = EvalItem("syn", "d1", None, IntervalTruth(truth_ivs), "development", 10.0)
    preds = np.zeros(500, dtype=bool)
    preds[100:200] = True
    preds[300:400] = True

    ok = run_lag_scan([item_dev], {"d1": preds}, frame_ms=20, max_lag_s=1.0, step_s=0.05)
    assert ok["verdict"] == "confirmed"
    assert abs(ok["pooled_best_lag_s"]) <= 0.10

    # Inject +0.40s shift into predictions -> best GT lag is +0.40s
    shifted = np.zeros(500, dtype=bool)
    shifted[120:220] = True
    shifted[320:420] = True
    bad = run_lag_scan([item_dev], {"d1": shifted}, frame_ms=20, max_lag_s=1.0, step_s=0.05)
    assert bad["verdict"] == "failed"
    assert bad["pooled_best_lag_s"] == pytest.approx(0.40, abs=0.05)

    # Held-out MUST be refused
    item_ho = EvalItem("syn", "h1", None, IntervalTruth(truth_ivs), "held_out", 10.0)
    with pytest.raises(HeldOutAccessError):
        run_lag_scan([item_ho], {"h1": preds})


def test_stage_cache_identical_and_invalidated(tmp_path):
    wav = _synth_wav(tmp_path / "tone.wav", duration_s=1.0)
    cdir = tmp_path / "cache"
    spec_a = EngineSpec(engine="energy", threshold_db=-30.0, smoothing_window=1, hangover_frames=0)
    spec_b = EngineSpec(engine="energy", threshold_db=-30.0, smoothing_window=3, hangover_frames=2)

    direct_a = default_infer(wav, spec_a)
    direct_b = default_infer(wav, spec_b)

    cached = make_cached_infer(cache_dir=cdir, source_hash="src_v1")
    out_a1 = cached(wav, spec_a)
    out_b1 = cached(wav, spec_b)
    assert np.array_equal(out_a1.predictions, direct_a.predictions)
    assert np.array_equal(out_b1.predictions, direct_b.predictions)

    # Changing source hash creates a new cache entry rather than returning stale data
    cached_v2 = make_cached_infer(cache_dir=cdir, source_hash="src_v2")
    _ = cached_v2(wav, spec_a)
    npz_files = list(cdir.rglob("*.npz"))
    assert len(npz_files) == 2

    clear_cache(cdir)
    assert not cdir.exists()


def test_parallel_vs_serial_fingerprint_identical(tmp_path):
    w1 = _synth_wav(tmp_path / "a.wav", duration_s=1.0)
    w2 = _synth_wav(tmp_path / "b.wav", duration_s=1.0)
    ivs = (
        LabeledInterval(0.0, 0.5, "NO_SPEECH", False),
        LabeledInterval(0.5, 1.0, "CLEAN_SPEECH", True),
    )
    items = [
        EvalItem("syn", "a", w1, IntervalTruth(ivs), "development", 1.0),
        EvalItem("syn", "b", w2, IntervalTruth(ivs), "development", 1.0),
    ]
    specs = [
        EngineSpec(engine="energy", threshold_db=-30.0),
        EngineSpec(engine="webrtc", aggressiveness=2),
    ]
    serial_run = Evaluator(infer=default_infer).run(items, specs, purpose="tuning")
    par_infer = make_parallel_precomputed_infer(
        [w1, w2], specs, jobs=2, cache_dir=tmp_path / "pcache"
    )
    par_run = Evaluator(infer=par_infer).run(items, specs, purpose="tuning")
    assert report_fingerprint(build_report(serial_run)) == report_fingerprint(build_report(par_run))


def test_tuning_protocol_lovo_robustness_and_freeze(tmp_path):
    proto = {
        "protocol_id": "test_v1",
        "split": "development",
        "purpose": "tuning",
        "grids": {
            "energy": {
                "frame_ms": [20],
                "threshold_db": [-40.0, -30.0],
                "smoothing_window": [1],
                "hangover_frames": [0],
            }
        },
    }
    ppath = tmp_path / "proto.json"
    ppath.write_text(json.dumps(proto), encoding="utf-8")
    loaded, h1 = load_tuning_protocol(ppath)
    specs = expand_protocol_grid(loaded)
    assert len(specs) == 2

    # Edit grid -> hash changes
    proto["grids"]["energy"]["threshold_db"].append(-20.0)
    ppath.write_text(json.dumps(proto), encoding="utf-8")
    _, h2 = load_tuning_protocol(ppath)
    assert h1 != h2

    # Construct per-file records: spec[0] wins pooled MCC slightly but bombs on v3; spec[1] is robust
    s_bad_worst, s_robust = specs[0], specs[1]
    recs = [
        {"file_id": "v1", "collar_s": 0.0, "config_hash": s_bad_worst.config_hash, "metrics": {"tp": 95, "fp": 5, "fn": 5, "tn": 95, "mcc": 0.90}},
        {"file_id": "v2", "collar_s": 0.0, "config_hash": s_bad_worst.config_hash, "metrics": {"tp": 95, "fp": 5, "fn": 5, "tn": 95, "mcc": 0.90}},
        {"file_id": "v3", "collar_s": 0.0, "config_hash": s_bad_worst.config_hash, "metrics": {"tp": 60, "fp": 40, "fn": 40, "tn": 60, "mcc": 0.20}},
        {"file_id": "v1", "collar_s": 0.0, "config_hash": s_robust.config_hash, "metrics": {"tp": 85, "fp": 15, "fn": 15, "tn": 85, "mcc": 0.70}},
        {"file_id": "v2", "collar_s": 0.0, "config_hash": s_robust.config_hash, "metrics": {"tp": 85, "fp": 15, "fn": 15, "tn": 85, "mcc": 0.70}},
        {"file_id": "v3", "collar_s": 0.0, "config_hash": s_robust.config_hash, "metrics": {"tp": 85, "fp": 15, "fn": 15, "tn": 85, "mcc": 0.70}},
    ]
    sel = select_and_lovo(recs, specs, robustness_delta_mcc=0.03)
    assert sel["energy"]["chosen"]["config_hash"] == s_robust.config_hash
    assert len(sel["energy"]["lovo_folds"]) == 3

    frozen_path = save_frozen_configs(
        tmp_path / "frozen.json",
        protocol_id="test_v1",
        protocol_sha256=h1,
        selection=sel,
    )
    loaded_frozen = load_frozen_configs(frozen_path)
    assert loaded_frozen["engines"]["energy"]["config_hash"] == s_robust.config_hash


def test_paired_bootstrap_diff_known_sign_and_determinism():
    blocks_good = [(10, 0, 0, 10)] * 20
    blocks_bad = [(6, 4, 4, 6)] * 20
    r1 = paired_block_bootstrap_diff(blocks_good, blocks_bad, metric="mcc", n_resamples=200, seed=7)
    r2 = paired_block_bootstrap_diff(blocks_good, blocks_bad, metric="mcc", n_resamples=200, seed=7)
    assert r1 == r2
    assert r1["diff_point"] > 0.5
    assert r1["low"] > 0.5


def test_interval_length_stratification_and_error_mining(tmp_path):
    wav = _synth_wav(tmp_path / "err.wav", duration_s=4.0)
    ivs = (
        LabeledInterval(0.0, 0.2, "NO_SPEECH", False),       # lt_0.5s
        LabeledInterval(0.2, 1.2, "CLEAN_SPEECH", True),     # 0.5_to_2s
        LabeledInterval(1.2, 4.0, "NO_SPEECH", False),       # 2_to_10s
    )
    item = EvalItem("ava_speech", "e1", wav, IntervalTruth(ivs), "development", 4.0)
    # 200 frames @ 20ms: make [0.0,0.2) all FP, [0.2,1.2) half FN
    preds = np.zeros(200, dtype=bool)
    preds[0:10] = True
    preds[10:35] = True

    strat = interval_length_stratification([item], {"e1": preds}, frame_ms=20)
    assert strat["non_speech_by_length"]["lt_0.5s"]["fpr"] == pytest.approx(1.0)
    assert strat["speech_by_length"]["0.5_to_2s"]["recall"] == pytest.approx(0.5)

    out_csv = tmp_path / "errors.csv"
    rows = export_error_runs(
        [item], {"e1": preds}, config_hash="abc123", out_csv=out_csv, frame_ms=20, top_n=5
    )
    assert out_csv.exists()
    assert len(rows) == 2
    header = out_csv.read_text(encoding="utf-8").splitlines()[0]
    assert "abs_start_s" in header and "condition" in header


def test_ava_adapter_verifies_lock(tmp_path):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    wav = _synth_wav(audio_dir / "v1.wav", duration_s=2.0)
    v = verify_wav("v1", wav, expected_duration_s=2.0)

    fn = tmp_path / "files.txt"
    fn.write_text("v1.mkv\n", encoding="utf-8")
    csv_f = tmp_path / "labels.csv"
    csv_f.write_text("v1,900,901,CLEAN_SPEECH\nv1,901,902,NO_SPEECH\n", encoding="utf-8")
    cfg_f = tmp_path / "subset.json"
    cfg_f.write_text(
        json.dumps(
            {
                "source_base_url": None,
                "splits": {
                    "development": [{"video_id": "v1", "filename": "v1.mkv"}],
                    "held_out": [],
                },
            }
        ),
        encoding="utf-8",
    )
    lock_f = tmp_path / "alock.json"
    lock_f.write_text(
        json.dumps({"entries": {"v1": {"sha256": v.sha256, "size_bytes": v.size_bytes}}}),
        encoding="utf-8",
    )
    adapter = AVAAdapter(
        audio_dir=audio_dir,
        labels_csv=csv_f,
        file_names_txt=fn,
        subset_config_path=cfg_f,
        audio_lock_path=lock_f,
        verify=True,
        offset_s=900.0,
        duration_s=2.0,
    )
    items = list(adapter.items("development"))
    assert len(items) == 1
    assert items[0].metadata["audio_verified"] is True

    # Tamper lock -> raises LockMismatchError
    lock_f.write_text(
        json.dumps({"entries": {"v1": {"sha256": "0" * 64, "size_bytes": v.size_bytes}}}),
        encoding="utf-8",
    )
    with pytest.raises(LockMismatchError):
        list(adapter.items("development"))


def test_evaluate_vad_refuses_held_out_without_final_gate():
    proc = subprocess.run(
        [sys.executable, "scripts/evaluate_vad.py", "--dataset", "ava", "--split", "held_out"],
        capture_output=True,
        text=True,
        check=False,
    )
    # Without extracted audio OR without final gate, must never silently run held-out
    assert proc.returncode in (1, 4)
