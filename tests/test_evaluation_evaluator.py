"""Tests for Evaluator orchestration, invariants, failures, and real-pipeline integration."""

import numpy as np
import pytest
import soundfile as sf

from rei.evaluation.datasets.base import EvalItem, FrameMaskTruth, IntervalTruth
from rei.evaluation.diagnostics import (
    DURATION_MISMATCH,
    INVALID_INTERVALS,
    MISSING_AUDIO,
    SKIPPED_NO_AUDIO,
    UNREADABLE_AUDIO,
    EvaluationError,
)
from rei.evaluation.evaluator import EngineSpec, Evaluator, VadOutput
from rei.evaluation.intervals import LabeledInterval


def test_condition_invariants_and_frame_accounting(tmp_path):
    wav = tmp_path / "ava_syn.wav"
    wav.write_bytes(b"stub")

    # 10 frames @ 0.02s = 0.20s
    # [0.00, 0.04) CLEAN_SPEECH (2f), [0.04, 0.08) SPEECH_WITH_NOISE (2f),
    # [0.08, 0.12) SPEECH_WITH_MUSIC (2f), [0.12, 0.20) NO_SPEECH (4f)
    truth_ivs = (
        LabeledInterval(0.00, 0.04, "CLEAN_SPEECH", True),
        LabeledInterval(0.04, 0.08, "SPEECH_WITH_NOISE", True),
        LabeledInterval(0.08, 0.12, "SPEECH_WITH_MUSIC", True),
        LabeledInterval(0.12, 0.20, "NO_SPEECH", False),
    )
    preds = np.asarray([True, False, True, True, False, True, True, False, False, False])

    def stub_infer(path, spec):
        return VadOutput(preds, 16000, 20, 20, 0.20)

    item = EvalItem(
        dataset="ava_speech",
        file_id="syn1",
        audio_path=wav,
        truth=IntervalTruth(truth_ivs),
        split="development",
        expected_duration_s=0.20,
        metadata={"container": "mkv"},
    )
    spec = EngineSpec(engine="webrtc", aggressiveness=2)
    run = Evaluator(infer=stub_infer).run(
        [item],
        [spec],
        purpose="tuning",
        collars=(0.0, 0.02),
        segment_metrics=True,
        error_position=True,
        bootstrap=50,
    )

    chash = spec.config_hash
    for ckey in ("0", "0.02"):
        m = run.pooled[chash][ckey]["metrics"]
        cond = run.per_condition[chash][ckey]
        assert (
            cond["CLEAN_SPEECH"]["tp"]
            + cond["SPEECH_WITH_NOISE"]["tp"]
            + cond["SPEECH_WITH_MUSIC"]["tp"]
            == m["tp"]
        )
        assert (
            cond["CLEAN_SPEECH"]["fn"]
            + cond["SPEECH_WITH_NOISE"]["fn"]
            + cond["SPEECH_WITH_MUSIC"]["fn"]
            == m["fn"]
        )
        assert cond["NO_SPEECH"]["fp"] == m["fp"]
        assert cond["NO_SPEECH"]["tn"] == m["tn"]
    assert run.segment_metrics is not None
    assert run.error_position is not None
    assert run.confidence_intervals is not None
    assert run.confidence_intervals[chash]["ci_method"] == "block_bootstrap_10s_within_files"


def test_failure_handling_non_strict_vs_strict(tmp_path):
    good = tmp_path / "good.wav"
    corrupt = tmp_path / "corrupt.wav"
    bad_dur = tmp_path / "bad_dur.wav"
    good.write_bytes(b"ok")
    corrupt.write_bytes(b"bad")
    bad_dur.write_bytes(b"short")

    def stub_infer(path, spec):
        if path == corrupt:
            raise OSError("corrupt wav")
        if path == bad_dur:
            return VadOutput(np.zeros(5, dtype=bool), 16000, 20, 20, 0.10)
        return VadOutput(np.asarray([True, False]), 16000, 20, 20, 0.04)

    items = [
        EvalItem("syn", "good", good, FrameMaskTruth(np.asarray([True, False])), "development", 0.04),
        EvalItem("syn", "missing", tmp_path / "nope.wav", FrameMaskTruth(np.asarray([True])), "development"),
        EvalItem("syn", "no_audio", None, FrameMaskTruth(np.asarray([True])), "development"),
        EvalItem("syn", "corrupt", corrupt, FrameMaskTruth(np.asarray([True])), "development"),
        EvalItem("syn", "bad_dur", bad_dur, FrameMaskTruth(np.zeros(5, dtype=bool)), "development", 5.0),
        EvalItem(
            "syn",
            "bad_iv",
            good,
            IntervalTruth((LabeledInterval(1.0, 1.0, "SPEECH", True),)),
            "development",
        ),
    ]
    spec = EngineSpec(engine="energy", threshold_db=-40.0)
    run = Evaluator(infer=stub_infer, strict=False, duration_tolerance_s=0.5).run(
        items, [spec], purpose="tuning"
    )
    assert run.files_evaluated == 1
    assert run.files_skipped == 1
    assert run.files_failed == 4
    codes = {d.code for d in run.diagnostics}
    assert {MISSING_AUDIO, SKIPPED_NO_AUDIO, UNREADABLE_AUDIO, DURATION_MISMATCH, INVALID_INTERVALS}.issubset(codes)
    # Pooled counts contain ONLY the good file.
    assert run.pooled[spec.config_hash]["0"]["contributing_files"] == ["good"]

    with pytest.raises(EvaluationError):
        Evaluator(infer=stub_infer, strict=True).run(items, [spec], purpose="tuning")


def test_real_pipeline_integration_with_synthetic_wav(tmp_path):
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    # 0.5s silence + 0.5s 440Hz tone
    tone = 0.5 * np.sin(2.0 * np.pi * 440.0 * t[: sr // 2])
    samples = np.concatenate([np.zeros(sr // 2, dtype=np.float32), tone])
    wav = tmp_path / "tone.wav"
    sf.write(wav, samples, sr)

    item = EvalItem(
        dataset="syn",
        file_id="tone",
        audio_path=wav,
        truth=IntervalTruth(
            (
                LabeledInterval(0.0, 0.5, "NO_SPEECH", False),
                LabeledInterval(0.5, 1.0, "CLEAN_SPEECH", True),
            )
        ),
        split="development",
        expected_duration_s=1.0,
    )
    spec = EngineSpec(engine="energy", threshold_db=-30.0, frame_ms=20)
    run = Evaluator().run([item], [spec], purpose="tuning")
    m = run.pooled[spec.config_hash]["0"]["metrics"]
    assert m["f1"] == pytest.approx(1.0)
