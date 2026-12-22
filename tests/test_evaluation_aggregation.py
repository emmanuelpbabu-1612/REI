"""Tests for pooled count aggregation, per-split and per-container grouping."""

import numpy as np
import pytest

from rei.evaluation.datasets.base import EvalItem, IntervalTruth
from rei.evaluation.evaluator import EngineSpec, Evaluator, VadOutput
from rei.evaluation.intervals import LabeledInterval


def test_pooled_counts_equal_hand_sum_not_macro_average(tmp_path):
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    a.write_bytes(b"stub")
    b.write_bytes(b"stub")

    # 5 frames per file (hop=frame=0.02s, duration=0.10s)
    preds = {
        a: np.asarray([True, True, False, False, False]),
        b: np.asarray([True, False, True, True, False]),
    }

    def stub_infer(path, spec):
        return VadOutput(preds[path], 16000, 20, 20, 0.10)

    items = [
        EvalItem(
            dataset="syn",
            file_id="a",
            audio_path=a,
            truth=IntervalTruth(
                (
                    LabeledInterval(0.0, 0.04, "CLEAN_SPEECH", True),
                    LabeledInterval(0.04, 0.10, "NO_SPEECH", False),
                )
            ),
            split="development",
            metadata={"container": "mkv"},
        ),
        EvalItem(
            dataset="syn",
            file_id="b",
            audio_path=b,
            truth=IntervalTruth(
                (
                    LabeledInterval(0.0, 0.02, "SPEECH_WITH_NOISE", True),
                    LabeledInterval(0.02, 0.10, "NO_SPEECH", False),
                )
            ),
            split="development",
            metadata={"container": "mp4"},
        ),
    ]

    spec = EngineSpec(engine="energy", threshold_db=-40.0)
    run = Evaluator(infer=stub_infer).run(items, [spec], purpose="tuning")
    pooled = run.pooled[spec.config_hash]["0"]["metrics"]
    # File a: truth=[T,T,F,F,F], pred=[T,T,F,F,F] -> TP=2, FP=0, FN=0, TN=3
    # File b: truth=[T,F,F,F,F], pred=[T,F,T,T,F] -> TP=1, FP=2, FN=0, TN=2
    # Pooled: TP=3, FP=2, FN=0, TN=5
    assert (pooled["tp"], pooled["fp"], pooled["fn"], pooled["tn"]) == (3, 2, 0, 5)
    assert pooled["precision"] == pytest.approx(0.6)
    assert pooled["recall"] == pytest.approx(1.0)
    assert run.per_container is not None
    assert "mkv" in run.per_container[spec.config_hash]["0"]
    assert "mp4" in run.per_container[spec.config_hash]["0"]
