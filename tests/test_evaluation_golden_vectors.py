"""Golden-vector tests prepared for future Python vs Rust kernel parity."""

import json
from pathlib import Path

import numpy as np
import pytest

from rei.evaluation.intervals import KERNEL_BACKEND, align_frames, collar_mask
from rei.evaluation.metrics import confusion_counts
from rei.evaluation.segments import error_position_counts, extract_segments_from_mask

GOLDEN_PATH = Path("tests/golden/evaluation_kernels.json")


@pytest.mark.parametrize("backend", [KERNEL_BACKEND])
def test_golden_vectors_match_kernels(backend):
    assert backend == "python"
    data = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))

    for case in data["align_frames"]:
        out = align_frames(
            np.asarray(case["starts"], dtype=np.float64),
            np.asarray(case["ends"], dtype=np.float64),
            np.asarray(case["label_idx"], dtype=np.int16),
            case["n_frames"],
            case["hop_s"],
            case["frame_s"],
            case["duration_s"],
            mode=case["mode"],
        )
        assert out.tolist() == case["expected"], case["name"]

    for case in data["confusion_counts"]:
        tp, fp, fn, tn = confusion_counts(
            np.asarray(case["truth"], dtype=np.bool_),
            np.asarray(case["predictions"], dtype=np.bool_),
        )
        assert {"tp": tp, "fp": fp, "fn": fn, "tn": tn} == case["expected"], case["name"]

    for case in data["collar_mask"]:
        mask = collar_mask(
            np.asarray(case["midpoints"], dtype=np.float64),
            np.asarray(case["transitions"], dtype=np.float64),
            case["collar_s"],
        )
        assert mask.tolist() == case["expected"], case["name"]

    seg = data["extract_segments_from_mask"]
    s, e = extract_segments_from_mask(
        np.asarray(seg["mask"], dtype=np.bool_),
        seg["hop_s"],
        seg["frame_s"],
        seg["duration_s"],
    )
    assert [round(float(x), 6) for x in s] == seg["expected_starts"]
    assert [round(float(x), 6) for x in e] == seg["expected_ends"]

    err = data["error_position_counts"]
    got_err = error_position_counts(
        np.asarray(err["midpoints"], dtype=np.float64),
        np.asarray(err["truth"], dtype=np.bool_),
        np.asarray(err["predictions"], dtype=np.bool_),
        np.asarray(err["transitions"], dtype=np.float64),
    )
    assert got_err == err["expected"]
