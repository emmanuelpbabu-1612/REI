"""Deterministically generate golden test vectors for future Rust parity tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rei.evaluation.intervals import (
    align_frames,
    collar_mask,
    frame_midpoints,
)
from rei.evaluation.metrics import confusion_counts
from rei.evaluation.segments import error_position_counts, extract_segments_from_mask

OUTPUT_PATH = Path("tests/golden/evaluation_kernels.json")


def build_golden_vectors(seed: int = 20261222) -> dict:
    rng = np.random.default_rng(seed)

    # 1. align_frames cases (including exact boundaries, gaps, partial final frame)
    align_cases = [
        {
            "name": "adjacent_exact_boundary",
            "starts": [0.0, 0.05, 0.1],
            "ends": [0.05, 0.1, 0.15],
            "label_idx": [0, 1, 2],
            "n_frames": 8,
            "hop_s": 0.02,
            "frame_s": 0.02,
            "duration_s": 0.155,
            "mode": "actual",
        },
        {
            "name": "gaps_and_partial_final_actual",
            "starts": [0.02, 0.08],
            "ends": [0.06, 0.10],
            "label_idx": [1, 0],
            "n_frames": 6,
            "hop_s": 0.02,
            "frame_s": 0.02,
            "duration_s": 0.105,
            "mode": "actual",
        },
        {
            "name": "gaps_and_partial_final_nominal",
            "starts": [0.02, 0.08],
            "ends": [0.06, 0.10],
            "label_idx": [1, 0],
            "n_frames": 6,
            "hop_s": 0.02,
            "frame_s": 0.02,
            "duration_s": 0.105,
            "mode": "nominal",
        },
    ]
    for case in align_cases:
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
        case["expected"] = [int(v) for v in out]

    # 2. confusion_counts cases
    confusion_cases = [
        {"name": "empty", "truth": [], "predictions": []},
        {"name": "mixed", "truth": [True, True, False, False, True], "predictions": [True, False, True, False, True]},
        {
            "name": "seeded_random_32",
            "truth": rng.integers(0, 2, size=32).astype(bool).tolist(),
            "predictions": rng.integers(0, 2, size=32).astype(bool).tolist(),
        },
    ]
    for case in confusion_cases:
        tp, fp, fn, tn = confusion_counts(
            np.asarray(case["truth"], dtype=np.bool_),
            np.asarray(case["predictions"], dtype=np.bool_),
        )
        case["expected"] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}

    # 3. collar_mask cases
    mids = frame_midpoints(12, 0.02, 0.02, 0.24, mode="actual")
    transitions = np.asarray([0.08, 0.16], dtype=np.float64)
    collar_cases = []
    for collar_s in (0.0, 0.02, 0.05):
        mask = collar_mask(mids, transitions, collar_s)
        collar_cases.append(
            {
                "name": f"collar_{collar_s}",
                "midpoints": [round(float(x), 6) for x in mids],
                "transitions": [float(x) for x in transitions],
                "collar_s": collar_s,
                "expected": [bool(x) for x in mask],
            }
        )

    # 4. segment extraction & error position
    seg_mask = np.asarray([False, True, True, False, True, False, True, True], dtype=np.bool_)
    seg_starts, seg_ends = extract_segments_from_mask(seg_mask, 0.02, 0.02, 0.155)
    err_truth = np.asarray([False, False, True, True, True, False, False, False], dtype=np.bool_)
    err_pred = np.asarray([True, False, False, True, True, True, False, True], dtype=np.bool_)
    err_mids = frame_midpoints(8, 0.02, 0.02, 0.16, mode="actual")
    err_tr = np.asarray([0.04, 0.10], dtype=np.float64)
    err_out = error_position_counts(err_mids, err_truth, err_pred, err_tr)

    return {
        "schema_version": "rei.golden_kernels/1",
        "seed": seed,
        "align_frames": align_cases,
        "confusion_counts": confusion_cases,
        "collar_mask": collar_cases,
        "extract_segments_from_mask": {
            "mask": [bool(x) for x in seg_mask],
            "hop_s": 0.02,
            "frame_s": 0.02,
            "duration_s": 0.155,
            "expected_starts": [round(float(x), 6) for x in seg_starts],
            "expected_ends": [round(float(x), 6) for x in seg_ends],
        },
        "error_position_counts": {
            "midpoints": [round(float(x), 6) for x in err_mids],
            "truth": [bool(x) for x in err_truth],
            "predictions": [bool(x) for x in err_pred],
            "transitions": [float(x) for x in err_tr],
            "expected": err_out,
        },
    }


def main() -> int:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = build_golden_vectors()
    OUTPUT_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote golden kernel vectors to {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
