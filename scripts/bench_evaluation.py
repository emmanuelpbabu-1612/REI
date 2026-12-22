"""Benchmark REI evaluation kernels on synthetic AVA-scale workloads (8 x 900s)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from rei.evaluation.intervals import (
    LabeledInterval,
    align_frames,
    binary_transitions,
    frame_midpoints,
    merge_binary_segments,
)
from rei.evaluation.metrics import confusion_counts
from rei.evaluation.reporting import dumps_strict_json
from rei.evaluation.segments import (
    compute_segment_metrics,
    error_position_counts,
    extract_segments_from_mask,
)
from rei.evaluation.stats import block_bootstrap_ci, counts_by_block

OUT_PATH = Path("data/local/bench_evaluation.json")


def _make_synthetic_file(
    rng: np.random.Generator,
    duration_s: float = 900.0,
    n_intervals: int = 270,
):
    cuts = np.sort(rng.uniform(0.0, duration_s, size=n_intervals - 1))
    edges = np.concatenate(([0.0], cuts, [duration_s]))
    starts = edges[:-1]
    ends = edges[1:]
    label_idx = rng.integers(0, 4, size=n_intervals, dtype=np.int16)
    labels = ("CLEAN_SPEECH", "SPEECH_WITH_NOISE", "SPEECH_WITH_MUSIC", "NO_SPEECH")
    intervals = tuple(
        LabeledInterval(
            start=float(s),
            end=float(e),
            label=labels[int(li)],
            is_speech=int(li) != 3,
        )
        for s, e, li in zip(starts, ends, label_idx)
    )
    return starts, ends, label_idx, intervals


def bench_hop(hop_ms: int, *, n_files: int = 8, duration_s: float = 900.0, repeats: int = 3) -> dict:
    rng = np.random.default_rng(42 + hop_ms)
    hop_s = hop_ms / 1000.0
    frame_s = hop_s
    n_frames = int(duration_s / hop_s)

    files = [_make_synthetic_file(rng, duration_s=duration_s, n_intervals=270) for _ in range(n_files)]
    preds_list = [rng.integers(0, 2, size=n_frames, dtype=np.bool_) for _ in range(n_files)]

    best = {
        "align_s": float("inf"),
        "count_s": float("inf"),
        "segment_s": float("inf"),
        "error_position_s": float("inf"),
        "bootstrap_s": float("inf"),
        "report_json_s": float("inf"),
        "total_s": float("inf"),
    }

    for _ in range(repeats):
        t_total_0 = time.perf_counter()
        align_s = 0.0
        count_s = 0.0
        seg_s = 0.0
        err_s = 0.0
        blocks = []
        summary_rows = []

        for (starts, ends, label_idx, intervals), preds in zip(files, preds_list):
            t0 = time.perf_counter()
            aligned = align_frames(starts, ends, label_idx, n_frames, hop_s, frame_s, duration_s, "actual")
            align_s += time.perf_counter() - t0

            truth = aligned != 3
            mids = frame_midpoints(n_frames, hop_s, frame_s, duration_s, "actual")
            tr = binary_transitions(intervals)

            t0 = time.perf_counter()
            tp, fp, fn, tn = confusion_counts(truth, preds)
            count_s += time.perf_counter() - t0

            t0 = time.perf_counter()
            gt_s, gt_e = merge_binary_segments(intervals)
            p_s, p_e = extract_segments_from_mask(preds, hop_s, frame_s, duration_s)
            seg = compute_segment_metrics(gt_s, gt_e, p_s, p_e)
            seg_s += time.perf_counter() - t0

            t0 = time.perf_counter()
            ep = error_position_counts(mids, truth, preds, tr)
            err_s += time.perf_counter() - t0

            blocks.extend(counts_by_block(mids, truth, preds, block_duration_s=10.0))
            summary_rows.append({"tp": tp, "fp": fp, "fn": fn, "tn": tn, "gt_segs": seg["gt_segments"], "fp_total": ep["fp_total"]})

        t0 = time.perf_counter()
        ci = block_bootstrap_ci(blocks, n_resamples=1000, seed=12345)
        boot_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = dumps_strict_json({"files": summary_rows, "ci": ci})
        rep_s = time.perf_counter() - t0

        total_s = time.perf_counter() - t_total_0
        for key, val in (
            ("align_s", align_s),
            ("count_s", count_s),
            ("segment_s", seg_s),
            ("error_position_s", err_s),
            ("bootstrap_s", boot_s),
            ("report_json_s", rep_s),
            ("total_s", total_s),
        ):
            best[key] = min(best[key], val)

    return {
        "hop_ms": hop_ms,
        "n_files": n_files,
        "duration_s_per_file": duration_s,
        "n_frames_per_file": n_frames,
        "best_of_repeats": repeats,
        "timings_s": {k: round(v, 4) for k, v in best.items()},
        "align_s_per_file": round(best["align_s"] / n_files, 4),
        "targets": {
            "align_per_file_le_0.1s": best["align_s"] / n_files <= 0.1,
            "total_le_5s": best["total_s"] <= 5.0,
        },
    }


def main() -> int:
    results = {
        "hop_10ms": bench_hop(10),
        "hop_20ms": bench_hop(20),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"\nSaved benchmark results to {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
