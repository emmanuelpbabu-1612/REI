"""Segment-level diagnostics, error-position breakdown, and operating points.

KERNEL CONTRACT (extract_segments_from_mask, error_position_counts):
- Backend hook: ``KERNEL_BACKEND = "python"``.
- ``extract_segments_from_mask`` takes a 1D bool array and timing parameters,
  returning ``(starts, ends)`` float64 arrays of merged speech segments.
- ``error_position_counts`` takes sorted float64 ``midpoints`` and
  ``transitions`` plus equal-length 1D bool ``truth`` and ``predictions`` arrays,
  returning binned FP/FN distance counts as plain integers.
- Note: GT granularity limits segment-level onset/offset precision (coarse
  annotations such as AVA-Speech do not mark exact phonetic boundaries).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from rei.evaluation.intervals import EPS

KERNEL_BACKEND = "python"

FP_BINS: tuple[tuple[str, float, float], ...] = (
    ("le_0.1s", 0.0, 0.1),
    ("0.1_to_0.5s", 0.1, 0.5),
    ("0.5_to_2.0s", 0.5, 2.0),
    ("gt_2.0s", 2.0, math.inf),
)

FN_BINS: tuple[tuple[str, float, float], ...] = (
    ("le_0.1s", 0.0, 0.1),
    ("0.1_to_0.5s", 0.1, 0.5),
    ("gt_0.5s", 0.5, math.inf),
)


def extract_segments_from_mask(
    mask: np.ndarray,
    hop_s: float,
    frame_s: float,
    duration_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract contiguous ``(starts, ends)`` speech segments from a boolean mask."""
    n = mask.shape[0]
    if n == 0 or not mask.any():
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    padded = np.empty(n + 2, dtype=np.bool_)
    padded[0] = False
    padded[1 : n + 1] = mask
    padded[n + 1] = False
    changes = np.diff(padded.astype(np.int8))
    run_starts = np.flatnonzero(changes == 1)
    run_ends = np.flatnonzero(changes == -1) - 1  # inclusive last frame index

    starts = run_starts.astype(np.float64) * hop_s
    ends = np.minimum(run_ends.astype(np.float64) * hop_s + frame_s, duration_s)
    return starts, ends


def _edge_error_stats(errors: list[float], unmatched: int) -> dict[str, Any]:
    if not errors:
        return {
            "matched_count": 0,
            "unmatched_count": unmatched,
            "median_s": None,
            "mae_s": None,
            "p95_abs_s": None,
        }
    arr = np.asarray(errors, dtype=np.float64)
    abs_arr = np.abs(arr)
    return {
        "matched_count": int(arr.size),
        "unmatched_count": unmatched,
        "median_s": float(np.median(arr)),
        "mae_s": float(np.mean(abs_arr)),
        "p95_abs_s": float(np.percentile(abs_arr, 95)),
    }


def _nearest_signed_error(
    gt_edge: float,
    pred_edges: np.ndarray,
    window_s: float,
) -> float | None:
    if pred_edges.size == 0:
        return None
    idx = int(np.searchsorted(pred_edges, gt_edge, side="left"))
    best: float | None = None
    for cand_idx in (idx - 1, idx):
        if 0 <= cand_idx < pred_edges.size:
            diff = float(pred_edges[cand_idx] - gt_edge)
            if abs(diff) <= window_s + EPS and (best is None or abs(diff) < abs(best)):
                best = diff
    return best


def compute_segment_metrics(
    gt_starts: np.ndarray,
    gt_ends: np.ndarray,
    pred_starts: np.ndarray,
    pred_ends: np.ndarray,
    *,
    edge_window_s: float = 1.0,
) -> dict[str, Any]:
    """Compute segment-level recall, spurious count, edge errors, and fragmentation.

    Note: ``edge_errors`` are signed (``pred_edge - gt_edge``); positive values
    indicate a late predicted onset or offset.
    """
    n_gt = int(gt_starts.shape[0])
    n_pred = int(pred_starts.shape[0])

    recall_any_count = 0
    recall_50_count = 0
    frag_counts: list[int] = []
    onset_errors: list[float] = []
    offset_errors: list[float] = []
    onset_unmatched = 0
    offset_unmatched = 0

    pred_has_overlap = np.zeros(n_pred, dtype=np.bool_)

    # Two-pointer sweep over sorted, non-overlapping GT and predicted segments.
    j_start = 0
    for i in range(n_gt):
        gs = float(gt_starts[i])
        ge = float(gt_ends[i])
        g_dur = ge - gs

        while j_start < n_pred and float(pred_ends[j_start]) <= gs + EPS:
            j_start += 1

        j = j_start
        overlap_total = 0.0
        overlapping_preds = 0
        while j < n_pred and float(pred_starts[j]) < ge - EPS:
            ov = min(ge, float(pred_ends[j])) - max(gs, float(pred_starts[j]))
            if ov > EPS:
                overlap_total += ov
                overlapping_preds += 1
                pred_has_overlap[j] = True
            j += 1

        if overlapping_preds > 0:
            recall_any_count += 1
            frag_counts.append(overlapping_preds)
            if g_dur > 0.0 and overlap_total / g_dur >= 0.5 - EPS:
                recall_50_count += 1

        on_err = _nearest_signed_error(gs, pred_starts, edge_window_s)
        if on_err is None:
            onset_unmatched += 1
        else:
            onset_errors.append(on_err)

        off_err = _nearest_signed_error(ge, pred_ends, edge_window_s)
        if off_err is None:
            offset_unmatched += 1
        else:
            offset_errors.append(off_err)

    spurious_count = int(np.count_nonzero(~pred_has_overlap))
    return {
        "gt_segments": n_gt,
        "pred_segments": n_pred,
        "recall_any_count": recall_any_count,
        "recall_any": recall_any_count / n_gt if n_gt else None,
        "recall_50_count": recall_50_count,
        "recall_50": recall_50_count / n_gt if n_gt else None,
        "spurious_segments": spurious_count,
        "onset_error": _edge_error_stats(onset_errors, onset_unmatched),
        "offset_error": _edge_error_stats(offset_errors, offset_unmatched),
        "fragmentation": {
            "mean": float(np.mean(frag_counts)) if frag_counts else None,
            "max": int(max(frag_counts)) if frag_counts else None,
            "detected_gt_segments": len(frag_counts),
        },
        "_raw_onset_errors": onset_errors,
        "_raw_offset_errors": offset_errors,
        "_raw_frag_counts": frag_counts,
        "edge_window_s": edge_window_s,
    }


def strip_raw_segment_fields(seg: dict[str, Any]) -> dict[str, Any]:
    """Remove internal pooling arrays before serializing segment metrics."""
    return {k: v for k, v in seg.items() if not k.startswith("_raw_")}


def pool_segment_metrics(per_file: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate segment metrics across files without averaging ratios."""
    if not per_file:
        return strip_raw_segment_fields(
            compute_segment_metrics(
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )
        )
    n_gt = sum(s["gt_segments"] for s in per_file)
    n_pred = sum(s["pred_segments"] for s in per_file)
    r_any = sum(s["recall_any_count"] for s in per_file)
    r_50 = sum(s["recall_50_count"] for s in per_file)
    spurious = sum(s["spurious_segments"] for s in per_file)
    onset_errs: list[float] = []
    offset_errs: list[float] = []
    frag_counts: list[int] = []
    onset_unmatched = 0
    offset_unmatched = 0
    edge_window = per_file[0]["edge_window_s"]

    for s in per_file:
        onset_errs.extend(s.get("_raw_onset_errors", []))
        offset_errs.extend(s.get("_raw_offset_errors", []))
        frag_counts.extend(s.get("_raw_frag_counts", []))
        onset_unmatched += s["onset_error"]["unmatched_count"]
        offset_unmatched += s["offset_error"]["unmatched_count"]

    return {
        "gt_segments": n_gt,
        "pred_segments": n_pred,
        "recall_any_count": r_any,
        "recall_any": r_any / n_gt if n_gt else None,
        "recall_50_count": r_50,
        "recall_50": r_50 / n_gt if n_gt else None,
        "spurious_segments": spurious,
        "onset_error": _edge_error_stats(onset_errs, onset_unmatched),
        "offset_error": _edge_error_stats(offset_errs, offset_unmatched),
        "fragmentation": {
            "mean": float(np.mean(frag_counts)) if frag_counts else None,
            "max": int(max(frag_counts)) if frag_counts else None,
            "detected_gt_segments": len(frag_counts),
        },
        "edge_window_s": edge_window,
    }


def _bin_distances(
    distances: np.ndarray,
    bins: tuple[tuple[str, float, float], ...],
) -> dict[str, int]:
    counts: dict[str, int] = {name: 0 for name, _, _ in bins}
    if distances.size == 0:
        return counts
    for name, lo, hi in bins:
        if lo == 0.0:
            counts[name] = int(np.count_nonzero(distances <= hi + EPS))
        elif math.isinf(hi):
            counts[name] = int(np.count_nonzero(distances > lo + EPS))
        else:
            counts[name] = int(
                np.count_nonzero((distances > lo + EPS) & (distances <= hi + EPS))
            )
    return counts


def error_position_counts(
    midpoints: np.ndarray,
    truth: np.ndarray,
    predictions: np.ndarray,
    transitions: np.ndarray,
) -> dict[str, Any]:
    """Bin FP and FN frames by distance to the nearest GT binary transition."""
    fp_mask = (~truth) & predictions
    fn_mask = truth & (~predictions)
    fp_total = int(np.count_nonzero(fp_mask))
    fn_total = int(np.count_nonzero(fn_mask))

    if transitions.shape[0] == 0:
        return {
            "fp": {name: 0 for name, _, _ in FP_BINS},
            "fn": {name: 0 for name, _, _ in FN_BINS},
            "fp_no_transition": fp_total,
            "fn_no_transition": fn_total,
            "fp_total": fp_total,
            "fn_total": fn_total,
        }

    def _distances(points: np.ndarray) -> np.ndarray:
        if points.size == 0:
            return np.empty(0, dtype=np.float64)
        idx = np.searchsorted(transitions, points, side="left")
        dist = np.full(points.shape[0], np.inf, dtype=np.float64)
        has_r = idx < transitions.shape[0]
        if has_r.any():
            dist[has_r] = np.minimum(
                dist[has_r], np.abs(transitions[idx[has_r]] - points[has_r])
            )
        has_l = idx > 0
        if has_l.any():
            dist[has_l] = np.minimum(
                dist[has_l], np.abs(points[has_l] - transitions[idx[has_l] - 1])
            )
        return dist

    return {
        "fp": _bin_distances(_distances(midpoints[fp_mask]), FP_BINS),
        "fn": _bin_distances(_distances(midpoints[fn_mask]), FN_BINS),
        "fp_no_transition": 0,
        "fn_no_transition": 0,
        "fp_total": fp_total,
        "fn_total": fn_total,
    }


def pool_error_positions(per_file: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Sum error-position bin counts across files."""
    fp_bins = {name: 0 for name, _, _ in FP_BINS}
    fn_bins = {name: 0 for name, _, _ in FN_BINS}
    fp_no_tr = 0
    fn_no_tr = 0
    fp_total = 0
    fn_total = 0
    for item in per_file:
        for k in fp_bins:
            fp_bins[k] += item["fp"][k]
        for k in fn_bins:
            fn_bins[k] += item["fn"][k]
        fp_no_tr += item["fp_no_transition"]
        fn_no_tr += item["fn_no_transition"]
        fp_total += item["fp_total"]
        fn_total += item["fn_total"]
    return {
        "fp": fp_bins,
        "fn": fn_bins,
        "fp_no_transition": fp_no_tr,
        "fn_no_transition": fn_no_tr,
        "fp_total": fp_total,
        "fn_total": fn_total,
    }


def compute_operating_points(
    pooled_entries: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute (FPR, recall, F1) operating points with Pareto-optimality flags.

    A point is Pareto-optimal when no other point has both ``fpr <= p.fpr`` and
    ``recall >= p.recall`` with at least one strict inequality.
    """
    points: list[dict[str, Any]] = []
    for entry in pooled_entries:
        metrics = entry["metrics"]
        points.append(
            {
                "config_hash": entry["config_hash"],
                "engine": entry["engine"],
                "fpr": metrics["fpr"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "pareto_optimal": False,
            }
        )

    for i, p in enumerate(points):
        if p["fpr"] is None or p["recall"] is None:
            continue
        dominated = False
        for j, q in enumerate(points):
            if i == j or q["fpr"] is None or q["recall"] is None:
                continue
            if (
                q["fpr"] <= p["fpr"]
                and q["recall"] >= p["recall"]
                and (q["fpr"] < p["fpr"] or q["recall"] > p["recall"])
            ):
                dominated = True
                break
        p["pareto_optimal"] = not dominated
    return points
