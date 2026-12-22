"""Block-bootstrap confidence intervals operating purely on confusion counts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from rei.evaluation.metrics import ConfusionCounts

DEFAULT_BLOCK_DURATION_S = 10.0
DEFAULT_SEED = 12345


def counts_by_block(
    midpoints: np.ndarray,
    truth: np.ndarray,
    predictions: np.ndarray,
    *,
    block_duration_s: float = DEFAULT_BLOCK_DURATION_S,
) -> list[tuple[int, int, int, int]]:
    """Aggregate frame confusion counts into fixed-duration time blocks."""
    if midpoints.shape[0] == 0:
        return []
    if block_duration_s <= 0.0:
        raise ValueError(f"block_duration_s must be positive, got {block_duration_s}.")

    block_ids = np.floor(midpoints / block_duration_s).astype(np.int64)
    tp = (truth & predictions).astype(np.int64)
    fp = ((~truth) & predictions).astype(np.int64)
    fn = (truth & (~predictions)).astype(np.int64)
    tn = ((~truth) & (~predictions)).astype(np.int64)

    unique_blocks, inverse = np.unique(block_ids, return_inverse=True)
    n_blocks = unique_blocks.shape[0]
    tp_b = np.bincount(inverse, weights=tp, minlength=n_blocks).astype(np.int64)
    fp_b = np.bincount(inverse, weights=fp, minlength=n_blocks).astype(np.int64)
    fn_b = np.bincount(inverse, weights=fn, minlength=n_blocks).astype(np.int64)
    tn_b = np.bincount(inverse, weights=tn, minlength=n_blocks).astype(np.int64)

    return [
        (int(tp_b[i]), int(fp_b[i]), int(fn_b[i]), int(tn_b[i]))
        for i in range(n_blocks)
    ]


def _percentile_ci(samples: list[float], ci: float) -> dict[str, float | int | None]:
    if not samples:
        return {"low": None, "high": None, "n_defined": 0}
    alpha = (1.0 - ci) / 2.0
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "low": float(np.percentile(arr, alpha * 100.0)),
        "high": float(np.percentile(arr, (1.0 - alpha) * 100.0)),
        "n_defined": int(arr.size),
    }


def block_bootstrap_ci(
    block_counts: Sequence[ConfusionCounts | tuple[int, int, int, int]],
    *,
    n_resamples: int = 1000,
    seed: int = DEFAULT_SEED,
    block_duration_s: float = DEFAULT_BLOCK_DURATION_S,
    ci: float = 0.95,
) -> dict[str, Any]:
    """Compute percentile bootstrap CIs for pooled recall, FPR, and F1."""
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}.")
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be between 0 and 1, got {ci}.")

    n_blocks = len(block_counts)
    if n_blocks == 0:
        return {
            "ci_method": "block_bootstrap_10s_within_files",
            "block_duration_s": block_duration_s,
            "n_blocks": 0,
            "n_resamples": n_resamples,
            "seed": seed,
            "confidence_level": ci,
            "recall": {"low": None, "high": None, "n_defined": 0},
            "fpr": {"low": None, "high": None, "n_defined": 0},
            "f1": {"low": None, "high": None, "n_defined": 0},
            "note": (
                "With few videos, within-file block bootstrap captures "
                "within-video variance only, not between-video variance."
            ),
        }

    arr = np.asarray(
        [
            (c.tp, c.fp, c.fn, c.tn) if isinstance(c, ConfusionCounts) else c
            for c in block_counts
        ],
        dtype=np.int64,
    )
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blocks, size=(n_resamples, n_blocks))
    totals = arr[idx].sum(axis=1)  # (n_resamples, 4)

    tp = totals[:, 0].astype(np.float64)
    fp = totals[:, 1].astype(np.float64)
    fn = totals[:, 2].astype(np.float64)
    tn = totals[:, 3].astype(np.float64)

    truth_pos = tp + fn
    truth_neg = fp + tn
    pred_pos = tp + fp

    rec_mask = truth_pos > 0
    rec_samples = (tp[rec_mask] / truth_pos[rec_mask]).tolist()

    fpr_mask = truth_neg > 0
    fpr_samples = (fp[fpr_mask] / truth_neg[fpr_mask]).tolist()

    f1_mask = (truth_pos > 0) & (pred_pos > 0)
    f1_num = 2.0 * tp[f1_mask]
    f1_den = 2.0 * tp[f1_mask] + fp[f1_mask] + fn[f1_mask]
    f1_samples = np.where(f1_den > 0, f1_num / f1_den, 0.0).tolist()

    return {
        "ci_method": "block_bootstrap_10s_within_files",
        "block_duration_s": block_duration_s,
        "n_blocks": n_blocks,
        "n_resamples": n_resamples,
        "seed": seed,
        "confidence_level": ci,
        "recall": _percentile_ci(rec_samples, ci),
        "fpr": _percentile_ci(fpr_samples, ci),
        "f1": _percentile_ci(f1_samples, ci),
        "note": (
            "With few videos, within-file block bootstrap captures "
            "within-video variance only, not between-video variance."
        ),
    }
