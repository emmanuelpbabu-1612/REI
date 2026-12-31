"""Interval-length stratification, error mining, and hypothesis evaluation helpers."""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from rei.evaluation.datasets.base import EvalItem, IntervalTruth
from rei.evaluation.intervals import align_labeled_intervals, frame_midpoints

LENGTH_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("lt_0.5s", 0.0, 0.5),
    ("0.5_to_2s", 0.5, 2.0),
    ("2_to_10s", 2.0, 10.0),
    ("gt_10s", 10.0, math.inf),
)


def _bucket_name(duration_s: float) -> str:
    for name, lo, hi in LENGTH_BUCKETS:
        if lo <= duration_s < hi:
            return name
    return LENGTH_BUCKETS[-1][0]


def interval_length_stratification(
    items: Sequence[EvalItem],
    predictions_by_file: dict[str, np.ndarray],
    *,
    frame_ms: int = 20,
) -> dict[str, Any]:
    """Compute speech recall by speech-interval length and FPR by NO_SPEECH length."""
    hop_s = frame_ms / 1000.0
    speech_tp = {name: 0 for name, _, _ in LENGTH_BUCKETS}
    speech_fn = {name: 0 for name, _, _ in LENGTH_BUCKETS}
    non_fp = {name: 0 for name, _, _ in LENGTH_BUCKETS}
    non_tn = {name: 0 for name, _, _ in LENGTH_BUCKETS}

    for item in items:
        if not isinstance(item.truth, IntervalTruth):
            continue
        preds = np.asarray(predictions_by_file[item.file_id], dtype=np.bool_)
        n_frames = preds.shape[0]
        dur = item.expected_duration_s if item.expected_duration_s is not None else n_frames * hop_s
        ivs = item.truth.intervals
        # Assign each interval its own unique integer ID so length bucket is exact per interval.
        starts = np.asarray([iv.start for iv in ivs], dtype=np.float64)
        ends = np.asarray([iv.end for iv in ivs], dtype=np.float64)
        ids = np.arange(len(ivs), dtype=np.int16)
        from rei.evaluation.intervals import align_frames

        # Handle >32k intervals safely by falling back to bucket IDs directly.
        if len(ivs) > 30000:
            raise ValueError("Single file exceeded int16 interval ID limit.")
        aligned = align_frames(starts, ends, ids, n_frames, hop_s, hop_s, dur, mode="actual")
        for idx, iv in enumerate(ivs):
            mask = aligned == idx
            if not mask.any():
                continue
            b = _bucket_name(iv.end - iv.start)
            p_sub = preds[mask]
            if iv.is_speech:
                speech_tp[b] += int(np.count_nonzero(p_sub))
                speech_fn[b] += int(np.count_nonzero(~p_sub))
            else:
                non_fp[b] += int(np.count_nonzero(p_sub))
                non_tn[b] += int(np.count_nonzero(~p_sub))

    speech_out = {}
    non_out = {}
    total_fp = sum(non_fp.values())
    for name, _, _ in LENGTH_BUCKETS:
        s_tot = speech_tp[name] + speech_fn[name]
        n_tot = non_fp[name] + non_tn[name]
        speech_out[name] = {
            "tp": speech_tp[name],
            "fn": speech_fn[name],
            "frames": s_tot,
            "recall": speech_tp[name] / s_tot if s_tot else None,
        }
        non_out[name] = {
            "fp": non_fp[name],
            "tn": non_tn[name],
            "frames": n_tot,
            "fpr": non_fp[name] / n_tot if n_tot else None,
            "share_of_total_fp": non_fp[name] / total_fp if total_fp else None,
        }
    return {
        "speech_by_length": speech_out,
        "non_speech_by_length": non_out,
    }


def export_error_runs(
    items: Sequence[EvalItem],
    predictions_by_file: dict[str, np.ndarray],
    *,
    config_hash: str,
    out_csv: Path,
    frame_ms: int = 20,
    top_n: int = 20,
    offset_s: float = 900.0,
    clips_dir: Path | None = None,
    clip_pad_s: float = 1.0,
) -> list[dict[str, Any]]:
    """Export the top-N longest FP and FN runs per condition to CSV (+ optional clips)."""
    hop_s = frame_ms / 1000.0
    runs: list[dict[str, Any]] = []

    for item in items:
        if not isinstance(item.truth, IntervalTruth):
            continue
        preds = np.asarray(predictions_by_file[item.file_id], dtype=np.bool_)
        n_frames = preds.shape[0]
        dur = item.expected_duration_s if item.expected_duration_s is not None else n_frames * hop_s
        labels = sorted({iv.label for iv in item.truth.intervals})
        l2i = {lbl: i for i, lbl in enumerate(labels)}
        i2l = {i: lbl for lbl, i in l2i.items()}
        is_sp = {iv.label: iv.is_speech for iv in item.truth.intervals}
        aligned = align_labeled_intervals(
            item.truth.intervals,
            label_to_id=l2i,
            n_frames=n_frames,
            hop_s=hop_s,
            frame_s=hop_s,
            duration_s=dur,
            mode="actual",
        )
        mids = frame_midpoints(n_frames, hop_s, hop_s, dur, mode="actual")

        for lid, lbl in i2l.items():
            cond_mask = aligned == lid
            if not cond_mask.any():
                continue
            err_type = "FN" if is_sp[lbl] else "FP"
            err_mask = cond_mask & (~preds if is_sp[lbl] else preds)
            if not err_mask.any():
                continue
            padded = np.empty(n_frames + 2, dtype=np.bool_)
            padded[0] = False
            padded[1:-1] = err_mask
            padded[-1] = False
            diff = np.diff(padded.astype(np.int8))
            starts = np.flatnonzero(diff == 1)
            ends = np.flatnonzero(diff == -1) - 1
            for s_i, e_i in zip(starts, ends):
                rel_s = float(mids[s_i] - hop_s / 2.0)
                rel_e = float(mids[e_i] + hop_s / 2.0)
                runs.append(
                    {
                        "video_id": item.file_id,
                        "error_type": err_type,
                        "condition": lbl,
                        "rel_start_s": round(rel_s, 3),
                        "rel_end_s": round(rel_e, 3),
                        "abs_start_s": round(rel_s + offset_s, 3),
                        "abs_end_s": round(rel_e + offset_s, 3),
                        "duration_s": round(rel_e - rel_s, 3),
                        "config_hash": config_hash,
                        "audio_path": str(item.audio_path) if item.audio_path else "",
                    }
                )

    # Top-N longest per (error_type, condition)
    selected: list[dict[str, Any]] = []
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in runs:
        groups.setdefault((r["error_type"], r["condition"]), []).append(r)
    for key in sorted(groups):
        grp = sorted(groups[key], key=lambda x: x["duration_s"], reverse=True)
        selected.extend(grp[:top_n])

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "video_id",
        "error_type",
        "condition",
        "rel_start_s",
        "rel_end_s",
        "abs_start_s",
        "abs_end_s",
        "duration_s",
        "config_hash",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in selected:
            writer.writerow({k: row[k] for k in fieldnames})

    if clips_dir is not None and selected:
        clips_dir.mkdir(parents=True, exist_ok=True)
        audio_cache: dict[str, tuple[np.ndarray, int]] = {}
        for idx, row in enumerate(selected[:10]):
            ap = row["audio_path"]
            if not ap or not Path(ap).exists():
                continue
            if ap not in audio_cache:
                audio_cache[ap] = sf.read(ap, dtype="int16", always_2d=False)
            samples, sr = audio_cache[ap]
            s_idx = max(0, round((row["rel_start_s"] - clip_pad_s) * sr))
            e_idx = min(len(samples), round((row["rel_end_s"] + clip_pad_s) * sr))
            clip_name = f"{idx:02d}_{row['error_type']}_{row['condition']}_{row['video_id']}_{row['rel_start_s']:.1f}s.wav"
            sf.write(clips_dir / clip_name, samples[s_idx:e_idx], sr, subtype="PCM_16")

    return selected
