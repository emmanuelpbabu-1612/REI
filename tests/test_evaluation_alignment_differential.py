"""Differential test: linear align_frames vs naive O(F*I) reference (>=500 cases)."""

import numpy as np

from rei.evaluation.intervals import EPS, align_frames, frame_midpoints


def _naive_align_reference(
    starts: np.ndarray,
    ends: np.ndarray,
    label_idx: np.ndarray,
    n_frames: int,
    hop_s: float,
    frame_s: float,
    duration_s: float,
    mode: str,
) -> np.ndarray:
    """Deliberately naive O(F * I) reference aligner living only inside tests."""
    out = np.full(n_frames, -1, dtype=np.int16)
    mids = frame_midpoints(n_frames, hop_s, frame_s, duration_s, mode=mode)
    for i in range(n_frames):
        mid = float(mids[i])
        for j in range(starts.shape[0]):
            s = float(starts[j])
            e = float(ends[j])
            if s - EPS <= mid < e - EPS:
                out[i] = label_idx[j]
                break
    return out


def test_align_frames_matches_naive_reference_500_random_cases():
    rng = np.random.default_rng(2026)

    for case_idx in range(520):
        frame_s = float(rng.choice([0.01, 0.02, 0.03]))
        hop_s = float(rng.choice([frame_s, frame_s / 2.0]))
        n_frames = int(rng.integers(0, 60))
        duration_s = float(max(0.0, n_frames * hop_s - rng.uniform(0.0, frame_s * 0.8)))
        mode = "nominal" if case_idx % 2 == 0 else "actual"

        n_intervals = int(rng.integers(0, 20))
        if n_intervals == 0:
            starts = np.empty(0, dtype=np.float64)
            ends = np.empty(0, dtype=np.float64)
            label_idx = np.empty(0, dtype=np.int16)
        elif case_idx % 3 == 0:
            # Contiguous partitions with exact frame-boundary alignments
            cuts = np.sort(
                np.concatenate(
                    [
                        rng.uniform(0.0, max(duration_s, 0.05), size=max(0, n_intervals - 1)),
                    ]
                )
            )
            edges = np.concatenate(([0.0], cuts, [max(duration_s, 0.05) + 0.02]))
            # Filter strictly increasing beyond 1e-6 so intervals are valid
            kept = [edges[0]]
            for val in edges[1:]:
                if val - kept[-1] > 1e-6:
                    kept.append(val)
            edges = np.asarray(kept, dtype=np.float64)
            starts = edges[:-1]
            ends = edges[1:]
            label_idx = rng.integers(0, 4, size=starts.shape[0], dtype=np.int16)
        else:
            # Non-overlapping intervals with random gaps and occasional tiny intervals
            s_list = []
            e_list = []
            cursor = float(rng.uniform(0.0, 0.05))
            for _ in range(n_intervals):
                gap = 0.0 if rng.random() < 0.4 else float(rng.uniform(0.001, 0.05))
                s = cursor + gap
                dur = float(rng.choice([0.002, 0.01, 0.02, 0.05, rng.uniform(0.001, 0.1)]))
                e = s + dur
                s_list.append(s)
                e_list.append(e)
                cursor = e
            starts = np.asarray(s_list, dtype=np.float64)
            ends = np.asarray(e_list, dtype=np.float64)
            label_idx = rng.integers(0, 4, size=len(s_list), dtype=np.int16)

        got = align_frames(starts, ends, label_idx, n_frames, hop_s, frame_s, duration_s, mode)
        expected = _naive_align_reference(
            starts, ends, label_idx, n_frames, hop_s, frame_s, duration_s, mode
        )
        assert np.array_equal(got, expected), f"Mismatch in case {case_idx} (mode={mode})"
