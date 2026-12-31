"""Content-addressed inference/stage cache and append-only run index."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from rei.evaluation.evaluator import EngineSpec, VadOutput, default_infer
from rei.evaluation.provenance import canonical_json

DEFAULT_CACHE_DIR = Path("data/local/cache")
DEFAULT_RUN_INDEX_PATH = Path("data/local/runs/index.jsonl")

_REI_ENGINE_SOURCE_FILES = (
    Path("src/rei/audio/io.py"),
    Path("src/rei/audio/normalize.py"),
    Path("src/rei/audio/resample.py"),
    Path("src/rei/audio/preprocessing.py"),
    Path("src/rei/audio/framing.py"),
    Path("src/rei/engines/energy.py"),
    Path("src/rei/engines/webrtc.py"),
    Path("src/rei/postprocessing/smoothing.py"),
    Path("src/rei/postprocessing/hangover.py"),
    Path("src/rei/postprocessing/segments.py"),
    Path("src/rei/pipeline/runner.py"),
)


def compute_stage_source_hash(source_files: Sequence[Path] = _REI_ENGINE_SOURCE_FILES) -> str:
    """Hash all REI pipeline source files so any code change invalidates cache entries."""
    digest = hashlib.sha256()
    for path in source_files:
        digest.update(str(path).encode("utf-8"))
        digest.update(b"\0")
        if path.exists():
            digest.update(path.read_bytes())
        else:
            digest.update(b"<missing>")
        digest.update(b"\0")
    return digest.hexdigest()


def _audio_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def clear_cache(cache_dir: Path = DEFAULT_CACHE_DIR) -> None:
    if cache_dir.exists():
        shutil.rmtree(cache_dir)


def _stage_base_config(spec: EngineSpec) -> dict[str, Any]:
    """Config affecting raw frame-level engine predictions (excludes postprocessing)."""
    base: dict[str, Any] = {
        "engine": spec.engine,
        "frame_ms": spec.frame_ms,
        "overlap_ms": spec.overlap_ms,
        "target_rate": spec.target_rate,
    }
    if spec.engine == "energy":
        base["threshold_db"] = -40.0 if spec.threshold_db is None else float(spec.threshold_db)
    elif spec.engine == "webrtc":
        base["aggressiveness"] = 2 if spec.aggressiveness is None else int(spec.aggressiveness)
    return base


def make_cached_infer(
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    source_hash: str | None = None,
    stage_split: bool = True,
):
    """Return an ``InferFn`` backed by a content-addressed ``.npz`` cache.

    When ``stage_split=True``, caches raw frame-level decisions per
    ``(audio_sha256, engine_base_config, source_hash)`` and applies the exact
    existing ``smooth_predictions`` + ``apply_hangover`` functions cheaply on
    cache hit (bit-identical to ``run_vad``).
    """
    from rei.postprocessing.hangover import apply_hangover
    from rei.postprocessing.smoothing import smooth_predictions

    src_hash = source_hash if source_hash is not None else compute_stage_source_hash()
    cache_root = Path(cache_dir)
    audio_hash_memo: dict[Path, str] = {}

    def _infer(audio_path: Path, spec: EngineSpec) -> VadOutput:
        audio_path = Path(audio_path)
        if audio_path not in audio_hash_memo:
            audio_hash_memo[audio_path] = _audio_sha256(audio_path)
        a_hash = audio_hash_memo[audio_path]

        if stage_split and spec.engine in ("energy", "webrtc"):
            stage_name = "raw_decisions"
            key_cfg = _stage_base_config(spec)
        else:
            stage_name = "full_run_vad"
            key_cfg = spec.to_config_dict()

        key_raw = canonical_json(
            {
                "audio_sha256": a_hash,
                "stage": stage_name,
                "config": key_cfg,
                "source_hash": src_hash,
            }
        )
        key = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()
        npz_path = cache_root / key[:2] / f"{key}.npz"

        t0 = time.perf_counter()
        if npz_path.exists():
            with np.load(npz_path, allow_pickle=False) as data:
                raw_preds = np.asarray(data["predictions"], dtype=np.bool_)
                sr = int(data["sample_rate"])
                frame_ms = int(data["frame_ms"])
                hop_ms = int(data["hop_ms"])
                duration_s = float(data["duration_s"])
            if stage_name == "raw_decisions":
                preds_list = smooth_predictions(raw_preds.tolist(), window_size=spec.smoothing_window)
                preds_list = apply_hangover(preds_list, hangover_frames=spec.hangover_frames)
                final_preds = np.asarray(preds_list, dtype=np.bool_)
            else:
                final_preds = raw_preds
            return VadOutput(
                predictions=final_preds,
                sample_rate=sr,
                frame_ms=frame_ms,
                hop_ms=hop_ms,
                duration_s=duration_s,
                wall_seconds=time.perf_counter() - t0,
            )

        if stage_name == "raw_decisions":
            raw_spec = EngineSpec(
                engine=spec.engine,
                frame_ms=spec.frame_ms,
                overlap_ms=spec.overlap_ms,
                target_rate=spec.target_rate,
                threshold_db=spec.threshold_db,
                aggressiveness=spec.aggressiveness,
                smoothing_window=1,
                hangover_frames=0,
                min_segment_duration=0.0,
            )
            raw_out = default_infer(audio_path, raw_spec)
            npz_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = npz_path.with_name(f".{npz_path.name}.{os.getpid()}.tmp.npz")
            with tmp_path.open("wb") as handle:
                np.savez(
                    handle,
                    predictions=np.asarray(raw_out.predictions, dtype=np.bool_),
                    sample_rate=np.int64(raw_out.sample_rate),
                    frame_ms=np.int64(raw_out.frame_ms),
                    hop_ms=np.int64(raw_out.hop_ms),
                    duration_s=np.float64(raw_out.duration_s),
                )
            os.replace(tmp_path, npz_path)

            preds_list = smooth_predictions(
                np.asarray(raw_out.predictions, dtype=np.bool_).tolist(),
                window_size=spec.smoothing_window,
            )
            preds_list = apply_hangover(preds_list, hangover_frames=spec.hangover_frames)
            return VadOutput(
                predictions=np.asarray(preds_list, dtype=np.bool_),
                sample_rate=raw_out.sample_rate,
                frame_ms=raw_out.frame_ms,
                hop_ms=raw_out.hop_ms,
                duration_s=raw_out.duration_s,
                wall_seconds=time.perf_counter() - t0,
            )

        out = default_infer(audio_path, spec)
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = npz_path.with_name(f".{npz_path.name}.{os.getpid()}.tmp.npz")
        with tmp_path.open("wb") as handle:
            np.savez(
                handle,
                predictions=np.asarray(out.predictions, dtype=np.bool_),
                sample_rate=np.int64(out.sample_rate),
                frame_ms=np.int64(out.frame_ms),
                hop_ms=np.int64(out.hop_ms),
                duration_s=np.float64(out.duration_s),
            )
        os.replace(tmp_path, npz_path)
        return out

    return _infer


def append_run_index(
    *,
    run_id: str,
    purpose: str,
    dataset: str,
    config_hashes: Sequence[str],
    report_path: str | None,
    fingerprint: str,
    protocol_sha256: str | None = None,
    git_commit: str | None = None,
    git_dirty: bool | None = None,
    index_path: Path = DEFAULT_RUN_INDEX_PATH,
) -> dict[str, Any]:
    """Append an evaluation/sweep entry to ``data/local/runs/index.jsonl``."""
    entry = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "purpose": purpose,
        "dataset": dataset,
        "protocol_sha256": protocol_sha256,
        "config_hashes": list(config_hashes),
        "report_path": report_path,
        "fingerprint": fingerprint,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "argv": list(sys.argv),
    }
    path = Path(index_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def _worker_infer_task(
    audio_path: str,
    spec_dict: dict[str, Any],
    cache_dir: str | None,
    source_hash: str,
) -> tuple[str, str, VadOutput]:
    """Top-level picklable worker executing inference inside a child process."""
    spec = EngineSpec(**spec_dict)
    path = Path(audio_path)
    if cache_dir is not None:
        infer_fn = make_cached_infer(cache_dir=Path(cache_dir), source_hash=source_hash)
    else:
        infer_fn = default_infer
    out = infer_fn(path, spec)
    return (audio_path, spec.config_hash, out)


def make_parallel_precomputed_infer(
    audio_paths: Sequence[Path],
    specs: Sequence[EngineSpec],
    *,
    jobs: int = 1,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    source_hash: str | None = None,
):
    """Run (audio_path, spec) inference in parallel with deterministic ordering.

    When ``jobs <= 1``, delegates directly to sequential cached/default inference.
    """
    from concurrent.futures import ProcessPoolExecutor

    src_hash = source_hash if source_hash is not None else compute_stage_source_hash()
    if jobs <= 1:
        if cache_dir is not None:
            return make_cached_infer(cache_dir=cache_dir, source_hash=src_hash)
        return default_infer

    unique_paths = sorted({str(Path(p)) for p in audio_paths})
    tasks = [
        (
            p,
            {
                "engine": s.engine,
                "frame_ms": s.frame_ms,
                "overlap_ms": s.overlap_ms,
                "target_rate": s.target_rate,
                "threshold_db": s.threshold_db,
                "aggressiveness": s.aggressiveness,
                "smoothing_window": s.smoothing_window,
                "hangover_frames": s.hangover_frames,
                "min_segment_duration": s.min_segment_duration,
            },
            str(cache_dir) if cache_dir is not None else None,
            src_hash,
        )
        for p in unique_paths
        for s in specs
    ]

    results: dict[tuple[str, str], VadOutput] = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for p_str, chash, out in pool.map(
            _worker_infer_task,
            [t[0] for t in tasks],
            [t[1] for t in tasks],
            [t[2] for t in tasks],
            [t[3] for t in tasks],
        ):
            results[(p_str, chash)] = out

    def _lookup(audio_path: Path, spec: EngineSpec) -> VadOutput:
        return results[(str(Path(audio_path)), spec.config_hash)]

    return _lookup
