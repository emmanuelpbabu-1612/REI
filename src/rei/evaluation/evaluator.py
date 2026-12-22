"""Core VAD evaluation orchestration with dependency-injected inference."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rei.evaluation.datasets.ava_speech import ALL_LABELS_ORDERED, POSITIVE_LABELS
from rei.evaluation.datasets.base import EvalItem, FrameMaskTruth, IntervalTruth
from rei.evaluation.diagnostics import (
    DURATION_MISMATCH,
    INFERENCE_ERROR,
    INVALID_INTERVALS,
    MISSING_ANNOTATION,
    MISSING_AUDIO,
    SKIPPED_NO_AUDIO,
    UNLABELLED_FRAMES_PRESENT,
    UNREADABLE_AUDIO,
    Diagnostic,
    EvaluationError,
)
from rei.evaluation.guard import (
    DEFAULT_LEDGER_PATH,
    Purpose,
    append_ledger_entry,
    check_split_access,
)
from rei.evaluation.intervals import (
    MidpointMode,
    align_labeled_intervals,
    binary_transitions,
    check_prediction_length,
    collar_mask,
    frame_midpoints,
    merge_binary_segments,
    validate_intervals,
)
from rei.evaluation.metrics import (
    ConfusionCounts,
    macro_average,
    metrics_from_counts,
)
from rei.evaluation.provenance import collect_provenance, config_hash
from rei.evaluation.segments import (
    compute_operating_points,
    compute_segment_metrics,
    error_position_counts,
    extract_segments_from_mask,
    pool_error_positions,
    pool_segment_metrics,
    strip_raw_segment_fields,
)
from rei.evaluation.stats import (
    DEFAULT_BLOCK_DURATION_S,
    DEFAULT_SEED,
    block_bootstrap_ci,
    counts_by_block,
)


@dataclass(frozen=True)
class EngineSpec:
    """Immutable VAD engine and pipeline configuration."""

    engine: str
    frame_ms: int = 20
    overlap_ms: int = 0
    target_rate: int = 16000
    threshold_db: float | None = None
    aggressiveness: int | None = None
    smoothing_window: int = 1
    hangover_frames: int = 0
    min_segment_duration: float = 0.0

    def to_config_dict(self) -> dict[str, Any]:
        """Canonical config dictionary used for hashing and reporting."""
        cfg: dict[str, Any] = {
            "engine": self.engine,
            "frame_ms": self.frame_ms,
            "overlap_ms": self.overlap_ms,
            "target_rate": self.target_rate,
            "smoothing_window": self.smoothing_window,
            "hangover_frames": self.hangover_frames,
            "min_segment_duration": self.min_segment_duration,
        }
        if self.engine == "energy":
            cfg["threshold_db"] = -40.0 if self.threshold_db is None else float(self.threshold_db)
        elif self.engine == "webrtc":
            cfg["aggressiveness"] = 2 if self.aggressiveness is None else int(self.aggressiveness)
        else:
            if self.threshold_db is not None:
                cfg["threshold_db"] = float(self.threshold_db)
            if self.aggressiveness is not None:
                cfg["aggressiveness"] = int(self.aggressiveness)
        return cfg

    @property
    def config_hash(self) -> str:
        return config_hash(self.to_config_dict())

    @property
    def short_hash(self) -> str:
        return self.config_hash[:12]

    @property
    def label(self) -> str:
        if self.engine == "energy":
            thr = -40.0 if self.threshold_db is None else self.threshold_db
            return f"{thr:g} dBFS"
        if self.engine == "webrtc":
            agg = 2 if self.aggressiveness is None else self.aggressiveness
            return f"Mode {agg}"
        return self.short_hash


@dataclass(frozen=True)
class VadOutput:
    """Normalized output returned by an injected inference function."""

    predictions: np.ndarray
    sample_rate: int
    frame_ms: int
    hop_ms: int
    duration_s: float
    wall_seconds: float = 0.0
    stage_timings_s: dict[str, float] | None = None


InferFn = Callable[[Path, EngineSpec], VadOutput]


def default_infer(audio_path: Path, spec: EngineSpec) -> VadOutput:
    """Default inference adapter calling ``rei.pipeline.runner.run_vad``."""
    import soundfile as sf

    from rei.pipeline.runner import run_vad

    t0 = time.perf_counter()
    kwargs: dict[str, Any] = {
        "file_path": audio_path,
        "engine": spec.engine,
        "frame_ms": spec.frame_ms,
        "overlap_ms": spec.overlap_ms,
        "target_rate": spec.target_rate,
        "min_segment_duration": spec.min_segment_duration,
        "smoothing_window": spec.smoothing_window,
        "hangover_frames": spec.hangover_frames,
    }
    if spec.threshold_db is not None:
        kwargs["threshold_db"] = spec.threshold_db
    if spec.aggressiveness is not None:
        kwargs["aggressiveness"] = spec.aggressiveness

    result = run_vad(**kwargs)
    wall = time.perf_counter() - t0
    info = sf.info(audio_path)
    preds = np.asarray(result.predictions, dtype=np.bool_)
    hop_ms = spec.frame_ms - spec.overlap_ms
    return VadOutput(
        predictions=preds,
        sample_rate=result.sample_rate,
        frame_ms=result.frame_ms,
        hop_ms=hop_ms,
        duration_s=float(info.duration),
        wall_seconds=wall,
    )


@dataclass
class EvaluationRun:
    """Complete result object produced by ``Evaluator.run``."""

    dataset: str
    protocol: dict[str, Any]
    engines: list[dict[str, Any]]
    per_file: list[dict[str, Any]]
    pooled: dict[str, Any]
    per_split: dict[str, Any]
    per_condition: dict[str, Any] | None
    per_container: dict[str, Any] | None
    segment_metrics: dict[str, Any] | None
    error_position: dict[str, Any] | None
    operating_points: list[dict[str, Any]] | None
    confidence_intervals: dict[str, Any] | None
    diagnostics: list[Diagnostic] = field(default_factory=list)
    runtime: dict[str, Any] = field(default_factory=dict)
    files_evaluated: int = 0
    files_failed: int = 0
    files_skipped: int = 0
    failed_files: list[dict[str, Any]] = field(default_factory=list)
    skipped_files: list[dict[str, Any]] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)


def _format_collar_key(collar_s: float) -> str:
    return f"{float(collar_s):.6g}"


def _build_condition_block(
    label_ids: np.ndarray,
    id_to_label: dict[int, str],
    predictions: np.ndarray,
    active_mask: np.ndarray,
    hop_s: float,
    overall_counts: ConfusionCounts,
) -> dict[str, Any] | None:
    """Compute per-condition breakdown and assert sum invariants against overall."""
    labels_present = set(id_to_label.values())
    if not any(lbl in labels_present for lbl in POSITIVE_LABELS):
        return None

    active_preds = predictions[active_mask]
    active_labels = label_ids[active_mask]

    positive_block: dict[str, Any] = {}
    sum_tp = 0
    sum_fn = 0
    for pos_label in POSITIVE_LABELS:
        lid = next((k for k, v in id_to_label.items() if v == pos_label), None)
        if lid is None:
            m = np.zeros(active_labels.shape[0], dtype=np.bool_)
        else:
            m = active_labels == lid
        gt_frames = int(np.count_nonzero(m))
        tp = int(np.count_nonzero(m & active_preds))
        fn = int(np.count_nonzero(m & (~active_preds)))
        sum_tp += tp
        sum_fn += fn
        positive_block[pos_label] = {
            "gt_frames": gt_frames,
            "gt_seconds": gt_frames * hop_s,
            "tp": tp,
            "fn": fn,
            "recall": tp / gt_frames if gt_frames else None,
        }

    no_speech_id = next((k for k, v in id_to_label.items() if v == "NO_SPEECH"), None)
    if no_speech_id is None:
        ns_mask = np.zeros(active_labels.shape[0], dtype=np.bool_)
    else:
        ns_mask = active_labels == no_speech_id
    ns_frames = int(np.count_nonzero(ns_mask))
    ns_fp = int(np.count_nonzero(ns_mask & active_preds))
    ns_tn = int(np.count_nonzero(ns_mask & (~active_preds)))

    if sum_tp != overall_counts.tp:
        raise AssertionError(
            f"Condition TP invariant violated: sum={sum_tp} != overall={overall_counts.tp}"
        )
    if sum_fn != overall_counts.fn:
        raise AssertionError(
            f"Condition FN invariant violated: sum={sum_fn} != overall={overall_counts.fn}"
        )
    if ns_fp != overall_counts.fp:
        raise AssertionError(
            f"NO_SPEECH FP invariant violated: ns_fp={ns_fp} != overall={overall_counts.fp}"
        )
    if ns_tn != overall_counts.tn:
        raise AssertionError(
            f"NO_SPEECH TN invariant violated: ns_tn={ns_tn} != overall={overall_counts.tn}"
        )

    return {
        **positive_block,
        "NO_SPEECH": {
            "gt_frames": ns_frames,
            "gt_seconds": ns_frames * hop_s,
            "fp": ns_fp,
            "tn": ns_tn,
            "fpr": ns_fp / ns_frames if ns_frames else None,
        },
    }


def _pool_condition_blocks(blocks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    pooled: dict[str, Any] = {}
    for pos_label in POSITIVE_LABELS:
        gt_frames = sum(b[pos_label]["gt_frames"] for b in blocks)
        gt_seconds = sum(b[pos_label]["gt_seconds"] for b in blocks)
        tp = sum(b[pos_label]["tp"] for b in blocks)
        fn = sum(b[pos_label]["fn"] for b in blocks)
        pooled[pos_label] = {
            "gt_frames": gt_frames,
            "gt_seconds": gt_seconds,
            "tp": tp,
            "fn": fn,
            "recall": tp / gt_frames if gt_frames else None,
        }
    ns_frames = sum(b["NO_SPEECH"]["gt_frames"] for b in blocks)
    ns_seconds = sum(b["NO_SPEECH"]["gt_seconds"] for b in blocks)
    ns_fp = sum(b["NO_SPEECH"]["fp"] for b in blocks)
    ns_tn = sum(b["NO_SPEECH"]["tn"] for b in blocks)
    pooled["NO_SPEECH"] = {
        "gt_frames": ns_frames,
        "gt_seconds": ns_seconds,
        "fp": ns_fp,
        "tn": ns_tn,
        "fpr": ns_fp / ns_frames if ns_frames else None,
    }
    return pooled


def _midpoint_mode_for_item(item: EvalItem, override: MidpointMode | None) -> MidpointMode:
    if override is not None:
        return override
    if item.dataset == "fsdd":
        return "nominal"
    return "actual"


class Evaluator:
    """Runs one or more VAD engines over ``EvalItem`` entries with strict accounting."""

    def __init__(
        self,
        infer: InferFn = default_infer,
        *,
        strict: bool = False,
        duration_tolerance_s: float = 0.5,
        ledger_path: Path = DEFAULT_LEDGER_PATH,
        keep_masks: bool = False,
        warn_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.infer = infer
        self.strict = strict
        self.duration_tolerance_s = duration_tolerance_s
        self.ledger_path = Path(ledger_path)
        self.keep_masks = keep_masks
        self.warn_fn = warn_fn

    def _record_failure(
        self,
        diagnostic: Diagnostic,
        *,
        diagnostics: list[Diagnostic],
        failed_files: list[dict[str, Any]],
        file_id: str,
        engine_hash: str | None = None,
    ) -> None:
        diagnostics.append(diagnostic)
        failed_files.append(
            {
                "file_id": file_id,
                "config_hash": engine_hash,
                "code": diagnostic.code,
                "message": diagnostic.message,
            }
        )
        if self.strict:
            raise EvaluationError(diagnostic)

    def run(
        self,
        items: Sequence[EvalItem],
        engines: Sequence[EngineSpec],
        *,
        purpose: Purpose = "tuning",
        collars: Sequence[float] = (0.0,),
        midpoint_mode: MidpointMode | None = None,
        segment_metrics: bool = False,
        error_position: bool = False,
        bootstrap: int | None = None,
        bootstrap_seed: int = DEFAULT_SEED,
        config_id: str | None = None,
        manifest_sha256: str | None = None,
        argv: Sequence[str] | None = None,
    ) -> EvaluationRun:
        """Evaluate ``engines`` across ``items`` under ``purpose`` protocol."""
        t_run_start = time.perf_counter()
        item_list = list(items)
        engine_list = list(engines)
        collar_list = tuple(float(c) for c in collars)
        if not collar_list:
            raise ValueError("collars must contain at least one value.")
        for c in collar_list:
            if c < 0.0 or not math.isfinite(c):
                raise ValueError(f"collar must be finite and non-negative, got {c}.")

        # Held-out guard check before any inference runs.
        touches_held_out = check_split_access(
            item_list,
            purpose=purpose,
            config_id=config_id,
            n_configs=len(engine_list),
        )

        provenance = collect_provenance(argv=argv, manifest_sha256=manifest_sha256)
        if touches_held_out:
            spec = engine_list[0]
            append_ledger_entry(
                config_hash=spec.config_hash,
                engine=spec.engine,
                git_commit=provenance.get("git_commit"),
                git_dirty=provenance.get("git_dirty"),
                argv=argv,
                ledger_path=self.ledger_path,
                warn_fn=self.warn_fn,
            )

        diagnostics: list[Diagnostic] = []
        failed_files: list[dict[str, Any]] = []
        skipped_files: list[dict[str, Any]] = []
        per_file_records: list[dict[str, Any]] = []

        # Track per-item status cleanly (each file counted once).
        evaluated_file_ids: set[str] = set()
        failed_file_ids: set[str] = set()
        skipped_file_ids: set[str] = set()

        # Accumulators keyed by (config_hash, collar_key)
        pooled_counts: dict[tuple[str, str], ConfusionCounts] = defaultdict(ConfusionCounts.zero)
        pooled_files: dict[tuple[str, str], list[str]] = defaultdict(list)
        pooled_unlabelled: dict[tuple[str, str], int] = defaultdict(int)
        pooled_collar_excl: dict[tuple[str, str], int] = defaultdict(int)
        pooled_metrics_list: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        pooled_cond_blocks: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        split_counts: dict[tuple[str, str, str], ConfusionCounts] = defaultdict(
            ConfusionCounts.zero
        )
        split_files: dict[tuple[str, str, str], list[str]] = defaultdict(list)
        container_counts: dict[tuple[str, str, str], ConfusionCounts] = defaultdict(
            ConfusionCounts.zero
        )
        container_files: dict[tuple[str, str, str], list[str]] = defaultdict(list)
        seg_per_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
        errpos_per_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
        bootstrap_blocks: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)

        total_infer_wall = 0.0
        total_audio_duration = 0.0
        engine_meta = [
            {
                "engine": spec.engine,
                "label": spec.label,
                "config": spec.to_config_dict(),
                "config_hash": spec.config_hash,
            }
            for spec in engine_list
        ]

        datasets_seen = sorted({item.dataset for item in item_list})
        dataset_name = datasets_seen[0] if len(datasets_seen) == 1 else "multi"
        splits_seen = sorted({item.split for item in item_list if item.split is not None})

        # Validate items upfront for missing audio / missing annotation.
        runnable_items: list[EvalItem] = []
        for item in item_list:
            if item.audio_path is None:
                diag = Diagnostic(
                    code=SKIPPED_NO_AUDIO,
                    severity="warning",
                    message=f"Item {item.file_id!r} has no audio path; skipped.",
                    context={"dataset": item.dataset, "file_id": item.file_id},
                )
                diagnostics.append(diag)
                skipped_files.append(
                    {
                        "file_id": item.file_id,
                        "code": diag.code,
                        "message": diag.message,
                    }
                )
                skipped_file_ids.add(item.file_id)
                continue
            if not item.audio_path.exists():
                diag = Diagnostic(
                    code=MISSING_AUDIO,
                    severity="error",
                    message=f"Audio file not found: {item.audio_path}",
                    context={"file_id": item.file_id, "audio_path": str(item.audio_path)},
                )
                failed_file_ids.add(item.file_id)
                self._record_failure(
                    diag,
                    diagnostics=diagnostics,
                    failed_files=failed_files,
                    file_id=item.file_id,
                )
                continue
            if isinstance(item.truth, IntervalTruth):
                val = validate_intervals(item.truth.intervals, require_non_overlap=True)
                err_issues = [d for d in val.issues if d.severity == "error"]
                if err_issues:
                    diagnostics.extend(val.issues)
                    diag = Diagnostic(
                        code=INVALID_INTERVALS,
                        severity="error",
                        message=(
                            f"Item {item.file_id!r} has {len(err_issues)} invalid interval(s)."
                        ),
                        context={"file_id": item.file_id, "error_count": len(err_issues)},
                    )
                    failed_file_ids.add(item.file_id)
                    self._record_failure(
                        diag,
                        diagnostics=diagnostics,
                        failed_files=failed_files,
                        file_id=item.file_id,
                    )
                    continue
                if val.issues:
                    diagnostics.extend(val.issues)
                if not item.truth.intervals:
                    diagnostics.append(
                        Diagnostic(
                            code=MISSING_ANNOTATION,
                            severity="warning",
                            message=f"Item {item.file_id!r} has empty annotation intervals.",
                            context={"file_id": item.file_id},
                        )
                    )
            runnable_items.append(item)

        primary_collar_key = _format_collar_key(collar_list[0])
        has_any_condition = False
        has_any_container = False

        for item in runnable_items:
            item_had_success = False
            effective_mode = _midpoint_mode_for_item(item, midpoint_mode)
            container = item.metadata.get("container")
            if container:
                has_any_container = True

            for spec in engine_list:
                chash = spec.config_hash
                try:
                    output = self.infer(item.audio_path, spec)  # type: ignore[arg-type]
                except OSError as exc:
                    diag = Diagnostic(
                        code=UNREADABLE_AUDIO,
                        severity="error",
                        message=f"Failed to read audio {item.audio_path}: {exc}",
                        context={"file_id": item.file_id, "config_hash": chash},
                    )
                    failed_file_ids.add(item.file_id)
                    self._record_failure(
                        diag,
                        diagnostics=diagnostics,
                        failed_files=failed_files,
                        file_id=item.file_id,
                        engine_hash=chash,
                    )
                    continue
                except (ValueError, RuntimeError) as exc:
                    diag = Diagnostic(
                        code=INFERENCE_ERROR,
                        severity="error",
                        message=f"Inference failed for {item.file_id!r}: {exc}",
                        context={"file_id": item.file_id, "config_hash": chash},
                    )
                    failed_file_ids.add(item.file_id)
                    self._record_failure(
                        diag,
                        diagnostics=diagnostics,
                        failed_files=failed_files,
                        file_id=item.file_id,
                        engine_hash=chash,
                    )
                    continue

                total_infer_wall += output.wall_seconds
                duration_s = float(output.duration_s)
                if item.expected_duration_s is not None:
                    diff_s = abs(duration_s - item.expected_duration_s)
                    if diff_s > self.duration_tolerance_s:
                        diag = Diagnostic(
                            code=DURATION_MISMATCH,
                            severity="error",
                            message=(
                                f"Duration mismatch for {item.file_id!r}: "
                                f"audio={duration_s:.3f}s, "
                                f"expected={item.expected_duration_s:.3f}s "
                                f"(diff={diff_s:.3f}s > tol={self.duration_tolerance_s}s)."
                            ),
                            context={
                                "file_id": item.file_id,
                                "audio_duration_s": duration_s,
                                "expected_duration_s": item.expected_duration_s,
                                "tolerance_s": self.duration_tolerance_s,
                            },
                        )
                        failed_file_ids.add(item.file_id)
                        self._record_failure(
                            diag,
                            diagnostics=diagnostics,
                            failed_files=failed_files,
                            file_id=item.file_id,
                            engine_hash=chash,
                        )
                        continue

                preds = np.asarray(output.predictions, dtype=np.bool_)
                hop_s = output.hop_ms / 1000.0
                frame_s = output.frame_ms / 1000.0

                # Align ground truth to frame timeline.
                if isinstance(item.truth, FrameMaskTruth):
                    raw_mask = np.asarray(item.truth.mask)
                    try:
                        n_eval, trim_diag = check_prediction_length(
                            preds.shape[0], raw_mask.shape[0]
                        )
                    except ValueError as exc:
                        diag = Diagnostic(
                            code="PREDICTION_LENGTH_MISMATCH",
                            severity="error",
                            message=str(exc),
                            context={"file_id": item.file_id, "config_hash": chash},
                        )
                        failed_file_ids.add(item.file_id)
                        self._record_failure(
                            diag,
                            diagnostics=diagnostics,
                            failed_files=failed_files,
                            file_id=item.file_id,
                            engine_hash=chash,
                        )
                        continue
                    if trim_diag is not None:
                        diagnostics.append(trim_diag)
                    preds = preds[:n_eval]
                    raw_mask = raw_mask[:n_eval]
                    if raw_mask.dtype == np.bool_:
                        label_ids = raw_mask.astype(np.int16)
                        id_to_label = {0: "NON_SPEECH", 1: "SPEECH"}
                        truth_speech_full = raw_mask
                        labelled_mask = np.ones(n_eval, dtype=np.bool_)
                    else:
                        label_ids = raw_mask.astype(np.int16)
                        id_to_label = {0: "NON_SPEECH", 1: "SPEECH"}
                        labelled_mask = label_ids >= 0
                        truth_speech_full = label_ids == 1
                    midpoints = frame_midpoints(
                        n_eval, hop_s, frame_s, duration_s, mode=effective_mode
                    )
                    transitions = np.empty(0, dtype=np.float64)
                    gt_starts = np.empty(0, dtype=np.float64)
                    gt_ends = np.empty(0, dtype=np.float64)
                else:
                    n_eval = preds.shape[0]
                    midpoints = frame_midpoints(
                        n_eval, hop_s, frame_s, duration_s, mode=effective_mode
                    )
                    unique_labels = sorted({iv.label for iv in item.truth.intervals})
                    # Preserve canonical AVA ordering when applicable.
                    if set(unique_labels).issubset(set(ALL_LABELS_ORDERED)):
                        ordered_labels = [
                            lbl for lbl in ALL_LABELS_ORDERED if lbl in unique_labels
                        ]
                    else:
                        ordered_labels = unique_labels
                    label_to_id = {lbl: idx for idx, lbl in enumerate(ordered_labels)}
                    id_to_label = {idx: lbl for lbl, idx in label_to_id.items()}
                    label_is_speech = {
                        iv.label: iv.is_speech for iv in item.truth.intervals
                    }
                    label_ids = align_labeled_intervals(
                        item.truth.intervals,
                        label_to_id=label_to_id,
                        n_frames=n_eval,
                        hop_s=hop_s,
                        frame_s=frame_s,
                        duration_s=duration_s,
                        mode=effective_mode,
                    )
                    labelled_mask = label_ids >= 0
                    speech_ids = [
                        lid for lid, lbl in id_to_label.items() if label_is_speech[lbl]
                    ]
                    truth_speech_full = np.isin(label_ids, speech_ids) if speech_ids else np.zeros(
                        n_eval, dtype=np.bool_
                    )
                    transitions = binary_transitions(item.truth.intervals)
                    gt_starts, gt_ends = merge_binary_segments(item.truth.intervals)

                unlabelled_frames = int(np.count_nonzero(~labelled_mask))
                labelled_frames = int(np.count_nonzero(labelled_mask))
                if unlabelled_frames > 0:
                    diagnostics.append(
                        Diagnostic(
                            code=UNLABELLED_FRAMES_PRESENT,
                            severity="info",
                            message=(
                                f"{unlabelled_frames} unlabelled frame(s) excluded for "
                                f"{item.file_id!r} (config {spec.short_hash})."
                            ),
                            context={
                                "file_id": item.file_id,
                                "unlabelled_frames": unlabelled_frames,
                                "total_frames": n_eval,
                            },
                        )
                    )

                if not item_had_success:
                    total_audio_duration += duration_s
                    item_had_success = True
                    evaluated_file_ids.add(item.file_id)

                for collar_s in collar_list:
                    ckey = _format_collar_key(collar_s)
                    c_mask = collar_mask(midpoints, transitions, collar_s)
                    active_mask = labelled_mask & (~c_mask)
                    collar_excl = int(np.count_nonzero(labelled_mask & c_mask))

                    active_truth = truth_speech_full[active_mask]
                    active_preds = preds[active_mask]
                    counts = ConfusionCounts.from_arrays(active_truth, active_preds)

                    if counts.total != labelled_frames - collar_excl:
                        raise AssertionError(
                            f"Frame accounting invariant violated for {item.file_id!r}: "
                            f"{counts.total} != {labelled_frames - collar_excl}"
                        )

                    metrics = counts.to_metrics()
                    m_dict = metrics.to_dict()
                    cond_block = _build_condition_block(
                        label_ids,
                        id_to_label,
                        preds,
                        active_mask,
                        hop_s,
                        counts,
                    )
                    if cond_block is not None:
                        has_any_condition = True
                        pooled_cond_blocks[(chash, ckey)].append(cond_block)

                    pooled_counts[(chash, ckey)] = pooled_counts[(chash, ckey)] + counts
                    pooled_files[(chash, ckey)].append(item.file_id)
                    pooled_unlabelled[(chash, ckey)] += unlabelled_frames
                    pooled_collar_excl[(chash, ckey)] += collar_excl
                    pooled_metrics_list[(chash, ckey)].append(m_dict)

                    if item.split is not None:
                        split_counts[(chash, ckey, item.split)] = (
                            split_counts[(chash, ckey, item.split)] + counts
                        )
                        split_files[(chash, ckey, item.split)].append(item.file_id)

                    if container:
                        container_counts[(chash, ckey, container)] = (
                            container_counts[(chash, ckey, container)] + counts
                        )
                        container_files[(chash, ckey, container)].append(item.file_id)

                    seg_result: dict[str, Any] | None = None
                    errpos_result: dict[str, Any] | None = None
                    if collar_s == collar_list[0]:
                        if segment_metrics and isinstance(item.truth, IntervalTruth):
                            p_starts, p_ends = extract_segments_from_mask(
                                preds, hop_s, frame_s, duration_s
                            )
                            raw_seg = compute_segment_metrics(gt_starts, gt_ends, p_starts, p_ends)
                            seg_per_file[chash].append(raw_seg)
                            seg_result = strip_raw_segment_fields(raw_seg)
                        if error_position:
                            errpos_result = error_position_counts(
                                midpoints[active_mask],
                                active_truth,
                                active_preds,
                                transitions,
                            )
                            errpos_per_file[chash].append(errpos_result)
                        if bootstrap is not None:
                            bootstrap_blocks[chash].extend(
                                counts_by_block(
                                    midpoints[active_mask],
                                    active_truth,
                                    active_preds,
                                    block_duration_s=DEFAULT_BLOCK_DURATION_S,
                                )
                            )

                    record: dict[str, Any] = {
                        "dataset": item.dataset,
                        "file_id": item.file_id,
                        "split": item.split,
                        "container": container,
                        "engine": spec.engine,
                        "config_label": spec.label,
                        "config_hash": chash,
                        "collar_s": collar_s,
                        "midpoint_mode": effective_mode,
                        "audio_duration_s": duration_s,
                        "frame_count": n_eval,
                        "gt_speech_frames": int(np.count_nonzero(active_truth)),
                        "predicted_speech_frames": int(np.count_nonzero(active_preds)),
                        "labelled_frames": labelled_frames,
                        "unlabelled_frames": unlabelled_frames,
                        "labelled_coverage_ratio": (
                            labelled_frames / n_eval if n_eval else None
                        ),
                        "collar_excluded_frames": collar_excl,
                        "metrics": m_dict,
                        "per_condition": cond_block,
                        "segment_metrics": seg_result,
                        "error_position": errpos_result,
                    }
                    if self.keep_masks:
                        record["_masks"] = {
                            "truth": active_truth.copy(),
                            "predictions": active_preds.copy(),
                        }
                    per_file_records.append(record)

        # Build pooled summary dicts.
        pooled: dict[str, Any] = {}
        per_condition_pooled: dict[str, Any] = {}
        op_point_inputs: list[dict[str, Any]] = []

        for spec in engine_list:
            chash = spec.config_hash
            pooled[chash] = {}
            per_condition_pooled[chash] = {}
            for collar_s in collar_list:
                ckey = _format_collar_key(collar_s)
                c = pooled_counts[(chash, ckey)]
                m = metrics_from_counts(c.tp, c.fp, c.fn, c.tn).to_dict()
                pooled[chash][ckey] = {
                    "engine": spec.engine,
                    "config_label": spec.label,
                    "config_hash": chash,
                    "collar_s": collar_s,
                    "contributing_files": list(pooled_files[(chash, ckey)]),
                    "frames_evaluated": c.total,
                    "unlabelled_frames": pooled_unlabelled[(chash, ckey)],
                    "collar_excluded_frames": pooled_collar_excl[(chash, ckey)],
                    "metrics": m,
                    "macro_average": macro_average(pooled_metrics_list[(chash, ckey)]),
                }
                if pooled_cond_blocks[(chash, ckey)]:
                    per_condition_pooled[chash][ckey] = _pool_condition_blocks(
                        pooled_cond_blocks[(chash, ckey)]
                    )
                if collar_s == collar_list[0]:
                    op_point_inputs.append(
                        {
                            "config_hash": chash,
                            "engine": spec.engine,
                            "metrics": m,
                        }
                    )

        per_split: dict[str, Any] = {}
        for (chash, ckey, split_name), c in sorted(split_counts.items()):
            per_split.setdefault(chash, {}).setdefault(ckey, {})[split_name] = {
                "contributing_files": list(split_files[(chash, ckey, split_name)]),
                "metrics": metrics_from_counts(c.tp, c.fp, c.fn, c.tn).to_dict(),
            }

        per_container: dict[str, Any] | None = None
        if has_any_container:
            per_container = {}
            for (chash, ckey, cont_name), c in sorted(container_counts.items()):
                per_container.setdefault(chash, {}).setdefault(ckey, {})[cont_name] = {
                    "contributing_files": list(container_files[(chash, ckey, cont_name)]),
                    "metrics": metrics_from_counts(c.tp, c.fp, c.fn, c.tn).to_dict(),
                }

        seg_summary: dict[str, Any] | None = None
        if segment_metrics:
            seg_summary = {
                spec.config_hash: pool_segment_metrics(seg_per_file[spec.config_hash])
                for spec in engine_list
            }

        errpos_summary: dict[str, Any] | None = None
        if error_position:
            errpos_summary = {
                spec.config_hash: pool_error_positions(errpos_per_file[spec.config_hash])
                for spec in engine_list
            }

        operating_points = (
            compute_operating_points(op_point_inputs) if len(engine_list) >= 1 else None
        )

        confidence_intervals: dict[str, Any] | None = None
        if bootstrap is not None:
            confidence_intervals = {
                spec.config_hash: block_bootstrap_ci(
                    bootstrap_blocks[spec.config_hash],
                    n_resamples=bootstrap,
                    seed=bootstrap_seed,
                    block_duration_s=DEFAULT_BLOCK_DURATION_S,
                )
                for spec in engine_list
            }

        total_wall = time.perf_counter() - t_run_start
        runtime = {
            "total_wall_seconds": total_wall,
            "inference_wall_seconds": total_infer_wall,
            "audio_duration_seconds": total_audio_duration,
            "real_time_factor": (
                total_infer_wall / total_audio_duration if total_audio_duration > 0.0 else None
            ),
            "primary_collar_key": primary_collar_key,
        }

        protocol = {
            "purpose": purpose,
            "splits": splits_seen,
            "collars": list(collar_list),
            "midpoint_mode": midpoint_mode or "dataset_default",
            "duration_tolerance_s": self.duration_tolerance_s,
            "strict": self.strict,
            "files_evaluated": len(evaluated_file_ids),
            "files_failed": len(failed_file_ids),
            "files_skipped": len(skipped_file_ids),
            "failed_files": failed_files,
            "skipped_files": skipped_files,
        }

        return EvaluationRun(
            dataset=dataset_name,
            protocol=protocol,
            engines=engine_meta,
            per_file=per_file_records,
            pooled=pooled,
            per_split=per_split,
            per_condition=per_condition_pooled if has_any_condition else None,
            per_container=per_container,
            segment_metrics=seg_summary,
            error_position=errpos_summary,
            operating_points=operating_points,
            confidence_intervals=confidence_intervals,
            diagnostics=diagnostics,
            runtime=runtime,
            files_evaluated=len(evaluated_file_ids),
            files_failed=len(failed_file_ids),
            files_skipped=len(skipped_file_ids),
            failed_files=failed_files,
            skipped_files=skipped_files,
            provenance=provenance,
        )
