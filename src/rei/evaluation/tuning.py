"""Pre-registered tuning protocol, LOVO CV, robustness filter, and config freezing."""

from __future__ import annotations

import itertools
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rei.evaluation.evaluator import EngineSpec
from rei.evaluation.metrics import ConfusionCounts, metrics_from_counts
from rei.evaluation.provenance import canonical_json, sha256_file

DEFAULT_ROBUSTNESS_DELTA_MCC = 0.03


def load_tuning_protocol(path: Path) -> tuple[dict[str, Any], str]:
    """Load a tuning protocol JSON file and return ``(protocol_dict, sha256)``."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("split") != "development":
        raise ValueError(
            f"Tuning protocol must target split='development', got {data.get('split')!r}."
        )
    if data.get("purpose") != "tuning":
        raise ValueError(
            f"Tuning protocol must have purpose='tuning', got {data.get('purpose')!r}."
        )
    return data, sha256_file(p)


def protocol_content_hash(protocol: Mapping[str, Any]) -> str:
    """Compute SHA-256 over canonical JSON representation of a protocol dict."""
    import hashlib

    return hashlib.sha256(canonical_json(dict(protocol)).encode("utf-8")).hexdigest()


def expand_protocol_grid(protocol: Mapping[str, Any], engine: str | None = None) -> list[EngineSpec]:
    """Expand the Cartesian parameter grid defined in ``protocol['grids']``."""
    grids = protocol.get("grids", {})
    engines = [engine] if engine is not None else list(grids.keys())
    specs: list[EngineSpec] = []
    for eng in engines:
        if eng not in grids:
            raise ValueError(f"Engine {eng!r} not found in protocol grids.")
        axes: Mapping[str, Sequence[Any]] = grids[eng]
        keys = list(axes.keys())
        for values in itertools.product(*(axes[k] for k in keys)):
            kwargs = dict(zip(keys, values))
            specs.append(EngineSpec(engine=eng, **kwargs))
    return specs


def _score_key(metrics: Mapping[str, Any]) -> tuple[float, float, float]:
    """Primary objective: MCC, tie-break F1, then lower FPR."""
    mcc = -2.0 if metrics["mcc"] is None else float(metrics["mcc"])
    f1 = -1.0 if metrics["f1"] is None else float(metrics["f1"])
    neg_fpr = -1.0 if metrics["fpr"] is None else -float(metrics["fpr"])
    return (mcc, f1, neg_fpr)


def select_and_lovo(
    per_file_records: Sequence[Mapping[str, Any]],
    specs: Sequence[EngineSpec],
    *,
    collar_s: float = 0.0,
    robustness_delta_mcc: float = DEFAULT_ROBUSTNESS_DELTA_MCC,
) -> dict[str, Any]:
    """Run Leave-One-Video-Out CV and robustness-filtered selection per engine."""
    ckey = f"{float(collar_s):.6g}"
    recs_by_hash: dict[str, dict[str, Mapping[str, Any]]] = {}
    all_vids: set[str] = set()
    for rec in per_file_records:
        if f"{float(rec['collar_s']):.6g}" != ckey:
            continue
        recs_by_hash.setdefault(rec["config_hash"], {})[rec["file_id"]] = rec
        all_vids.add(rec["file_id"])

    sorted_vids = sorted(all_vids)
    spec_by_hash = {s.config_hash: s for s in specs}
    engines = sorted({s.engine for s in specs})
    output: dict[str, Any] = {}

    for eng in engines:
        eng_hashes = [s.config_hash for s in specs if s.engine == eng and s.config_hash in recs_by_hash]
        if not eng_hashes:
            continue

        # In-sample pooled and worst-video MCC per config.
        candidates: list[dict[str, Any]] = []
        for chash in eng_hashes:
            vid_recs = recs_by_hash[chash]
            counts = ConfusionCounts.zero()
            vid_mccs: dict[str, float | None] = {}
            for vid, rec in vid_recs.items():
                m = rec["metrics"]
                counts = counts + ConfusionCounts(m["tp"], m["fp"], m["fn"], m["tn"])
                vid_mccs[vid] = m["mcc"]
            pooled_m = metrics_from_counts(counts.tp, counts.fp, counts.fn, counts.tn).to_dict()
            defined_mccs = [v for v in vid_mccs.values() if v is not None]
            worst_mcc = min(defined_mccs) if defined_mccs else None
            candidates.append(
                {
                    "config_hash": chash,
                    "config": spec_by_hash[chash].to_config_dict(),
                    "pooled_metrics": pooled_m,
                    "worst_video_mcc": worst_mcc,
                    "per_video_mcc": vid_mccs,
                }
            )

        best_worst_mcc = max(
            (c["worst_video_mcc"] for c in candidates if c["worst_video_mcc"] is not None),
            default=None,
        )
        if best_worst_mcc is None:
            eligible = list(candidates)
        else:
            eligible = [
                c
                for c in candidates
                if c["worst_video_mcc"] is not None
                and c["worst_video_mcc"] >= best_worst_mcc - robustness_delta_mcc - 1e-12
            ]
        chosen = max(eligible, key=lambda c: _score_key(c["pooled_metrics"]))
        in_sample_best = max(candidates, key=lambda c: _score_key(c["pooled_metrics"]))

        # Leave-One-Video-Out CV
        lovo_folds: list[dict[str, Any]] = []
        winner_counts: Counter[str] = Counter()
        oof_mccs: list[float] = []
        oof_f1s: list[float] = []

        for held_vid in sorted_vids:
            train_vids = [v for v in sorted_vids if v != held_vid]
            best_fold_hash = None
            best_fold_key = None
            for chash in eng_hashes:
                counts = ConfusionCounts.zero()
                for tv in train_vids:
                    if tv not in recs_by_hash[chash]:
                        continue
                    m = recs_by_hash[chash][tv]["metrics"]
                    counts = counts + ConfusionCounts(m["tp"], m["fp"], m["fn"], m["tn"])
                fold_m = metrics_from_counts(counts.tp, counts.fp, counts.fn, counts.tn).to_dict()
                key = _score_key(fold_m)
                if best_fold_key is None or key > best_fold_key:
                    best_fold_key = key
                    best_fold_hash = chash

            assert best_fold_hash is not None
            winner_counts[best_fold_hash] += 1
            raw_oof = recs_by_hash[best_fold_hash][held_vid]["metrics"]
            oof_m = metrics_from_counts(
                raw_oof["tp"], raw_oof["fp"], raw_oof["fn"], raw_oof["tn"]
            ).to_dict()
            if oof_m["mcc"] is not None:
                oof_mccs.append(float(oof_m["mcc"]))
            if oof_m["f1"] is not None:
                oof_f1s.append(float(oof_m["f1"]))
            lovo_folds.append(
                {
                    "left_out_video": held_vid,
                    "selected_config_hash": best_fold_hash,
                    "selected_config": spec_by_hash[best_fold_hash].to_config_dict(),
                    "oof_mcc": oof_m["mcc"],
                    "oof_f1": oof_m["f1"],
                    "oof_fpr": oof_m["fpr"],
                    "oof_recall": oof_m["recall"],
                }
            )

        oof_mean_mcc = sum(oof_mccs) / len(oof_mccs) if oof_mccs else None
        oof_mean_f1 = sum(oof_f1s) / len(oof_f1s) if oof_f1s else None
        in_mcc = in_sample_best["pooled_metrics"]["mcc"]
        in_f1 = in_sample_best["pooled_metrics"]["f1"]

        output[eng] = {
            "chosen": chosen,
            "in_sample_best": in_sample_best,
            "best_worst_video_mcc": best_worst_mcc,
            "robustness_delta_mcc": robustness_delta_mcc,
            "eligible_count": len(eligible),
            "total_candidates": len(candidates),
            "lovo_folds": lovo_folds,
            "selection_stability": dict(winner_counts.most_common()),
            "oof_mean_mcc": oof_mean_mcc,
            "oof_mean_f1": oof_mean_f1,
            "generalization_gap_mcc": (
                in_mcc - oof_mean_mcc if in_mcc is not None and oof_mean_mcc is not None else None
            ),
            "generalization_gap_f1": (
                in_f1 - oof_mean_f1 if in_f1 is not None and oof_mean_f1 is not None else None
            ),
            "leaderboard": sorted(
                candidates, key=lambda c: _score_key(c["pooled_metrics"]), reverse=True
            ),
        }
    return output


def save_frozen_configs(
    path: Path,
    *,
    protocol_id: str,
    protocol_sha256: str,
    selection: Mapping[str, Any],
    confidence_intervals: Mapping[str, Any] | None = None,
) -> Path:
    """Persist frozen candidate configurations for the gated held-out evaluation."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    engines_payload: dict[str, Any] = {}
    for eng, info in selection.items():
        chosen = info["chosen"]
        chash = chosen["config_hash"]
        engines_payload[eng] = {
            "config_hash": chash,
            "config": chosen["config"],
            "dev_pooled_metrics": chosen["pooled_metrics"],
            "dev_worst_video_mcc": chosen["worst_video_mcc"],
            "dev_oof_mean_mcc": info["oof_mean_mcc"],
            "dev_oof_mean_f1": info["oof_mean_f1"],
            "dev_ci": (confidence_intervals or {}).get(chash),
        }
    payload = {
        "schema_version": "rei.frozen_configs/1",
        "frozen_utc": datetime.now(UTC).isoformat(),
        "protocol_id": protocol_id,
        "protocol_sha256": protocol_sha256,
        "engines": engines_payload,
    }
    target.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return target


def load_frozen_configs(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
