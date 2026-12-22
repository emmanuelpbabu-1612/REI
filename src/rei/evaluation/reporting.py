"""Strict JSON, CSV, and terminal reporting with atomic non-overwriting writes."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rei.evaluation.datasets.ava_speech import POSITIVE_LABELS
from rei.evaluation.evaluator import EvaluationRun

REPORT_SCHEMA_VERSION = "rei.eval.report/1"

REPORT_TOP_LEVEL_KEYS: tuple[str, ...] = (
    "schema_version",
    "provenance",
    "dataset",
    "protocol",
    "engines",
    "per_file",
    "pooled",
    "per_split",
    "per_condition",
    "per_container",
    "segment_metrics",
    "error_position",
    "operating_points",
    "confidence_intervals",
    "diagnostics",
    "runtime",
)


class ReportExistsError(FileExistsError):
    """Raised when refusing to overwrite an existing report file."""


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert ``NaN`` and ``+-inf`` floats into ``None``."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    return obj


def dumps_strict_json(obj: Any) -> str:
    """Dump JSON with ``allow_nan=False`` after sanitizing non-finite floats."""
    cleaned = sanitize_for_json(obj)
    return json.dumps(cleaned, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def build_report(run: EvaluationRun) -> dict[str, Any]:
    """Convert an ``EvaluationRun`` into the canonical ``rei.eval.report/1`` schema."""
    per_file_clean = [
        {k: v for k, v in rec.items() if k != "_masks"}
        for rec in run.per_file
    ]
    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "provenance": run.provenance,
        "dataset": run.dataset,
        "protocol": run.protocol,
        "engines": run.engines,
        "per_file": per_file_clean,
        "pooled": run.pooled,
        "per_split": run.per_split,
        "per_condition": run.per_condition,
        "per_container": run.per_container,
        "segment_metrics": run.segment_metrics,
        "error_position": run.error_position,
        "operating_points": run.operating_points,
        "confidence_intervals": run.confidence_intervals,
        "diagnostics": [d.to_dict() for d in run.diagnostics],
        "runtime": run.runtime,
    }
    return sanitize_for_json(report)


def report_fingerprint(report: dict[str, Any]) -> str:
    """Hash the deterministic content of a report.

    Excludes ``provenance.timestamp_utc``, ``provenance.argv``, and ``runtime``.
    """
    payload = copy.deepcopy(report)
    prov = payload.get("provenance")
    if isinstance(prov, dict):
        prov.pop("timestamp_utc", None)
        prov.pop("argv", None)
    payload.pop("runtime", None)
    canonical = json.dumps(
        sanitize_for_json(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def default_report_path(
    output_dir: Path,
    dataset: str,
    config_hash: str,
) -> Path:
    """Build a collision-resistant default report path with UTC timestamp and hash."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path(output_dir) / f"{dataset}_{stamp}_{config_hash[:12]}.json"


def write_report_atomic(
    path: Path,
    report: dict[str, Any],
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically write strict JSON report; refuses to overwrite by default."""
    target = Path(path)
    if target.exists() and not overwrite:
        raise ReportExistsError(
            f"Report already exists at {target}. Pass --overwrite to replace it."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    text = dumps_strict_json(report)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp_path.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp_path, target)
    return target


CSV_COLUMNS: tuple[str, ...] = (
    "dataset",
    "file_id",
    "split",
    "container",
    "engine",
    "config_label",
    "config_hash",
    "collar_s",
    "frame_count",
    "labelled_frames",
    "unlabelled_frames",
    "collar_excluded_frames",
    "tp",
    "fp",
    "fn",
    "tn",
    "precision",
    "recall",
    "f1",
    "fpr",
    "fnr",
    "specificity",
    "accuracy",
    "balanced_accuracy",
    "hter",
    "mcc",
)


def write_csv(
    path: Path,
    report: dict[str, Any],
    *,
    overwrite: bool = False,
) -> Path:
    """Write one CSV row per (file, engine, config, collar) atomically."""
    target = Path(path)
    if target.exists() and not overwrite:
        raise ReportExistsError(
            f"CSV report already exists at {target}. Pass --overwrite to replace it."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for rec in report["per_file"]:
            m = rec["metrics"]
            row = {
                "dataset": rec["dataset"],
                "file_id": rec["file_id"],
                "split": rec["split"] or "",
                "container": rec["container"] or "",
                "engine": rec["engine"],
                "config_label": rec["config_label"],
                "config_hash": rec["config_hash"],
                "collar_s": rec["collar_s"],
                "frame_count": rec["frame_count"],
                "labelled_frames": rec["labelled_frames"],
                "unlabelled_frames": rec["unlabelled_frames"],
                "collar_excluded_frames": rec["collar_excluded_frames"],
                "tp": m["tp"],
                "fp": m["fp"],
                "fn": m["fn"],
                "tn": m["tn"],
                "precision": "" if m["precision"] is None else m["precision"],
                "recall": "" if m["recall"] is None else m["recall"],
                "f1": "" if m["f1"] is None else m["f1"],
                "fpr": "" if m["fpr"] is None else m["fpr"],
                "fnr": "" if m["fnr"] is None else m["fnr"],
                "specificity": "" if m["specificity"] is None else m["specificity"],
                "accuracy": "" if m["accuracy"] is None else m["accuracy"],
                "balanced_accuracy": (
                    "" if m["balanced_accuracy"] is None else m["balanced_accuracy"]
                ),
                "hter": "" if m["hter"] is None else m["hter"],
                "mcc": "" if m["mcc"] is None else m["mcc"],
            }
            writer.writerow(row)
    os.replace(tmp_path, target)
    return target


def _fmt(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def format_terminal_report(report: dict[str, Any]) -> str:
    """Render an aligned human-readable summary table for an evaluation report."""
    proto = report["protocol"]
    lines: list[str] = [
        (
            f"PROTOCOL: purpose={proto['purpose']} | dataset={report['dataset']} | "
            f"evaluated={proto['files_evaluated']} failed={proto['files_failed']} "
            f"skipped={proto['files_skipped']}"
        ),
    ]
    if proto["failed_files"]:
        failed_ids = ", ".join(f["file_id"] for f in proto["failed_files"])
        lines.append(f"FAILED FILES: {failed_ids}")
    if proto["skipped_files"]:
        skipped_ids = ", ".join(f["file_id"] for f in proto["skipped_files"])
        lines.append(f"SKIPPED FILES: {skipped_ids}")

    has_cond = bool(report.get("per_condition"))
    lines.append("")
    lines.append("POOLED RESULTS")
    lines.append("-" * 105)
    header = (
        f"{'Engine':<9} {'Config':<14} {'Collar':>6} "
        f"{'Precision':>9} {'Recall':>8} {'F1':>8} {'FPR':>8} "
        f"{'Acc':>8} {'Frames':>8}"
    )
    if has_cond:
        header += f" {'CleanR':>7} {'NoiseR':>7} {'MusicR':>7} {'NsFPR':>7} {'Cov%':>6}"
    lines.append(header)

    for eng in report["engines"]:
        chash = eng["config_hash"]
        pooled_by_collar = report["pooled"].get(chash, {})
        for ckey, entry in pooled_by_collar.items():
            m = entry["metrics"]
            total_possible = entry["frames_evaluated"] + entry["unlabelled_frames"] + entry["collar_excluded_frames"]
            cov = (
                (entry["frames_evaluated"] + entry["collar_excluded_frames"]) / total_possible
                if total_possible > 0
                else None
            )
            row = (
                f"{eng['engine']:<9} {eng['label']:<14} {entry['collar_s']:>6.2f} "
                f"{_fmt(m['precision']):>9} {_fmt(m['recall']):>8} {_fmt(m['f1']):>8} "
                f"{_fmt(m['fpr']):>8} {_fmt(m['accuracy']):>8} {entry['frames_evaluated']:>8}"
            )
            if has_cond:
                cond = report["per_condition"].get(chash, {}).get(ckey)
                if cond:
                    row += (
                        f" {_fmt(cond[POSITIVE_LABELS[0]]['recall']):>7}"
                        f" {_fmt(cond[POSITIVE_LABELS[1]]['recall']):>7}"
                        f" {_fmt(cond[POSITIVE_LABELS[2]]['recall']):>7}"
                        f" {_fmt(cond['NO_SPEECH']['fpr']):>7}"
                        f" {'—' if cov is None else f'{cov * 100:.1f}':>6}"
                    )
                else:
                    row += f" {'—':>7} {'—':>7} {'—':>7} {'—':>7} {'—':>6}"
            lines.append(row)

    return "\n".join(lines)
