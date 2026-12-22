"""Deterministic AVA-Speech manifest generator and drift checker."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rei.evaluation.datasets.ava_speech import (
    ALL_LABELS_ORDERED,
    AVA_WINDOW_END,
    AVA_WINDOW_START,
    KNOWN_ISSUES,
    POSITIVE_LABELS,
    AVAParseResult,
    AVAVideo,
    KnownIssueKey,
    check_known_issues,
)
from rei.evaluation.intervals import binary_transitions

MANIFEST_SCHEMA_VERSION = "rei.ava_manifest/1"
MANIFEST_GENERATOR_VERSION = 1
DEFAULT_SUBSET_CONFIG_PATH = Path("configs/ava_speech_subset.json")
DEFAULT_LABELS_CSV = Path("data/metadata/ava_speech_labels_v1.csv")
DEFAULT_FILE_NAMES_TXT = Path("data/metadata/ava_speech_file_names_v1.txt")
DEFAULT_MANIFEST_PATH = Path("data/metadata/ava_speech_manifest.json")


def _round_float(value: float, digits: int = 6) -> float:
    """Single documented float-rounding helper for deterministic manifest JSON."""
    return round(float(value), digits)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class SubsetEntry:
    video_id: str
    filename: str
    split: str


@dataclass(frozen=True)
class SubsetConfig:
    path: Path
    sha256: str
    source_base_url: str | None
    development: tuple[SubsetEntry, ...]
    held_out: tuple[SubsetEntry, ...]


def load_subset_config(path: Path = DEFAULT_SUBSET_CONFIG_PATH) -> SubsetConfig:
    """Load and validate the committed JSON subset configuration."""
    path = Path(path)
    raw_bytes = path.read_bytes()
    data = json.loads(raw_bytes.decode("utf-8"))

    splits = data.get("splits")
    if not isinstance(splits, dict) or "development" not in splits or "held_out" not in splits:
        raise ValueError("Subset config must define 'splits.development' and 'splits.held_out'.")

    def _parse_split(name: str) -> tuple[SubsetEntry, ...]:
        entries = []
        for item in splits[name]:
            vid = item["video_id"]
            fn = item["filename"]
            if Path(fn).stem != vid:
                raise ValueError(
                    f"Filename {fn!r} does not match video_id {vid!r} in split {name!r}."
                )
            entries.append(SubsetEntry(video_id=vid, filename=fn, split=name))
        return tuple(entries)

    dev = _parse_split("development")
    held = _parse_split("held_out")

    dev_ids = {e.video_id for e in dev}
    held_ids = {e.video_id for e in held}
    if dev_ids & held_ids:
        raise ValueError(f"Overlapping IDs between splits: {sorted(dev_ids & held_ids)}")

    return SubsetConfig(
        path=path,
        sha256=_sha256_bytes(raw_bytes),
        source_base_url=data.get("source_base_url"),
        development=dev,
        held_out=held,
    )


def _video_manifest_entry(
    video: AVAVideo,
    entry: SubsetEntry,
    source_base_url: str | None,
    *,
    annotated_start: float = AVA_WINDOW_START,
    annotated_end: float = AVA_WINDOW_END,
) -> dict[str, Any]:
    cond_secs: dict[str, float] = {label: 0.0 for label in ALL_LABELS_ORDERED}
    cond_cnts: dict[str, int] = {label: 0 for label in ALL_LABELS_ORDERED}

    for ann in video.annotations:
        cond_secs[ann.label] += ann.end - ann.start
        cond_cnts[ann.label] += 1

    speech_s = sum(cond_secs[label] for label in POSITIVE_LABELS)
    non_speech_s = cond_secs["NO_SPEECH"]
    total_s = speech_s + non_speech_s
    window_s = annotated_end - annotated_start

    labeled_intervals = tuple(ann.to_labeled_interval() for ann in video.annotations)
    n_transitions = int(binary_transitions(labeled_intervals).shape[0])

    container = Path(entry.filename).suffix.lstrip(".")
    source_url = (
        f"{source_base_url.rstrip('/')}/{entry.filename}"
        if source_base_url
        else None
    )

    return {
        "video_id": entry.video_id,
        "filename": entry.filename,
        "container": container,
        "source_url": source_url,
        "split": entry.split,
        "absolute_start": _round_float(annotated_start),
        "absolute_end": _round_float(annotated_end),
        "expected_relative_start": 0.0,
        "expected_relative_end": _round_float(window_s),
        "annotation_count_total": len(video.annotations) + video.invalid_count,
        "annotation_count_valid": len(video.annotations),
        "annotation_count_invalid": video.invalid_count,
        "speech_seconds": _round_float(speech_s),
        "non_speech_seconds": _round_float(non_speech_s),
        "speech_ratio": _round_float(speech_s / total_s) if total_s > 0.0 else None,
        "condition_seconds": {k: _round_float(v) for k, v in cond_secs.items()},
        "condition_interval_counts": cond_cnts,
        "transition_count": n_transitions,
        "labelled_coverage_ratio": (
            _round_float(total_s / window_s) if window_s > 0.0 else None
        ),
    }


def verify_subset_invariants(
    config: SubsetConfig,
    parse_result: AVAParseResult,
    *,
    enforce_fixed_eight: bool = True,
) -> list[str]:
    """Check subset invariants; returns list of discrepancy strings (empty = OK)."""
    discrepancies: list[str] = []
    dev_ids = [e.video_id for e in config.development]
    held_ids = [e.video_id for e in config.held_out]

    if set(dev_ids) & set(held_ids):
        discrepancies.append("Development and held-out splits overlap.")
    if len(set(dev_ids)) != len(dev_ids):
        discrepancies.append("Duplicate video IDs inside development split.")
    if len(set(held_ids)) != len(held_ids):
        discrepancies.append("Duplicate video IDs inside held-out split.")

    if enforce_fixed_eight and (len(dev_ids) != 4 or len(held_ids) != 4):
        discrepancies.append(
            f"Expected 4 development + 4 held-out videos, got "
            f"{len(dev_ids)} + {len(held_ids)}."
        )

    for entry in (*config.development, *config.held_out):
        if entry.video_id not in parse_result.videos:
            discrepancies.append(f"Video {entry.video_id!r} missing from labels CSV.")
            continue
        if entry.video_id not in parse_result.file_names:
            discrepancies.append(f"Video {entry.video_id!r} missing from file names list.")
        elif parse_result.file_names[entry.video_id] != entry.filename:
            discrepancies.append(
                f"Filename mismatch for {entry.video_id!r}: config={entry.filename!r}, "
                f"file_names={parse_result.file_names[entry.video_id]!r}."
            )
        vid = parse_result.videos[entry.video_id]
        present = {ann.label for ann in vid.annotations}
        for pos_label in POSITIVE_LABELS:
            if pos_label not in present:
                discrepancies.append(
                    f"Video {entry.video_id!r} is missing positive condition {pos_label!r}."
                )

    return discrepancies


def build_ava_manifest(
    parse_result: AVAParseResult,
    subset_config: SubsetConfig,
    *,
    labels_csv_path: str = str(DEFAULT_LABELS_CSV),
    file_names_txt_path: str = str(DEFAULT_FILE_NAMES_TXT),
    known_issues: frozenset[KnownIssueKey] = KNOWN_ISSUES,
    enforce_fixed_eight: bool = True,
) -> dict[str, Any]:
    """Build deterministic AVA-Speech manifest dictionary."""
    invariants = verify_subset_invariants(
        subset_config,
        parse_result,
        enforce_fixed_eight=enforce_fixed_eight,
    )
    if invariants:
        raise ValueError("Subset invariants failed: " + "; ".join(invariants))

    dev_entries = [
        _video_manifest_entry(
            parse_result.videos[e.video_id],
            e,
            subset_config.source_base_url,
        )
        for e in subset_config.development
    ]
    held_entries = [
        _video_manifest_entry(
            parse_result.videos[e.video_id],
            e,
            subset_config.source_base_url,
        )
        for e in subset_config.held_out
    ]

    issue_counts = Counter(issue.code for issue in parse_result.issues)
    tripwire = check_known_issues(parse_result.issues, known_issues=known_issues)

    subset_ids = {
        e.video_id for e in (*subset_config.development, *subset_config.held_out)
    }
    subset_valid = sum(
        e["annotation_count_valid"] for e in (*dev_entries, *held_entries)
    )
    subset_invalid = sum(
        e["annotation_count_invalid"] for e in (*dev_entries, *held_entries)
    )
    subset_speech_s = sum(e["speech_seconds"] for e in (*dev_entries, *held_entries))
    subset_non_speech_s = sum(
        e["non_speech_seconds"] for e in (*dev_entries, *held_entries)
    )
    subset_total_s = subset_speech_s + subset_non_speech_s
    subset_issues = [i for i in parse_result.issues if i.video_id in subset_ids]

    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "dataset": "AVA-Speech",
        "version": "v1.0",
        "generator": {
            "name": "rei.evaluation.datasets.ava_manifest",
            "version": MANIFEST_GENERATOR_VERSION,
        },
        "source_metadata": {
            "labels_csv": {
                "path": labels_csv_path,
                "md5": parse_result.source_hashes["labels_csv"]["md5"],
                "sha256": parse_result.source_hashes["labels_csv"]["sha256"],
                "rows": parse_result.total_rows,
                "valid_rows": parse_result.valid_rows,
                "invalid_rows": parse_result.invalid_rows,
                "blank_lines": parse_result.blank_lines,
            },
            "file_names_txt": {
                "path": file_names_txt_path,
                "md5": parse_result.source_hashes["file_names_txt"]["md5"],
                "sha256": parse_result.source_hashes["file_names_txt"]["sha256"],
                "count": len(parse_result.file_names),
                "blank_lines": parse_result.file_names_blank_lines,
            },
        },
        "subset_config": {
            "path": str(subset_config.path),
            "sha256": subset_config.sha256,
        },
        "timestamp_convention": "absolute_source_video_seconds",
        "annotated_start_seconds": AVA_WINDOW_START,
        "annotated_end_seconds": AVA_WINDOW_END,
        "extraction_plan": {
            "status": "not_executed",
            "seek_seconds": AVA_WINDOW_START,
            "duration_seconds": AVA_WINDOW_END - AVA_WINDOW_START,
            "sample_rate": 16000,
            "channels": 1,
            "codec": "pcm_s16le",
        },
        "development": dev_entries,
        "held_out": held_entries,
        "validation_summary": {
            "dataset": {
                "video_count": len(parse_result.videos),
                "file_names_count": len(parse_result.file_names),
                "total_rows": parse_result.total_rows,
                "valid_rows": parse_result.valid_rows,
                "invalid_rows": parse_result.invalid_rows,
                "issues_by_code": dict(sorted(issue_counts.items())),
                "known_issues_matched": len(tripwire.matched),
                "unexpected_issues": len(tripwire.unexpected),
                "missing_known_issues": len(tripwire.missing),
                "tripwire_passed": tripwire.passed,
            },
            "subset": {
                "video_count": len(subset_ids),
                "development_count": len(dev_entries),
                "held_out_count": len(held_entries),
                "valid_intervals": subset_valid,
                "invalid_intervals": subset_invalid,
                "speech_seconds": _round_float(subset_speech_s),
                "non_speech_seconds": _round_float(subset_non_speech_s),
                "speech_ratio": (
                    _round_float(subset_speech_s / subset_total_s)
                    if subset_total_s > 0.0
                    else None
                ),
                "issue_count": len(subset_issues),
                "container_counts": dict(
                    sorted(
                        Counter(
                            e["container"] for e in (*dev_entries, *held_entries)
                        ).items()
                    )
                ),
            },
        },
    }


def render_manifest_json(manifest: dict[str, Any]) -> str:
    """Serialize manifest deterministically with LF line endings and trailing newline."""
    return json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def write_manifest(
    path: Path,
    manifest: dict[str, Any],
    *,
    overwrite: bool = False,
) -> Path:
    """Write manifest atomically; refuses to overwrite unless ``overwrite=True``."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Manifest already exists at {path}. Pass --overwrite to replace it."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    content = render_manifest_json(manifest)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8", newline="\n")
    tmp_path.replace(path)
    return path


def diff_manifest(expected_text: str, actual_text: str) -> list[str]:
    """Return a readable summary of differences between two manifest JSON texts."""
    if expected_text == actual_text:
        return []
    try:
        exp = json.loads(expected_text)
        act = json.loads(actual_text)
    except json.JSONDecodeError as exc:
        return [f"Actual manifest is invalid JSON: {exc}"]

    diffs: list[str] = []

    def _walk(prefix: str, a: Any, b: Any) -> None:
        if type(a) is not type(b):
            diffs.append(f"{prefix}: type {type(b).__name__} != expected {type(a).__name__}")
            return
        if isinstance(a, dict):
            all_keys = sorted(set(a) | set(b))
            for k in all_keys:
                child = f"{prefix}.{k}" if prefix else k
                if k not in a:
                    diffs.append(f"{child}: unexpected key on disk")
                elif k not in b:
                    diffs.append(f"{child}: missing key on disk")
                else:
                    _walk(child, a[k], b[k])
        elif isinstance(a, list):
            if len(a) != len(b):
                diffs.append(f"{prefix}: length {len(b)} != expected {len(a)}")
            for i, (av, bv) in enumerate(zip(a, b)):
                _walk(f"{prefix}[{i}]", av, bv)
        elif a != b:
            diffs.append(f"{prefix}: disk={b!r} != expected={a!r}")

    _walk("", exp, act)
    if not diffs:
        diffs.append("Formatting/whitespace differs from canonical rendering.")
    return diffs
