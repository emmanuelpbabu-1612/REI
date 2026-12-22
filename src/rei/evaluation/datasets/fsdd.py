"""FSDD evaluation dataset adapter wrapping the existing clip JSON ground truth."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from rei.evaluation.datasets.base import EvalItem, IntervalTruth
from rei.evaluation.intervals import LabeledInterval

DEFAULT_FSDD_AUDIO_DIR = Path("data/processed/fsdd_eval")
DEFAULT_FSDD_LABELS_DIR = Path("data/labels/fsdd_eval")


def _fill_fsdd_intervals(
    speech_segments: list[dict[str, float]],
    duration_s: float | None,
) -> tuple[LabeledInterval, ...]:
    """Convert FSDD speech-only segments into contiguous binary labelled intervals.

    FSDD label JSONs list only speech spans; any region outside those spans is
    labelled ``NON_SPEECH`` (``is_speech=False``) to match the legacy evaluator
    behavior where every frame midpoint not inside a speech span is negative.
    """
    ordered = sorted(speech_segments, key=lambda seg: (float(seg["start"]), float(seg["end"])))
    intervals: list[LabeledInterval] = []
    cursor = 0.0

    for seg in ordered:
        s = float(seg["start"])
        e = float(seg["end"])
        if s > cursor:
            intervals.append(
                LabeledInterval(
                    start=cursor,
                    end=s,
                    label="NON_SPEECH",
                    is_speech=False,
                )
            )
        if e > s:
            intervals.append(
                LabeledInterval(
                    start=s,
                    end=e,
                    label="SPEECH",
                    is_speech=True,
                )
            )
            cursor = max(cursor, e)

    end_bound = float(duration_s) if duration_s is not None else cursor
    if end_bound > cursor:
        intervals.append(
            LabeledInterval(
                start=cursor,
                end=end_bound,
                label="NON_SPEECH",
                is_speech=False,
            )
        )
    return tuple(intervals)


class FSDDAdapter:
    """Adapter for the controlled synthetic FSDD evaluation clips."""

    name = "fsdd"

    def __init__(
        self,
        audio_dir: Path = DEFAULT_FSDD_AUDIO_DIR,
        labels_dir: Path = DEFAULT_FSDD_LABELS_DIR,
        *,
        split: str | None = "development",
    ) -> None:
        self.audio_dir = Path(audio_dir)
        self.labels_dir = Path(labels_dir)
        self.default_split = split

    def label_files(self) -> list[Path]:
        """Return sorted FSDD clip label files matching legacy ``clip_*.json`` glob."""
        return sorted(self.labels_dir.glob("clip_*.json"))

    def items(self, split: str | None = None) -> Iterable[EvalItem]:
        """Yield ``EvalItem`` entries for FSDD clips."""
        if split is not None and self.default_split is not None and split != self.default_split:
            return
        for label_file in self.label_files():
            labels = json.loads(label_file.read_text(encoding="utf-8"))
            audio_name = labels["audio_file"]
            duration_s = float(labels["duration"]) if "duration" in labels else None
            intervals = _fill_fsdd_intervals(labels["speech_segments"], duration_s)
            yield EvalItem(
                dataset=self.name,
                file_id=audio_name,
                audio_path=self.audio_dir / audio_name,
                truth=IntervalTruth(intervals=intervals),
                split=self.default_split,
                expected_duration_s=duration_s,
                metadata={
                    "label_file": label_file.name,
                    "sample_rate": labels.get("sample_rate"),
                    "annotation_note": labels.get("annotation_note"),
                },
            )
