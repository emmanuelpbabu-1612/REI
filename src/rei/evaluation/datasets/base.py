"""Core dataset adapter protocol and evaluation item dataclasses."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from rei.evaluation.intervals import LabeledInterval


@dataclass(frozen=True, slots=True)
class IntervalTruth:
    """Ground truth represented as validated half-open labelled intervals."""

    intervals: tuple[LabeledInterval, ...]


@dataclass(frozen=True, slots=True)
class FrameMaskTruth:
    """Ground truth represented directly as a frame-level mask.

    Integer mask values: ``1`` = speech, ``0`` = non-speech, ``-1`` = unlabelled.
    Boolean masks are accepted and treated as fully labelled.
    """

    mask: np.ndarray


@dataclass(frozen=True)
class EvalItem:
    """Single audio evaluation item independent of dataset-specific file formats."""

    dataset: str
    file_id: str
    audio_path: Path | None
    truth: IntervalTruth | FrameMaskTruth
    split: str | None = None
    expected_duration_s: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


class DatasetAdapter(Protocol):
    """Protocol implemented by dataset adapters (FSDD, AVA-Speech, synthetic)."""

    name: str

    def items(self, split: str | None = None) -> Iterable[EvalItem]:
        """Yield evaluation items, optionally filtered by split name."""
        ...
