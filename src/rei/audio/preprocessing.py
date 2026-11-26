from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rei.audio.io import load_audio
from rei.audio.normalize import normalize_audio, to_mono
from rei.audio.resample import resample_audio


@dataclass
class ProcessedAudio:
    """Audio prepared for a VAD engine."""

    samples: np.ndarray
    sample_rate: int
    duration: float
    source_path: Path


def preprocess_audio(
    file_path: str | Path,
    target_rate: int = 16000,
    target_peak: float = 0.95,
) -> ProcessedAudio:
    """Load and prepare audio for voice activity detection."""

    audio = load_audio(file_path)

    samples = to_mono(audio.samples)

    samples = resample_audio(
        samples,
        original_rate=audio.sample_rate,
        target_rate=target_rate,
    )

    samples = normalize_audio(
        samples,
        target_peak=target_peak,
    )

    return ProcessedAudio(
        samples=samples,
        sample_rate=target_rate,
        duration=len(samples) / target_rate,
        source_path=audio.path,
    )
