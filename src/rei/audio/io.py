from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


@dataclass
class AudioData:
    """Audio waveform and its metadata."""

    samples: np.ndarray
    sample_rate: int
    path: Path

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate

    @property
    def num_samples(self) -> int:
        return len(self.samples)

    @property
    def num_channels(self) -> int:
        if self.samples.ndim == 1:
            return 1
        return self.samples.shape[1]


def load_audio(file_path: str | Path) -> AudioData:
    """Load and validate an audio file."""

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    if not file_path.is_file():
        raise ValueError(f"Expected an audio file, got: {file_path}")

    samples, sample_rate = sf.read(
        file_path,
        dtype="float32",
        always_2d=False,
    )

    if samples.size == 0:
        raise ValueError("Audio file is empty.")

    if sample_rate <= 0:
        raise ValueError("Invalid sample rate.")

    if samples.ndim not in (1, 2):
        raise ValueError(f"Unsupported audio dimensions: {samples.ndim}")

    if not np.isfinite(samples).all():
        raise ValueError("Audio contains NaN or infinite values.")

    return AudioData(
        samples=samples,
        sample_rate=sample_rate,
        path=file_path,
    )
