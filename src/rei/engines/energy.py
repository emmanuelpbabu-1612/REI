import numpy as np

from rei.audio.framing import AudioFrame
from rei.engines.base import BaseVAD


def frame_rms_db(samples: np.ndarray) -> float:
    # Calculate RMS energy in dBFS.

    samples = np.asarray(samples, dtype=np.float32)

    if samples.ndim != 1:
        raise ValueError("Audio frame must be one-dimensional.")

    if samples.size == 0:
        raise ValueError("Audio frame cannot be empty.")

    if not np.isfinite(samples).all():
        raise ValueError("Audio frame contains invalid values.")

    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))

    if rms == 0.0:
        return float("-inf")

    return float(20.0 * np.log10(rms))


class EnergyVAD(BaseVAD):
    # Simple energy-based voice activity detector.

    def __init__(self, threshold_db: float = -40.0):
        if not np.isfinite(threshold_db):
            raise ValueError("Threshold must be finite.")

        self.threshold_db = float(threshold_db)

    def score(self, frames: list[AudioFrame]) -> list[float]:
        # Calculate energy for every frame.
        return [frame_rms_db(frame.samples) for frame in frames]

    def predict(self, frames: list[AudioFrame]) -> list[bool]:
        # Classify frames using the configured threshold.
        return [
            score >= self.threshold_db
            for score in self.score(frames)
        ]
