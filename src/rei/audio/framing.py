from dataclasses import dataclass

import numpy as np


@dataclass
class AudioFrame:
    """A single audio frame and its timing information."""

    samples: np.ndarray
    start_time: float
    end_time: float


def frame_audio(
    samples: np.ndarray,
    sample_rate: int,
    frame_ms: int = 20,
    overlap_ms: int = 0,
) -> list[AudioFrame]:
    """Split audio into fixed-duration frames."""

    samples = np.asarray(samples, dtype=np.float32)

    if samples.ndim != 1:
        raise ValueError("Audio must be mono before framing.")

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    if frame_ms not in (10, 20, 30):
        raise ValueError("Frame duration must be 10, 20, or 30 ms.")

    if overlap_ms < 0 or overlap_ms >= frame_ms:
        raise ValueError("Overlap must be non-negative and smaller than frame duration.")

    if not np.isfinite(samples).all():
        raise ValueError("Audio contains NaN or infinite values.")

    frame_length_float = sample_rate * frame_ms / 1000
    hop_length_float = sample_rate * (frame_ms - overlap_ms) / 1000

    if not frame_length_float.is_integer() or not hop_length_float.is_integer():
        raise ValueError("Sample rate does not produce whole-number frame sizes.")

    frame_length = int(frame_length_float)
    hop_length = int(hop_length_float)

    frames = []

    for start in range(0, len(samples) - frame_length + 1, hop_length):
        end = start + frame_length

        frames.append(
            AudioFrame(
                samples=samples[start:end].copy(),
                start_time=start / sample_rate,
                end_time=end / sample_rate,
            )
        )

    return frames
