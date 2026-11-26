import numpy as np
from scipy.signal import resample_poly


def resample_audio(
    samples: np.ndarray,
    original_rate: int,
    target_rate: int,
) -> np.ndarray:
    """Resample mono audio to a different sample rate."""

    samples = np.asarray(samples, dtype=np.float32)

    if samples.ndim != 1:
        raise ValueError("Audio must be mono before resampling.")

    if original_rate <= 0 or target_rate <= 0:
        raise ValueError("Sample rates must be positive.")

    if not np.isfinite(samples).all():
        raise ValueError("Audio contains NaN or infinite values.")

    if samples.size == 0:
        raise ValueError("Audio cannot be empty.")

    if original_rate == target_rate:
        return samples.copy()

    divisor = np.gcd(original_rate, target_rate)

    up = target_rate // divisor
    down = original_rate // divisor

    resampled = resample_poly(samples, up, down)

    return resampled.astype(np.float32)
