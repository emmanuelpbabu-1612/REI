import numpy as np


def to_mono(samples: np.ndarray) -> np.ndarray:
    """Convert mono or multichannel audio to mono."""

    samples = np.asarray(samples, dtype=np.float32)

    if samples.ndim == 1:
        return samples.copy()

    if samples.ndim != 2:
        raise ValueError("Audio must have one or two dimensions.")

    if samples.shape[1] == 0:
        raise ValueError("Audio has no channels.")

    return np.mean(samples, axis=1, dtype=np.float32)


def normalize_audio(
    samples: np.ndarray,
    target_peak: float = 0.95,
) -> np.ndarray:
    """Normalize audio to a target absolute peak amplitude."""

    samples = np.asarray(samples, dtype=np.float32)

    if samples.ndim not in (1, 2):
        raise ValueError("Audio must have one or two dimensions.")

    if not np.isfinite(samples).all():
        raise ValueError("Audio contains NaN or infinite values.")

    if not np.isfinite(target_peak) or not 0 < target_peak <= 1:
        raise ValueError("target_peak must be greater than 0 and at most 1.")

    peak = float(np.max(np.abs(samples))) if samples.size else 0.0

    if peak == 0.0:
        return samples.copy()

    return (samples * (target_peak / peak)).astype(np.float32)
