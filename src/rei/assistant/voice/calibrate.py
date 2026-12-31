"""In-memory live-input calibration proposing Energy and WebRTC settings."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config.paths import ensure_private_dir


@dataclass(frozen=True)
class CalibrationProfile:
    noise_rms_dbfs: float
    noise_peak_dbfs: float
    speech_rms_dbfs: float
    speech_peak_dbfs: float
    snr_estimate_db: float
    recommended_energy_threshold_db: float
    recommended_webrtc_aggressiveness: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "noise_rms_dbfs": round(self.noise_rms_dbfs, 2),
            "noise_peak_dbfs": round(self.noise_peak_dbfs, 2),
            "speech_rms_dbfs": round(self.speech_rms_dbfs, 2),
            "speech_peak_dbfs": round(self.speech_peak_dbfs, 2),
            "snr_estimate_db": round(self.snr_estimate_db, 2),
            "recommended_energy_threshold_db": round(self.recommended_energy_threshold_db, 2),
            "recommended_webrtc_aggressiveness": self.recommended_webrtc_aggressiveness,
        }


def _rms_and_peak_dbfs(samples: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return -100.0, -100.0
    rms = float(np.sqrt(np.mean(arr * arr)))
    peak = float(np.max(np.abs(arr)))
    rms_db = 20.0 * math.log10(max(rms, 1e-5))
    peak_db = 20.0 * math.log10(max(peak, 1e-5))
    return rms_db, peak_db


def compute_calibration(noise: np.ndarray, speech: np.ndarray) -> CalibrationProfile:
    """Compute a calibration profile purely in memory (no audio persisted)."""
    n_rms, n_peak = _rms_and_peak_dbfs(noise)
    s_rms, s_peak = _rms_and_peak_dbfs(speech)
    snr = s_rms - n_rms
    # Midpoint threshold biased slightly above noise floor
    thr = max(-60.0, min(-15.0, n_rms + max(6.0, 0.35 * snr)))
    if snr >= 20.0:
        agg = 1
    elif snr >= 12.0:
        agg = 2
    else:
        agg = 3
    return CalibrationProfile(
        noise_rms_dbfs=n_rms,
        noise_peak_dbfs=n_peak,
        speech_rms_dbfs=s_rms,
        speech_peak_dbfs=s_peak,
        snr_estimate_db=snr,
        recommended_energy_threshold_db=thr,
        recommended_webrtc_aggressiveness=agg,
    )


def save_calibration_profile(profile: CalibrationProfile, path: Path) -> Path:
    path = Path(path)
    ensure_private_dir(path.parent)
    path.write_text(json.dumps(profile.to_dict(), indent=2) + "\n", encoding="utf-8")
    os.chmod(path, 0o600)
    return path


def record_and_calibrate(duration_s: float = 10.0, sample_rate: int = 16000) -> CalibrationProfile:
    """Record room noise and speech purely in memory and return proposed settings."""
    import sounddevice as sd

    n_samples = round(duration_s * sample_rate)
    print(f"Recording {duration_s:g} s of room noise (stay quiet)...")
    noise = sd.rec(n_samples, samplerate=sample_rate, channels=1, dtype="float32")
    sd.wait()
    print(f"Recording {duration_s:g} s of speech (speak normally)...")
    speech = sd.rec(n_samples, samplerate=sample_rate, channels=1, dtype="float32")
    sd.wait()
    return compute_calibration(noise.reshape(-1), speech.reshape(-1))
