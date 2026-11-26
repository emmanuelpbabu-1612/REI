import numpy as np
import pytest

from rei.audio.framing import AudioFrame
from rei.engines.energy import EnergyVAD, frame_rms_db


def make_frame(samples):
    return AudioFrame(
        samples=np.asarray(samples, dtype=np.float32),
        start_time=0.0,
        end_time=0.02,
    )


def test_rms_db_of_silence():
    assert frame_rms_db(np.zeros(320)) == float("-inf")


def test_rms_db_of_full_scale_signal():
    assert frame_rms_db(np.ones(320)) == pytest.approx(0.0)


def test_rms_db_of_half_amplitude_signal():
    assert frame_rms_db(np.full(320, 0.5)) == pytest.approx(-6.0206, abs=1e-3)


def test_energy_vad_detects_loud_frame():
    vad = EnergyVAD(threshold_db=-40.0)
    assert vad.predict([make_frame(np.full(320, 0.5))]) == [True]


def test_energy_vad_rejects_silent_frame():
    vad = EnergyVAD(threshold_db=-40.0)
    assert vad.predict([make_frame(np.zeros(320))]) == [False]


def test_energy_vad_classifies_mixed_frames():
    vad = EnergyVAD(threshold_db=-40.0)

    frames = [
        make_frame(np.zeros(320)),
        make_frame(np.full(320, 0.5)),
        make_frame(np.full(320, 0.001)),
    ]

    assert vad.predict(frames) == [False, True, False]


def test_energy_vad_custom_threshold():
    vad = EnergyVAD(threshold_db=-10.0)
    assert vad.predict([make_frame(np.full(320, 0.5))]) == [True]


def test_invalid_threshold_is_rejected():
    with pytest.raises(ValueError):
        EnergyVAD(threshold_db=float("nan"))


def test_empty_frame_is_rejected():
    with pytest.raises(ValueError):
        frame_rms_db(np.array([], dtype=np.float32))


def test_invalid_frame_dimensions_are_rejected():
    with pytest.raises(ValueError):
        frame_rms_db(np.zeros((320, 2), dtype=np.float32))
