import numpy as np
import pytest

from rei.audio.framing import AudioFrame
from rei.engines.webrtc import WebRTCVAD


def make_frame(sample_count=320, value=0.1):
    samples = np.full(sample_count, value, dtype=np.float32)
    return AudioFrame(samples=samples, start_time=0.0, end_time=0.02)


def test_webrtc_vad_initializes_with_defaults():
    vad = WebRTCVAD()

    assert vad.aggressiveness == 2
    assert vad.sample_rate == 16000
    assert vad.frame_ms == 20
    assert vad.frame_length == 320


@pytest.mark.parametrize("mode", [-1, 4, 1.5, True])
def test_webrtc_vad_rejects_invalid_aggressiveness(mode):
    with pytest.raises(ValueError):
        WebRTCVAD(aggressiveness=mode)


@pytest.mark.parametrize("rate", [8000, 16000, 32000, 48000])
def test_webrtc_vad_accepts_supported_sample_rates(rate):
    vad = WebRTCVAD(sample_rate=rate)

    assert vad.sample_rate == rate


def test_webrtc_vad_rejects_unsupported_sample_rate():
    with pytest.raises(ValueError):
        WebRTCVAD(sample_rate=44100)


@pytest.mark.parametrize("duration", [10, 20, 30])
def test_webrtc_vad_accepts_supported_frame_durations(duration):
    vad = WebRTCVAD(frame_ms=duration)

    assert vad.frame_ms == duration


def test_webrtc_vad_rejects_unsupported_frame_duration():
    with pytest.raises(ValueError):
        WebRTCVAD(frame_ms=15)


def test_float_to_pcm16_conversion():
    samples = np.array([-1.0, 0.0, 1.0], dtype=np.float32)

    pcm = WebRTCVAD._to_pcm16(samples)
    converted = np.frombuffer(pcm, dtype="<i2")

    assert converted.dtype == np.int16
    assert converted.tolist() == [-32767, 0, 32767]


def test_float_to_pcm16_clips_out_of_range_values():
    samples = np.array([-2.0, 2.0], dtype=np.float32)

    converted = np.frombuffer(
        WebRTCVAD._to_pcm16(samples),
        dtype="<i2",
    )

    assert converted.tolist() == [-32767, 32767]


def test_float_to_pcm16_rejects_invalid_dimensions():
    samples = np.zeros((2, 10), dtype=np.float32)

    with pytest.raises(ValueError):
        WebRTCVAD._to_pcm16(samples)


def test_float_to_pcm16_rejects_empty_audio():
    with pytest.raises(ValueError):
        WebRTCVAD._to_pcm16(np.array([], dtype=np.float32))


def test_float_to_pcm16_rejects_non_finite_values():
    samples = np.array([0.1, np.nan], dtype=np.float32)

    with pytest.raises(ValueError):
        WebRTCVAD._to_pcm16(samples)


def test_predict_returns_one_prediction_per_frame(monkeypatch):
    vad = WebRTCVAD()
    calls = []

    def fake_is_speech(pcm_data, sample_rate):
        calls.append((pcm_data, sample_rate))
        return len(calls) == 1

    monkeypatch.setattr(vad._vad, "is_speech", fake_is_speech)

    frames = [make_frame(), make_frame()]
    predictions = vad.predict(frames)

    assert predictions == [True, False]
    assert len(calls) == 2
    assert all(rate == 16000 for _, rate in calls)
    assert all(len(pcm) == 640 for pcm, _ in calls)


def test_predict_rejects_wrong_frame_length():
    vad = WebRTCVAD()
    frame = make_frame(sample_count=160)

    with pytest.raises(ValueError, match="Expected 320 samples"):
        vad.predict([frame])


def test_predict_handles_empty_frame_list():
    vad = WebRTCVAD()

    assert vad.predict([]) == []
