import numpy as np
import pytest
import soundfile as sf

from rei.pipeline.runner import run_vad


def create_audio(tmp_path, samples, sample_rate=16000):
    path = tmp_path / "webrtc_test.wav"
    sf.write(path, samples, sample_rate)
    return path


def test_pipeline_runs_with_webrtc(tmp_path):
    samples = np.zeros(16000, dtype=np.float32)
    path = create_audio(tmp_path, samples)

    result = run_vad(path, engine="webrtc")

    assert result.engine == "webrtc"
    assert result.sample_rate == 16000
    assert result.total_frames == 50
    assert len(result.predictions) == 50
    assert result.scores_db == []


def test_pipeline_runs_webrtc_with_custom_frame_duration(tmp_path):
    samples = np.zeros(16000, dtype=np.float32)
    path = create_audio(tmp_path, samples)

    result = run_vad(
        path,
        engine="webrtc",
        frame_ms=10,
    )

    assert result.frame_ms == 10
    assert result.total_frames == 100


def test_pipeline_runs_webrtc_with_custom_aggressiveness(tmp_path):
    samples = np.zeros(16000, dtype=np.float32)
    path = create_audio(tmp_path, samples)

    result = run_vad(
        path,
        engine="webrtc",
        aggressiveness=3,
    )

    assert result.engine == "webrtc"
    assert len(result.predictions) == result.total_frames


def test_pipeline_rejects_unknown_engine(tmp_path):
    samples = np.zeros(16000, dtype=np.float32)
    path = create_audio(tmp_path, samples)

    with pytest.raises(ValueError, match="Engine must be"):
        run_vad(path, engine="unknown")


def test_pipeline_rejects_unsupported_webrtc_sample_rate(tmp_path):
    samples = np.zeros(44100, dtype=np.float32)
    path = create_audio(tmp_path, samples, sample_rate=44100)

    with pytest.raises(ValueError, match="Sample rate must be"):
        run_vad(
            path,
            engine="webrtc",
            target_rate=44100,
        )


def test_pipeline_handles_short_webrtc_audio(tmp_path):
    samples = np.zeros(100, dtype=np.float32)
    path = create_audio(tmp_path, samples)

    result = run_vad(path, engine="webrtc")

    assert result.total_frames == 0
    assert result.predictions == []
    assert result.speech_segments == []
