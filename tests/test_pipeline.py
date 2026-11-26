import numpy as np
import pytest
import soundfile as sf

from rei.pipeline.runner import run_energy_vad


def create_test_audio(tmp_path, samples, sample_rate=16000):
    audio_path = tmp_path / "test_audio.wav"
    sf.write(audio_path, samples, sample_rate)
    return audio_path


def test_pipeline_detects_speech_and_silence(tmp_path):
    sample_rate = 16000

    silence = np.zeros(sample_rate // 2, dtype=np.float32)

    time = np.arange(sample_rate // 2) / sample_rate
    speech = (
        0.5 * np.sin(2 * np.pi * 440 * time)
    ).astype(np.float32)

    samples = np.concatenate([silence, speech])

    audio_path = create_test_audio(tmp_path, samples)

    result = run_energy_vad(audio_path)

    assert result.sample_rate == 16000
    assert result.total_frames == 50
    assert result.speech_frame_count > 0
    assert result.speech_ratio > 0

    assert all(not prediction for prediction in result.predictions[:25])
    assert all(prediction for prediction in result.predictions[25:])


def test_pipeline_preserves_source_path(tmp_path):
    samples = np.zeros(16000, dtype=np.float32)
    audio_path = create_test_audio(tmp_path, samples)

    result = run_energy_vad(audio_path)

    assert result.source_path == audio_path


def test_pipeline_detects_silent_audio(tmp_path):
    samples = np.zeros(16000, dtype=np.float32)
    audio_path = create_test_audio(tmp_path, samples)

    result = run_energy_vad(audio_path)

    assert result.total_frames == 50
    assert result.speech_frame_count == 0
    assert result.speech_ratio == 0.0


def test_pipeline_custom_frame_duration(tmp_path):
    samples = np.zeros(16000, dtype=np.float32)
    audio_path = create_test_audio(tmp_path, samples)

    result = run_energy_vad(
        audio_path,
        frame_ms=10,
    )

    assert result.frame_ms == 10
    assert result.total_frames == 100


def test_pipeline_custom_threshold(tmp_path):
    sample_rate = 16000
    time = np.arange(sample_rate) / sample_rate

    samples = (
        0.5 * np.sin(2 * np.pi * 440 * time)
    ).astype(np.float32)

    audio_path = create_test_audio(tmp_path, samples)

    result = run_energy_vad(
        audio_path,
        threshold_db=-10.0,
    )

    assert result.speech_frame_count == result.total_frames


def test_pipeline_rejects_missing_audio():
    with pytest.raises(FileNotFoundError):
        run_energy_vad("missing_audio.wav")


def test_pipeline_scores_match_predictions(tmp_path):
    samples = np.zeros(16000, dtype=np.float32)
    audio_path = create_test_audio(tmp_path, samples)

    result = run_energy_vad(audio_path)

    assert len(result.scores_db) == result.total_frames
    assert len(result.predictions) == result.total_frames


def test_pipeline_handles_audio_shorter_than_one_frame(tmp_path):
    samples = np.zeros(100, dtype=np.float32)
    audio_path = create_test_audio(tmp_path, samples)

    result = run_energy_vad(audio_path)

    assert result.total_frames == 0
    assert result.speech_frame_count == 0
    assert result.speech_ratio == 0.0



def test_pipeline_returns_speech_segments(tmp_path):
    sample_rate = 16000

    silence = np.zeros(sample_rate // 2, dtype=np.float32)

    time = np.arange(sample_rate // 2) / sample_rate
    speech = (
        0.5 * np.sin(2 * np.pi * 440 * time)
    ).astype(np.float32)

    samples = np.concatenate([silence, speech])
    audio_path = create_test_audio(tmp_path, samples)

    result = run_energy_vad(audio_path)

    assert len(result.speech_segments) == 1
    assert result.speech_segments[0].start_time == pytest.approx(0.5)
    assert result.speech_segments[0].end_time == pytest.approx(1.0)


def test_pipeline_calculates_total_speech_duration(tmp_path):
    sample_rate = 16000

    silence = np.zeros(sample_rate // 2, dtype=np.float32)

    time = np.arange(sample_rate // 2) / sample_rate
    speech = (
        0.5 * np.sin(2 * np.pi * 440 * time)
    ).astype(np.float32)

    samples = np.concatenate([silence, speech])
    audio_path = create_test_audio(tmp_path, samples)

    result = run_energy_vad(audio_path)

    assert result.total_speech_duration == pytest.approx(0.5)
