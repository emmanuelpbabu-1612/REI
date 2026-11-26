import pytest

from rei.audio.framing import AudioFrame
from rei.postprocessing.segments import extract_segments


def make_frames(count, frame_ms=20):
    frame_seconds = frame_ms / 1000

    return [
        AudioFrame(
            samples=[0.0] * 10,
            start_time=i * frame_seconds,
            end_time=(i + 1) * frame_seconds,
        )
        for i in range(count)
    ]


def test_extract_single_speech_segment():
    frames = make_frames(5)
    predictions = [False, True, True, True, False]

    segments = extract_segments(frames, predictions)

    assert len(segments) == 1
    assert segments[0].start_time == pytest.approx(0.02)
    assert segments[0].end_time == pytest.approx(0.08)
    assert segments[0].duration == pytest.approx(0.06)


def test_extract_multiple_speech_segments():
    frames = make_frames(8)
    predictions = [True, True, False, False, True, True, False, True]

    segments = extract_segments(frames, predictions)

    assert len(segments) == 3
    assert segments[0].start_time == pytest.approx(0.0)
    assert segments[0].end_time == pytest.approx(0.04)
    assert segments[1].start_time == pytest.approx(0.08)
    assert segments[1].end_time == pytest.approx(0.12)
    assert segments[2].start_time == pytest.approx(0.14)
    assert segments[2].end_time == pytest.approx(0.16)


def test_silence_produces_no_segments():
    frames = make_frames(5)
    predictions = [False] * 5

    segments = extract_segments(frames, predictions)

    assert segments == []


def test_all_speech_produces_one_segment():
    frames = make_frames(5)
    predictions = [True] * 5

    segments = extract_segments(frames, predictions)

    assert len(segments) == 1
    assert segments[0].start_time == pytest.approx(0.0)
    assert segments[0].end_time == pytest.approx(0.1)


def test_speech_at_end_of_recording_is_included():
    frames = make_frames(4)
    predictions = [False, False, True, True]

    segments = extract_segments(frames, predictions)

    assert len(segments) == 1
    assert segments[0].start_time == pytest.approx(0.04)
    assert segments[0].end_time == pytest.approx(0.08)


def test_minimum_duration_filters_short_segments():
    frames = make_frames(5)
    predictions = [True, False, True, True, False]

    segments = extract_segments(
        frames,
        predictions,
        min_duration=0.03,
    )

    assert len(segments) == 1
    assert segments[0].start_time == pytest.approx(0.04)
    assert segments[0].duration == pytest.approx(0.04)


def test_minimum_duration_zero_keeps_short_segments():
    frames = make_frames(2)
    predictions = [True, False]

    segments = extract_segments(
        frames,
        predictions,
        min_duration=0.0,
    )

    assert len(segments) == 1


def test_mismatched_input_lengths_raise_error():
    frames = make_frames(3)
    predictions = [True, False]

    with pytest.raises(ValueError):
        extract_segments(frames, predictions)


@pytest.mark.parametrize("duration", [-1.0, float("inf"), float("nan")])
def test_invalid_minimum_duration_raises_error(duration):
    with pytest.raises(ValueError):
        extract_segments([], [], min_duration=duration)


def test_invalid_frame_timestamps_raise_error():
    frame = AudioFrame(
        samples=[0.0] * 10,
        start_time=1.0,
        end_time=0.5,
    )

    with pytest.raises(ValueError):
        extract_segments([frame], [True])
