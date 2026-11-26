from dataclasses import dataclass

import numpy as np

from rei.audio.framing import AudioFrame


@dataclass
class SpeechSegment:
    # A continuous region classified as speech.
    start_time: float
    end_time: float

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time


def extract_segments(
    frames: list[AudioFrame],
    predictions: list[bool],
    min_duration: float = 0.0,
) -> list[SpeechSegment]:
    # Combine consecutive speech frames into timestamped segments.

    if len(frames) != len(predictions):
        raise ValueError("Frames and predictions must have equal lengths.")

    if not np.isfinite(min_duration) or min_duration < 0:
        raise ValueError("Minimum duration must be finite and non-negative.")

    segments = []
    segment_start = None
    segment_end = None

    for frame, is_speech in zip(frames, predictions):
        if (
            not np.isfinite(frame.start_time)
            or not np.isfinite(frame.end_time)
            or frame.end_time <= frame.start_time
        ):
            raise ValueError("Frame timestamps must be finite and valid.")

        if is_speech:
            if segment_start is None:
                segment_start = frame.start_time

            segment_end = frame.end_time

        elif segment_start is not None:
            segment = SpeechSegment(
                start_time=segment_start,
                end_time=segment_end,
            )

            if segment.duration >= min_duration:
                segments.append(segment)

            segment_start = None
            segment_end = None

    # Include a speech segment that reaches the end of the recording.
    if segment_start is not None:
        segment = SpeechSegment(
            start_time=segment_start,
            end_time=segment_end,
        )

        if segment.duration >= min_duration:
            segments.append(segment)

    return segments
