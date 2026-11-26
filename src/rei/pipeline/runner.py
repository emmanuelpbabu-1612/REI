from dataclasses import dataclass
from pathlib import Path

from rei.audio.framing import AudioFrame, frame_audio
from rei.audio.preprocessing import preprocess_audio
from rei.engines.energy import EnergyVAD
from rei.postprocessing.hangover import apply_hangover
from rei.postprocessing.segments import SpeechSegment, extract_segments
from rei.postprocessing.smoothing import smooth_predictions


@dataclass
class VADResult:
    # Complete frame-level and segment-level detection results.

    source_path: Path
    sample_rate: int
    frame_ms: int
    frames: list[AudioFrame]
    scores_db: list[float]
    predictions: list[bool]
    speech_segments: list[SpeechSegment]

    @property
    def speech_frame_count(self) -> int:
        return sum(self.predictions)

    @property
    def total_frames(self) -> int:
        return len(self.frames)

    @property
    def speech_ratio(self) -> float:
        if not self.predictions:
            return 0.0

        return self.speech_frame_count / len(self.predictions)

    @property
    def total_speech_duration(self) -> float:
        return sum(segment.duration for segment in self.speech_segments)


def run_energy_vad(
    file_path: str | Path,
    threshold_db: float = -40.0,
    frame_ms: int = 20,
    overlap_ms: int = 0,
    target_rate: int = 16000,
    min_segment_duration: float = 0.0,
    smoothing_window: int = 1,
    hangover_frames: int = 0,
) -> VADResult:
    # Load and prepare the input audio.
    audio = preprocess_audio(
        file_path,
        target_rate=target_rate,
    )

    # Divide audio into fixed-duration frames.
    frames = frame_audio(
        audio.samples,
        sample_rate=audio.sample_rate,
        frame_ms=frame_ms,
        overlap_ms=overlap_ms,
    )

    # Run the energy-based detector.
    detector = EnergyVAD(threshold_db=threshold_db)

    scores = detector.score(frames)
    predictions = detector.predict(frames)

    # Stabilize frame predictions.
    predictions = smooth_predictions(
        predictions,
        window_size=smoothing_window,
    )

    # Extend speech across short gaps.
    predictions = apply_hangover(
        predictions,
        hangover_frames=hangover_frames,
    )

    # Convert processed predictions into timestamped segments.
    segments = extract_segments(
        frames,
        predictions,
        min_duration=min_segment_duration,
    )

    return VADResult(
        source_path=audio.source_path,
        sample_rate=audio.sample_rate,
        frame_ms=frame_ms,
        frames=frames,
        scores_db=scores,
        predictions=predictions,
        speech_segments=segments,
    )
