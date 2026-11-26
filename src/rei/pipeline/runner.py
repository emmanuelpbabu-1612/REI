from dataclasses import dataclass
from pathlib import Path

from rei.audio.framing import AudioFrame, frame_audio
from rei.audio.preprocessing import preprocess_audio
from rei.engines.energy import EnergyVAD


@dataclass
class VADResult:
    # Complete frame-level detection results.

    source_path: Path
    sample_rate: int
    frame_ms: int
    frames: list[AudioFrame]
    scores_db: list[float]
    predictions: list[bool]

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


def run_energy_vad(
    file_path: str | Path,
    threshold_db: float = -40.0,
    frame_ms: int = 20,
    overlap_ms: int = 0,
    target_rate: int = 16000,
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

    return VADResult(
        source_path=audio.source_path,
        sample_rate=audio.sample_rate,
        frame_ms=frame_ms,
        frames=frames,
        scores_db=scores,
        predictions=predictions,
    )
