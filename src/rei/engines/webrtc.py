import numpy as np
import webrtcvad

from rei.audio.framing import AudioFrame
from rei.engines.base import BaseVAD


class WebRTCVAD(BaseVAD):
    # WebRTC-based voice activity detector.

    VALID_SAMPLE_RATES = (8000, 16000, 32000, 48000)
    VALID_FRAME_DURATIONS = (10, 20, 30)

    def __init__(
        self,
        aggressiveness: int = 2,
        sample_rate: int = 16000,
        frame_ms: int = 20,
    ):
        if isinstance(aggressiveness, bool) or aggressiveness not in range(4):
            raise ValueError("Aggressiveness must be an integer from 0 to 3.")

        if sample_rate not in self.VALID_SAMPLE_RATES:
            raise ValueError(
                "Sample rate must be 8000, 16000, 32000, or 48000 Hz."
            )

        if frame_ms not in self.VALID_FRAME_DURATIONS:
            raise ValueError("Frame duration must be 10, 20, or 30 ms.")

        self.aggressiveness = aggressiveness
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_length = sample_rate * frame_ms // 1000
        self._vad = webrtcvad.Vad(aggressiveness)

    @staticmethod
    def _to_pcm16(samples: np.ndarray) -> bytes:
        # Convert normalized float audio into signed 16-bit PCM bytes.

        samples = np.asarray(samples, dtype=np.float32)

        if samples.ndim != 1:
            raise ValueError("Audio frame must be one-dimensional.")

        if samples.size == 0:
            raise ValueError("Audio frame cannot be empty.")

        if not np.isfinite(samples).all():
            raise ValueError("Audio frame contains invalid values.")

        clipped = np.clip(samples, -1.0, 1.0)
        pcm = np.round(clipped * 32767.0).astype("<i2")

        return pcm.tobytes()

    def predict(self, frames: list[AudioFrame]) -> list[bool]:
        # Classify each frame using the WebRTC VAD engine.

        predictions = []

        for frame in frames:
            samples = np.asarray(frame.samples, dtype=np.float32)

            if samples.size != self.frame_length:
                raise ValueError(
                    f"Expected {self.frame_length} samples per frame, "
                    f"but received {samples.size}."
                )

            pcm_data = self._to_pcm16(samples)

            prediction = self._vad.is_speech(
                pcm_data,
                self.sample_rate,
            )

            predictions.append(bool(prediction))

        return predictions
