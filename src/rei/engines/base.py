from abc import ABC, abstractmethod

from rei.audio.framing import AudioFrame


class BaseVAD(ABC):
    # Common interface for all REI voice activity detectors.

    @abstractmethod
    def predict(self, frames: list[AudioFrame]) -> list[bool]:
        # Classify each frame as speech or non-speech.
        raise NotImplementedError
