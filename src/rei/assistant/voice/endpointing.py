"""Deterministic utterance endpointing with pre-roll, onset confirm, and limits."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EndpointerConfig:
    sample_rate: int = 16000
    frame_ms: int = 20
    pre_roll_ms: int = 300
    onset_confirm_frames: int = 2
    trailing_silence_ms: int = 700
    min_utterance_ms: int = 250
    max_utterance_ms: int = 15000

    @property
    def frame_samples(self) -> int:
        return self.sample_rate * self.frame_ms // 1000

    @property
    def pre_roll_frames(self) -> int:
        return max(1, self.pre_roll_ms // self.frame_ms)

    @property
    def trailing_silence_frames(self) -> int:
        return max(1, self.trailing_silence_ms // self.frame_ms)

    @property
    def min_utterance_frames(self) -> int:
        return max(1, self.min_utterance_ms // self.frame_ms)

    @property
    def max_utterance_frames(self) -> int:
        return max(self.min_utterance_frames, self.max_utterance_ms // self.frame_ms)


@dataclass(frozen=True)
class UtteranceEvent:
    audio: np.ndarray
    reason: str  # "trailing_silence" | "max_length" | "flush"
    pre_roll_ms: int
    duration_ms: int


class Endpointer:
    """Pure, deterministic frame-level endpointer."""

    def __init__(self, config: EndpointerConfig) -> None:
        self.config = config
        self._pre_roll: deque[np.ndarray] = deque(maxlen=config.pre_roll_frames)
        self._active_frames: list[np.ndarray] = []
        self._speech_streak = 0
        self._silence_streak = 0
        self._in_speech = False
        self._speech_started_flag = False

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def cancel(self) -> None:
        """Discard any in-progress utterance without emitting a partial result."""
        self._pre_roll.clear()
        self._active_frames.clear()
        self._speech_streak = 0
        self._silence_streak = 0
        self._in_speech = False
        self._speech_started_flag = False

    def _finalize(self, reason: str) -> UtteranceEvent | None:
        if not self._in_speech:
            return None
        n_frames = len(self._active_frames)
        audio = np.concatenate(self._active_frames) if self._active_frames else np.empty(0, dtype=np.float32)
        self.cancel()
        if n_frames < self.config.min_utterance_frames:
            return None
        return UtteranceEvent(
            audio=audio,
            reason=reason,
            pre_roll_ms=self.config.pre_roll_ms,
            duration_ms=n_frames * self.config.frame_ms,
        )

    def push_frame(self, frame: np.ndarray, is_speech: bool) -> UtteranceEvent | None:
        """Consume one frame and its VAD decision; return an ``UtteranceEvent`` when ended."""
        f = np.asarray(frame, dtype=np.float32)
        if not self._in_speech:
            self._pre_roll.append(f.copy())
            if is_speech:
                self._speech_streak += 1
                if self._speech_streak >= self.config.onset_confirm_frames:
                    self._in_speech = True
                    self._speech_started_flag = True
                    self._active_frames = list(self._pre_roll)
                    self._pre_roll.clear()
                    self._silence_streak = 0
            else:
                self._speech_streak = 0
            if self._in_speech and len(self._active_frames) >= self.config.max_utterance_frames:
                return self._finalize("max_length")
            return None

        self._active_frames.append(f.copy())
        if is_speech:
            self._silence_streak = 0
        else:
            self._silence_streak += 1

        if len(self._active_frames) >= self.config.max_utterance_frames:
            return self._finalize("max_length")
        if self._silence_streak >= self.config.trailing_silence_frames:
            return self._finalize("trailing_silence")
        return None

    def flush(self) -> UtteranceEvent | None:
        return self._finalize("flush")
