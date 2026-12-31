"""Causal StreamingVAD wrapper around existing REI engines and postprocessing.

Lookahead formula (ADR-0006):
    smoothing_radius = (smoothing_window - 1) // 2
    lookahead_frames = smoothing_radius + ceil(hangover_delay)
Note: ``apply_hangover`` is causal (0 lookahead), while ``smooth_predictions`` is
centered majority vote with radius ``(W - 1) // 2``. For a caller that also
buffers ``min_duration`` confirmation delay, ``L = (W - 1) // 2 + ceil(M * 1000 / frame_ms)``.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from rei.audio.framing import AudioFrame
from rei.engines.energy import EnergyVAD
from rei.engines.webrtc import WebRTCVAD
from rei.postprocessing.hangover import apply_hangover
from rei.postprocessing.segments import SpeechSegment, extract_segments
from rei.postprocessing.smoothing import smooth_predictions


@dataclass(frozen=True)
class StreamingVADConfig:
    engine: str = "webrtc"
    sample_rate: int = 16000
    frame_ms: int = 20
    threshold_db: float = -40.0
    aggressiveness: int = 2
    smoothing_window: int = 1
    hangover_frames: int = 0
    min_segment_duration: float = 0.0

    def __post_init__(self) -> None:
        if self.engine not in ("energy", "webrtc"):
            raise ValueError(f"Unsupported engine: {self.engine!r}")
        if self.frame_ms not in (10, 20, 30):
            raise ValueError(f"frame_ms must be 10, 20, or 30, got {self.frame_ms}")
        if self.smoothing_window < 1 or self.smoothing_window % 2 == 0:
            raise ValueError("smoothing_window must be a positive odd integer")
        if self.hangover_frames < 0:
            raise ValueError("hangover_frames must be non-negative")
        if self.min_segment_duration < 0.0:
            raise ValueError("min_segment_duration must be non-negative")

    @property
    def frame_length(self) -> int:
        return self.sample_rate * self.frame_ms // 1000

    @property
    def smoothing_radius(self) -> int:
        return (self.smoothing_window - 1) // 2

    @property
    def lookahead_frames(self) -> int:
        min_frames = math.ceil(self.min_segment_duration * 1000.0 / self.frame_ms)
        return self.smoothing_radius + min_frames


class StreamingVAD:
    """Chunk-invariant causal wrapper preserving exact batch cascade parity.

    Feeding audio in arbitrary chunk sizes and calling ``flush()`` produces the
    exact same per-frame boolean mask and ``SpeechSegment`` list as the batch
    cascade (``frame_audio`` → detector → ``smooth_predictions`` →
    ``apply_hangover`` → ``extract_segments``).
    """

    def __init__(self, config: StreamingVADConfig) -> None:
        self.config = config
        if config.engine == "energy":
            self._detector: EnergyVAD | WebRTCVAD = EnergyVAD(threshold_db=config.threshold_db)
        else:
            self._detector = WebRTCVAD(
                aggressiveness=config.aggressiveness,
                sample_rate=config.sample_rate,
                frame_ms=config.frame_ms,
            )
        self._pcm_buf = np.empty(0, dtype=np.float32)
        self._next_sample_idx = 0
        self._raw_preds: list[bool] = []
        self._raw_queue: deque[bool] = deque()
        self._emitted_smooth: list[bool] = []
        self._hangover_remaining = 0
        self._emitted_count = 0
        self._frames: list[AudioFrame] = []
        self._final_preds: list[bool] = []

    def reset(self) -> None:
        self._pcm_buf = np.empty(0, dtype=np.float32)
        self._next_sample_idx = 0
        self._raw_preds.clear()
        self._raw_queue.clear()
        self._emitted_smooth.clear()
        self._hangover_remaining = 0
        self._emitted_count = 0
        self._frames.clear()
        self._final_preds.clear()

    def _emit_smoothed(self, smoothed_val: bool) -> bool:
        if smoothed_val:
            self._hangover_remaining = self.config.hangover_frames
            final = True
        elif self._hangover_remaining > 0:
            self._hangover_remaining -= 1
            final = True
        else:
            final = False
        self._emitted_smooth.append(smoothed_val)
        self._final_preds.append(final)
        self._emitted_count += 1
        return final

    def push(self, chunk: np.ndarray) -> list[bool]:
        """Push an arbitrary-length mono float32 chunk and return newly finalized decisions."""
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"Expected 1D mono chunk, got shape {arr.shape}")
        if arr.size == 0:
            return []

        if self._pcm_buf.size == 0:
            self._pcm_buf = arr.copy()
        else:
            self._pcm_buf = np.concatenate([self._pcm_buf, arr])

        flen = self.config.frame_length
        sr = self.config.sample_rate
        new_frames: list[AudioFrame] = []
        offset = 0
        while offset + flen <= self._pcm_buf.size:
            samples = self._pcm_buf[offset : offset + flen].copy()
            start_idx = self._next_sample_idx + offset
            frame = AudioFrame(
                samples=samples,
                start_time=start_idx / sr,
                end_time=(start_idx + flen) / sr,
            )
            new_frames.append(frame)
            self._frames.append(frame)
            offset += flen

        if offset > 0:
            self._next_sample_idx += offset
            self._pcm_buf = self._pcm_buf[offset:].copy()

        if not new_frames:
            return []

        preds = self._detector.predict(new_frames)
        self._raw_preds.extend(preds)
        return self._drain_ready(final_flush=False)

    def _drain_ready(self, *, final_flush: bool) -> list[bool]:
        r = self.config.smoothing_radius
        n = len(self._raw_preds)
        target = n if final_flush else max(0, n - r)
        out: list[bool] = []
        while self._emitted_count < target:
            idx = self._emitted_count
            lo = max(0, idx - r)
            hi = min(n, idx + r + 1)
            win = self._raw_preds[lo:hi]
            smoothed = sum(bool(v) for v in win) > len(win) / 2
            out.append(self._emit_smoothed(smoothed))
        return out

    def flush(self) -> list[bool]:
        """Finalize any buffered frames waiting on lookahead (drops incomplete tail frame)."""
        return self._drain_ready(final_flush=True)

    @property
    def predictions(self) -> list[bool]:
        return list(self._final_preds)

    @property
    def frames(self) -> list[AudioFrame]:
        return list(self._frames)

    def segments(self) -> list[SpeechSegment]:
        return extract_segments(
            self._frames,
            self._final_preds,
            min_duration=self.config.min_segment_duration,
        )


def run_batch_cascade(
    samples: np.ndarray,
    config: StreamingVADConfig,
) -> tuple[list[bool], list[SpeechSegment]]:
    """Reference batch cascade matching ``StreamingVAD`` parity boundary (ADR-0006)."""
    from rei.audio.framing import frame_audio

    frames = frame_audio(
        samples,
        sample_rate=config.sample_rate,
        frame_ms=config.frame_ms,
        overlap_ms=0,
    )
    if config.engine == "energy":
        detector: EnergyVAD | WebRTCVAD = EnergyVAD(threshold_db=config.threshold_db)
    else:
        detector = WebRTCVAD(
            aggressiveness=config.aggressiveness,
            sample_rate=config.sample_rate,
            frame_ms=config.frame_ms,
        )
    raw = detector.predict(frames)
    smoothed = smooth_predictions(raw, window_size=config.smoothing_window)
    hanged = apply_hangover(smoothed, hangover_frames=config.hangover_frames)
    segs = extract_segments(frames, hanged, min_duration=config.min_segment_duration)
    return hanged, segs
