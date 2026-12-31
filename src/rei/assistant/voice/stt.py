"""Offline-only faster-whisper STT adapter with lazy loading, RAM gate, and fake."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from ..observability.doctor import _read_available_ram_mb

DEFAULT_VOCAB_PROMPT = "REI, Firefox, VS Code, pytest, ruff, Niri, PipeWire, Git, Python, Rust."


@dataclass(frozen=True)
class TranscriptResult:
    text: str
    language: str
    no_speech_prob: float
    avg_logprob: float
    duration_s: float
    elapsed_s: float


class SttAdapter(Protocol):
    def transcribe(self, audio: np.ndarray, *, sample_rate: int = 16000) -> TranscriptResult: ...
    def unload(self) -> None: ...


class FakeStt:
    """Deterministic STT stub for offline hardware-free tests."""

    def __init__(self, reply: str = "what time is it") -> None:
        self.reply = reply
        self.calls = 0

    def transcribe(self, audio: np.ndarray, *, sample_rate: int = 16000) -> TranscriptResult:
        self.calls += 1
        dur = len(audio) / sample_rate if sample_rate else 0.0
        return TranscriptResult(
            text=self.reply,
            language="en",
            no_speech_prob=0.0,
            avg_logprob=-0.1,
            duration_s=dur,
            elapsed_s=0.001,
        )

    def warm(self) -> float:
        return 0.0

    def unload(self) -> None:
        return


class FasterWhisperStt:
    """CPU int8 faster-whisper adapter enforcing offline mode and RAM limits."""

    def __init__(
        self,
        model_path: Path,
        *,
        language: str = "en",
        initial_prompt: str = DEFAULT_VOCAB_PROMPT,
        compute_type: str = "int8",
        beam_size: int = 1,
        min_available_ram_mb: float = 1024.0,
        idle_unload_seconds: float = 600.0,
    ) -> None:
        self.model_path = Path(model_path)
        self.language = language
        self.initial_prompt = initial_prompt
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.min_available_ram_mb = min_available_ram_mb
        self.idle_unload_seconds = idle_unload_seconds
        self._model = None
        self._last_used = 0.0
        self.last_warm_elapsed_s: float | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"STT model not found locally at {self.model_path}. "
                "Run: rei-assistant models fetch whisper-base"
            )
        avail = _read_available_ram_mb(Path("/proc"))
        if avail is not None and avail < self.min_available_ram_mb:
            raise MemoryError(
                f"Refusing to load Whisper model: available RAM {avail:.1f} MiB "
                f"< threshold {self.min_available_ram_mb:.1f} MiB."
            )
        os.environ["HF_HUB_OFFLINE"] = "1"
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            str(self.model_path),
            device="cpu",
            compute_type=self.compute_type,
            local_files_only=True,
        )

    def maybe_unload_idle(self, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        if self._model is not None and ts - self._last_used >= self.idle_unload_seconds:
            self.unload()
            return True
        return False

    def warm(self) -> float:
        """Explicitly load the model and run one short dummy decode.

        This keeps cold model load and backend graph initialization out of the
        first real user transcript. Returns the warm-up duration in seconds.
        """
        self._ensure_loaded()
        assert self._model is not None
        t0 = time.perf_counter()
        dummy = np.zeros(1600, dtype=np.float32)  # 100 ms of silence at 16 kHz
        segments, _info = self._model.transcribe(
            dummy,
            language=self.language,
            initial_prompt=self.initial_prompt,
            beam_size=self.beam_size,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        list(segments)
        elapsed = time.perf_counter() - t0
        self.last_warm_elapsed_s = elapsed
        self._last_used = time.monotonic()
        return elapsed

    def unload(self) -> None:
        self._model = None

    def transcribe(self, audio: np.ndarray, *, sample_rate: int = 16000) -> TranscriptResult:
        self._ensure_loaded()
        assert self._model is not None
        arr = np.asarray(audio, dtype=np.float32)
        dur = arr.size / sample_rate if sample_rate else 0.0
        t0 = time.perf_counter()
        segments, info = self._model.transcribe(
            arr,
            language=self.language,
            initial_prompt=self.initial_prompt,
            beam_size=self.beam_size,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        segs = list(segments)
        elapsed = time.perf_counter() - t0
        self._last_used = time.monotonic()
        text = " ".join(s.text.strip() for s in segs).strip()
        no_sp = max((float(s.no_speech_prob) for s in segs), default=0.0)
        avg_lp = (
            sum(float(s.avg_logprob) for s in segs) / len(segs) if segs else 0.0
        )
        return TranscriptResult(
            text=text,
            language=getattr(info, "language", self.language),
            no_speech_prob=no_sp,
            avg_logprob=avg_lp,
            duration_s=dur,
            elapsed_s=elapsed,
        )
