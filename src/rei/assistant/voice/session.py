"""Half-duplex voice turn coordinator (mic gated while Speaking, PTT interrupt)."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .latency import VoiceTurnTrace
from .speech_renderer import render_for_speech
from .stt import SttAdapter, TranscriptResult
from .tts import TtsAdapter


@dataclass(frozen=True)
class VoiceTurnOutcome:
    transcript: TranscriptResult
    reply_text: str
    spoken_text: str
    trace: VoiceTurnTrace
    demo_mode: bool


class HalfDuplexVoiceSession:
    """Coordinates a single half-duplex voice turn without self-triggering."""

    def __init__(
        self,
        stt: SttAdapter,
        tts: TtsAdapter,
        respond_fn: Callable[[str], str],
        *,
        demo_mode: bool = True,
    ) -> None:
        self.stt = stt
        self.tts = tts
        self.respond_fn = respond_fn
        self.demo_mode = demo_mode
        self.speaking = False
        self.mic_gated = False

    def handle_ptt(self) -> str:
        """Toggle semantics: interrupt playback if currently Speaking."""
        if self.speaking:
            self.tts.stop()
            self.speaking = False
            self.mic_gated = False
            return "interrupted_speaking"
        return "start_listening"

    def process_utterance(
        self,
        audio: np.ndarray,
        *,
        sample_rate: int = 16000,
        t_ptt: float | None = None,
        t_speech_start: float | None = None,
        t_speech_end: float | None = None,
    ) -> VoiceTurnOutcome:
        trace = VoiceTurnTrace(
            turn_id=uuid.uuid4().hex[:12],
            t_ptt=t_ptt if t_ptt is not None else time.monotonic(),
            t_speech_start=t_speech_start,
            t_speech_end=t_speech_end,
            t_endpoint=time.monotonic(),
        )
        trace.capture_cpu_load()

        transcript = self.stt.transcribe(audio, sample_rate=sample_rate)
        trace.t_stt_done = time.monotonic()

        raw_reply = self.respond_fn(transcript.text)
        if self.demo_mode and not raw_reply.startswith("[Demo"):
            reply_text = f"[Demo mode — no LLM] You said: {transcript.text!r}. {raw_reply}"
        else:
            reply_text = raw_reply
        trace.t_reply_ready = time.monotonic()

        spoken = render_for_speech(reply_text)
        # Half-duplex gating: mute microphone input while speaking.
        self.speaking = True
        self.mic_gated = True
        try:
            first_audio_s = self.tts.speak(spoken)
            trace.t_tts_first_audio = trace.t_reply_ready + first_audio_s
            trace.t_audio_done = time.monotonic()
        finally:
            self.speaking = False
            self.mic_gated = False

        return VoiceTurnOutcome(
            transcript=transcript,
            reply_text=reply_text,
            spoken_text=spoken,
            trace=trace,
            demo_mode=self.demo_mode,
        )
