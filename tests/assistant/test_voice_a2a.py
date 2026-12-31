"""Offline, hardware-free, model-free tests for A2a voice I/O."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from rei.assistant.core.ipc import ClientMessage, decode_message, encode_message
from rei.assistant.voice.calibrate import compute_calibration, save_calibration_profile
from rei.assistant.voice.capture import (
    FakeCapture,
    MicIndicator,
    StreamingResampler,
    downmix_to_mono,
)
from rei.assistant.voice.endpointing import Endpointer, EndpointerConfig
from rei.assistant.voice.latency import VoiceTurnTrace, append_trace, summarize_traces
from rei.assistant.voice.record_set import COMMAND_PHRASES, save_take
from rei.assistant.voice.session import HalfDuplexVoiceSession
from rei.assistant.voice.speech_renderer import (
    lint_spoken_text,
    render_for_speech,
    split_sentences,
)
from rei.assistant.voice.streaming_vad import (
    StreamingVAD,
    StreamingVADConfig,
    run_batch_cascade,
)
from rei.assistant.voice.stt import FakeStt
from rei.assistant.voice.tts import FakeTts


def test_streaming_vad_parity_500_seeded_cases() -> None:
    """Differential parity against batch cascade across 520 random configurations and chunks."""
    rng = np.random.default_rng(20261231)
    for case_idx in range(520):
        engine = "energy" if case_idx % 2 == 0 else "webrtc"
        frame_ms = int(rng.choice([10, 20, 30]))
        window = int(rng.choice([1, 3, 5, 7]))
        hangover = int(rng.choice([0, 1, 3, 5]))
        min_dur = float(rng.choice([0.0, 0.04, 0.1]))
        cfg = StreamingVADConfig(
            engine=engine,
            sample_rate=16000,
            frame_ms=frame_ms,
            threshold_db=float(rng.choice([-45.0, -35.0, -25.0])),
            aggressiveness=int(rng.choice([0, 1, 2, 3])),
            smoothing_window=window,
            hangover_frames=hangover,
            min_segment_duration=min_dur,
        )
        n_samples = int(rng.integers(320, 9600))
        # Alternate quiet noise and loud tone bursts so decisions actually flip.
        samples = (rng.standard_normal(n_samples) * 0.002).astype(np.float32)
        if case_idx % 3 != 0:
            s0 = int(n_samples * 0.25)
            s1 = int(n_samples * 0.7)
            t = np.arange(s1 - s0, dtype=np.float32) / 16000.0
            samples[s0:s1] += 0.4 * np.sin(2.0 * np.pi * 440.0 * t)

        batch_preds, batch_segs = run_batch_cascade(samples, cfg)

        svad = StreamingVAD(cfg)
        stream_out: list[bool] = []
        cursor = 0
        while cursor < n_samples:
            step = int(rng.integers(1, 1200))
            stream_out.extend(svad.push(samples[cursor : cursor + step]))
            cursor += step
        stream_out.extend(svad.flush())

        assert stream_out == batch_preds, f"mask mismatch in case {case_idx} ({cfg})"
        assert svad.predictions == batch_preds
        assert svad.segments() == batch_segs


def test_endpointer_properties() -> None:
    rng = random.Random(42)
    cfg = EndpointerConfig(
        sample_rate=16000,
        frame_ms=20,
        pre_roll_ms=300,
        onset_confirm_frames=2,
        trailing_silence_ms=200,
        min_utterance_ms=400,
        max_utterance_ms=1000,
    )
    frame = np.ones(cfg.frame_samples, dtype=np.float32) * 0.1
    ep = Endpointer(cfg)

    for _ in range(500):
        is_sp = rng.random() < 0.45
        ev = ep.push_frame(frame, is_sp)
        if ev is not None:
            assert ev.duration_ms >= cfg.min_utterance_ms
            assert ev.duration_ms <= cfg.max_utterance_ms
            assert ev.pre_roll_ms == cfg.pre_roll_ms

    # Cancellation yields no partial emit
    ep.cancel()
    assert ep.push_frame(frame, True) is None
    assert ep.push_frame(frame, True) is None
    ep.cancel()
    assert ep.flush() is None
    assert not ep.in_speech


def test_resampler_block_invariance_and_downmix() -> None:
    rng = np.random.default_rng(7)
    stereo = rng.standard_normal((4800, 2)).astype(np.float32) * 0.2
    mono = downmix_to_mono(stereo)
    assert mono.ndim == 1 and mono.shape[0] == 4800

    r_whole = StreamingResampler(48000, 16000)
    out_whole = r_whole.process(mono)

    r_chunk = StreamingResampler(48000, 16000)
    chunks = []
    pos = 0
    for sz in (300, 501, 1000, 777, 1500, 722):
        chunks.append(r_chunk.process(mono[pos : pos + sz]))
        pos += sz
    out_chunk = np.concatenate(chunks)
    assert out_chunk.shape[0] == out_whole.shape[0]


def test_fake_capture_and_mic_indicator(tmp_path: Path) -> None:
    cap = FakeCapture(np.zeros(960, dtype=np.float32), block_size=320)
    cap.start()
    blocks = [cap.read_block(), cap.read_block(), cap.read_block(), cap.read_block()]
    assert [b is not None for b in blocks] == [True, True, True, False]
    cap.mute()
    with pytest.raises(RuntimeError, match="hard-muted"):
        cap.start()

    state_file = tmp_path / "mic_state.json"
    ind = MicIndicator(state_file=state_file, notify=False)
    ind.set_live(True)
    assert json.loads(state_file.read_text())["mic_live"] is True
    ind.set_live(False, muted=True)
    data = json.loads(state_file.read_text())
    assert data["mic_live"] is False and data["muted"] is True


def test_speech_renderer_and_style_lint() -> None:
    md = (
        "# Heading\n\n"
        "Checked `/home/user/project/src/app.py` in **120 ms** (42 MiB).\n\n"
        "```python\nprint('secret')\n```\n\n"
        "| a | b |\n|---|---|\n| 1 | 2 |\n"
    )
    rendered = render_for_speech(md)
    assert "```" not in rendered
    assert "print('secret')" not in rendered
    assert "milliseconds" in rendered
    assert "mebibytes" in rendered
    assert "file app.py" in rendered
    assert "details are on screen" in rendered.lower()
    assert lint_spoken_text(rendered) == []
    assert len(split_sentences("First sentence. Second sentence!")) == 2


def test_half_duplex_voice_session_and_ptt_interrupt() -> None:
    stt = FakeStt(reply="what time is it")
    tts = FakeTts()
    sess = HalfDuplexVoiceSession(stt, tts, lambda txt: f"Heard: {txt}", demo_mode=True)
    outcome = sess.process_utterance(np.zeros(16000, dtype=np.float32))
    assert outcome.demo_mode is True
    assert "Demo mode" in outcome.reply_text
    assert sess.speaking is False and sess.mic_gated is False
    assert len(tts.spoken) >= 1

    # Simulate PTT while speaking
    sess.speaking = True
    sess.mic_gated = True
    assert sess.handle_ptt() == "interrupted_speaking"
    assert tts.stopped is True
    assert sess.speaking is False and sess.mic_gated is False


def test_calibrate_record_set_and_latency_stats(tmp_path: Path) -> None:
    noise = np.full(16000, 0.002, dtype=np.float32)
    speech = np.full(16000, 0.05, dtype=np.float32)
    prof = compute_calibration(noise, speech)
    assert prof.snr_estimate_db > 20.0
    p_file = save_calibration_profile(prof, tmp_path / "cal.json")
    assert json.loads(p_file.read_text())["recommended_webrtc_aggressiveness"] == 1

    assert len(COMMAND_PHRASES) == 40
    wav = save_take(COMMAND_PHRASES[0], "clean", speech, record_dir=tmp_path / "rec")
    assert wav.exists()
    manifest = json.loads((tmp_path / "rec/manifest.json").read_text())
    assert len(manifest["takes"]) == 1

    trace = VoiceTurnTrace(
        turn_id="t1",
        t_ptt=0.0,
        t_speech_start=0.1,
        t_speech_end=1.0,
        t_endpoint=1.7,
        t_stt_done=2.0,
        t_reply_ready=2.05,
        t_tts_first_audio=2.3,
        t_audio_done=3.0,
    )
    trace.capture_cpu_load()
    lpath = tmp_path / "lat.jsonl"
    append_trace(trace, lpath)
    summary = summarize_traces(lpath)
    assert summary["count"] == 1
    assert summary["stages"]["endpoint_ms"]["p50"] == pytest.approx(700.0)


def test_ptt_ipc_golden_fixtures() -> None:
    fixture = Path(__file__).parent / "fixtures/ipc/ptt_client_messages.jsonl"
    for line in fixture.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        msg = decode_message(line, direction="client")
        assert isinstance(msg, ClientMessage)
        assert msg.type == "ptt"
        reencoded = encode_message(msg)
        assert decode_message(reencoded, direction="client") == msg
