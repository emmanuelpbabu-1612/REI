# ADR-0026: Capture Resampling and TTS Playback Strategy

## Status
Accepted (2026-12-31)

## Decision
1. **Capture resampling:** Request 16 kHz mono via `sounddevice` (letting PipeWire resample when supported), and retain `StreamingResampler` (stateful polyphase `resample_poly` carrying whole multiples of `down` samples) for 48 kHz-only devices or stereo digital mic arrays.
2. **TTS playback:** Prefer `pw-play` subprocess streaming for zero-GIL-contention interruptible playback (terminate within ≤ 300 ms); fall back to `sounddevice.play`/`sd.stop()` when `pw-play` is unavailable.
