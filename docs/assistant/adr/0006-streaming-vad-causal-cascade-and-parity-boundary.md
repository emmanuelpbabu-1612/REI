# ADR-0006: Streaming VAD as a causal cascade with a bounded lookahead, parity excludes the global normalizer

- Status: Proposed (needs user confirmation — Open Question 2)
- Date: 2026-12-22

## Context

REI's batch pipeline (`run_vad`) is file-based and green (181 tests, protected). Batch post-processing is non-causal:
- `smooth_predictions` is centred with radius `r = (window_size − 1) / 2` (lookahead `r` frames); boundary windows are truncated.
- `apply_hangover` is causal; extends speech by `hangover_frames`.
- `extract_segments(min_duration=M)` drops whole short segments retroactively → needs up to `ceil(M·1000 / frame_ms)` frames after a segment starts to decide.
- `frame_audio` drops the final partial frame.
- `preprocess_audio` normalizes by the **global peak of the full file** and `resample_audio` runs a full-signal polyphase filter: both are non-causal and cannot be replicated exactly in a live stream.

## Options

1. Modify batch code to be streaming-friendly (forbidden: breaks protected VAD behavior and tests).
2. Claim exact parity including full-file normalization (mathematically impossible causally).
3. Define `StreamingVAD` wrapping the existing engine per frame with a causal implementation of smoothing + hangover + min-duration cascade, fixed lookahead `L = r + ceil(M·1000/frame_ms)` frames (derive exact minimal L during tests), documented flush at end-of-stream (drop incomplete final frame like batch; replicate truncated boundary windows), and define the parity contract on 16 kHz mono samples at a fixed/known gain (normalized input for differential tests); live capture uses a causal gain and PipeWire resampling.
4. New reimplementation of VAD (rejected: duplicates foundation).

## Decision

Option 3. `StreamingVAD` consumes frames incrementally and emits delayed decisions such that batch output delayed by `L` equals streaming output for all tested inputs/configs. Default config (smoothing window 1, hangover 0, min duration 0) has `L = 0`. Differential randomised tests ≥500 seeded cases compare against `run_vad`'s cascade logic without importing/modifying batch internals beyond public functions; batch code and tests are untouched. Document `L`, flush behavior and the normalization boundary. The assistant must never import `rei.evaluation`.

## Consequences

- Batch behavior preserved; streaming adapter is additive under `src/rei/assistant/`.
- Exact parity claim is scoped; energy-threshold behavior in live capture depends on causal gain calibration (must be measured in A2).
- Min-duration > 0 adds latency `M` to decisions; document in latency budget.

## Evidence

Read `src/rei/postprocessing/smoothing.py` (centred window, radius `window_size // 2`, truncated edges), `hangover.py` (causal), `segments.py` (post-filter on min_duration), `audio/preprocessing.py` (`normalize_audio` over full file), `audio/resample.py` (`resample_poly` full signal), `audio/framing.py` (partial final frame dropped), `pipeline/runner.py` defaults (`smoothing_window=1`, `hangover_frames=0`, `min_segment_duration=0.0`).
