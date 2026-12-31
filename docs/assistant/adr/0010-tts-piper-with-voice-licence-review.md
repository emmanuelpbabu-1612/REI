# ADR-0010: TTS with Piper, sentence-chunked playback, mandatory voice licence audit

- Status: Accepted in principle for A2 (engine/voice licence verified; per-item voice approval pending)
- Date: 2026-12-22

## Context

Requirements: local TTS, first audio ≤300 ms after first sentence, interruptible mid-utterance (≤300 ms stop), adjustable rate/voice, spoken-text normalization (no markdown/code/long tables), offline after download. Piper is a fast local neural TTS; voice models are separate files with their own licences (varying between permissive and restrictive/non-commercial). Machine is CPU-only.

## Options

1. Piper engine + per-voice models (pip `piper-tts` or binary); engine MIT (verify), voices vary.
2. espeak-ng (already system? verify) — GPL engine, robotic but tiny and reliable fallback.
3. Coqui/XTTS — heavy, some licences non-commercial; poor CPU latency.
4. Cloud TTS — violates local-first default; opt-in only, not planned.

## Decision

Piper as primary behind `Tts` port (lazy `voice` extra) with sentence-chunked synthesis pipelined with LLM streaming; stop cancels synthesis/playback. **Do not select or download any voice until engine licence and each voice model licence are recorded in the Approval Table and reviewed.** If no acceptable English/Indian-English voice is available under acceptable terms, fall back to espeak-ng or another approved engine. The speech renderer strips markdown, expands numbers/units/paths sensibly, summarizes long material and offers on-screen details, never reads code/tables aloud by default.

## Consequences

- Fast local speech, moderate model size; voice licence choice affects usability/distribution.
- Requires testing on actual voice quality (user's preference) and stop latency.
- Wheel/script availability for piper-tts on 3.13 pending.

## Metadata and voice licence results (2026-12-27, read-only metadata only)

- `piper-tts 1.9.2` on PyPI: `License-Expression: GPL-3.0-or-later` (this corrects the earlier unverified "MIT engine" assumption), `requires-python >=3.9`, `piper_tts-1.9.2-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.manylinux_2_28_x86_64.whl` 34.81 MB; runtime deps `onnxruntime<2,>=1` and `pathvalidate<4,>=3` (MIT, 0.02 MB). The GPL engine licence must be accepted as part of per-item approval before any install.
- `rhasspy/piper-voices` overall card says MIT, but each voice's `MODEL_CARD` sets its own dataset/voice licence (observed). No `en_IN` voice directory exists in the repo (only `en_GB` and `en_US`).
- Audited permissive candidates (`MODEL_CARD` text read from HF raw/first KB):
  - `en_US-kristin-medium`: `en_US-kristin-medium.onnx` 63,531,379 B (60.6 MiB) + config 4,968 B — model card says public domain (LibriVox recordings).
  - `en_US-joe-medium`: `en_US-joe-medium.onnx` 63,221,984 B (60.3 MiB) + config 6,284 B — model card says CC0.
  - `en_US-ljspeech-high`: `en_US-ljspeech-high.onnx` 114,199,011 B (108.9 MiB) + config 4,970 B — model card says public domain (LJ Speech).
  - `en_US-reza_ibrahim-medium`: `en_US-reza_ibrahim-medium.onnx` 63,221,984 B (60.3 MiB) + config 6,492 B — model card says CC0; language `fa_IR/en_US` (Persian/English US), not Indian English.
- Audited and excluded for default use: `en_GB-alan-medium` (all rights reserved, non-commercial), `en_US-hfc_female/male` and `en_US-ryan-high` (CC BY-NC-SA 4.0), `en_US-lessac-medium` (external Blizzard 2013 licence linked but not fetched under approved hosts; treat as unverified/restrictive).
- No voice was downloaded. User approval per item (with sizes shown) is still required before install/download; user's "en-IN only" applies to A2 test recordings, and the lack of an `en_IN` Piper voice needs an explicit voice choice.

## Evidence

Audit: `command -v piper` absent; `import piper` absent; no voice files. `uv pip install --offline --dry-run piper-tts` unavailable. espeak-ng presence to verify in A2.
