# ADR-0010: TTS with Piper, sentence-chunked playback, mandatory voice licence audit

- Status: Proposed (Stage 1; licence + wheel verification required)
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

## Evidence

Audit: `command -v piper` absent; `import piper` absent; no voice files. `uv pip install --offline --dry-run piper-tts` unavailable. No network used for licence verification yet. espeak-ng presence not yet checked (verify in A2).
