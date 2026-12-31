# ADR-0025: GPL Process Isolation for Piper TTS

## Status
Accepted (2026-12-31)

## Context
`piper-tts==1.9.2` is licensed under **GPL-3.0-or-later** and bundles GPL phonemisation components.

## Decision
Install `piper-tts` exclusively in an isolated tool virtualenv (`~/.local/share/rei/tools/piper/venv`), never in the assistant's `.venv`. `IsolatedPiperTts` invokes the `piper` binary solely across a subprocess stdin/stdout boundary. No module under `src/rei/` may import `piper` (enforced by `test_no_piper_import_anywhere_in_rei`).

## Future Alternatives
Permissively licensed local neural TTS engines (e.g., Kokoro/Apache-2.0 or similar) may be benchmarked later without changing the subprocess adapter contract.
