# ADR-0024: Close Python 3.13 Voice Compatibility Question

## Status
Accepted (2026-12-31)

## Context
ADR-0002 left open a Python 3.12 fallback in case `av`, `ctranslate2`, or `onnxruntime` lacked CPython 3.13 wheels.

## Decision
Stay on CPython 3.13.17 in `.venv`. No Python 3.12 fallback is required.

## Evidence
Resolved and installed hashed cp313 wheels from `requirements/voice.lock`:
- `av==19.1.0`
- `ctranslate2==4.9.5`
- `onnxruntime==1.32.0`
- `faster-whisper==1.2.1`
- `sounddevice==0.5.6`
All imported cleanly in `.venv/bin/python`.
