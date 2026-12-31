# ADR-0005: Ports and adapters for every external dependency, fakes shipped alongside

- Status: Proposed (Stage 1)
- Date: 2026-12-22

## Context

Unit tests must run without microphone, speakers, models, GPU, network, or desktop session. The brief requires every external dependency as a `Protocol` with a fake implementation; hardware/real-model tests are opt-in and marked.

## Options

1. Direct library calls with monkeypatching in tests.
2. Abstract base classes + dependency injection + separate fake classes.
3. `typing.Protocol` ports with real adapters and fakes in the same package; records/replay for integration.

## Decision

Option 3. Ports: audio capture/output, VAD engine, wake word, STT, TTS, LLM, desktop, browser, memory, secrets, clock, command runner. Each port has a fake used by default tests. Real adapters are lazy-loaded behind optional extras; missing extras raise `CapabilityUnavailable` with an actionable message (not an import traceback). Hardware, real-model, UI and slow tests are marked (`hardware`, `realmodel`, `slow`, `ui`) and excluded from default CI run. Record/replay traces use a local, user-controlled, ignored path and contain no raw audio by default.

## Consequences

- Deterministic, fast default suite; no hardware in CI.
- More interfaces and fake maintenance; risk that fakes diverge from real behavior — mitigated by opt-in adapter tests and recorded traces.
- Lazy imports keep core startup light.

## Evidence

Current REI tests run entirely on files/fixtures; new assistant architecture requirement §4.3, §10. Audited machine confirms several candidate tools are absent (ollama, ydotool, PySide6, sounddevice).
