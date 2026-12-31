# ADR-0004: Single explicit conversation state machine and in-process typed event bus

- Status: Proposed (Stage 1; table in 02_target_architecture.md §4)
- Date: 2026-12-22

## Context

Voice turns are concurrent (capture, VAD, LLM streaming, tools, TTS, barge-in, confirmations, cancellation). Implicit state spread across tasks causes races, uncancellable work and illegal transitions (e.g., executing without confirmation). The brief mandates one state machine with fixed states and exhaustive tests.

## Options

1. Ad-hoc flags/tasks per component.
2. External workflow engine / state library.
3. Single explicit asyncio state machine (12 states) owning transitions, with typed events on an in-process bus and cancellation tokens per turn.

## Decision

Option 3. States: `Idle, Listening, WakeDetected, Capturing, Transcribing, Thinking, Executing, AwaitingConfirmation, Speaking, Interrupted, Cancelled, Error`. All legal `(state, trigger) → state` transitions are in one table; any other pair raises `IllegalTransition` and leaves state unchanged. `Cancelled` and `Error` are terminal-per-turn and return to `Idle` after cleanup. A `cancel` token revokes work from every active state. Confirmation is the only path from `AwaitingConfirmation` to `Executing`, and all executions pass `PolicyEngine.decide`. Structured concurrency via `asyncio.TaskGroup`; capture on a dedicated thread feeding a bounded queue.

## Consequences

- Testable exhaustively (12×12 pairs + cancellation from every state); no LLM or IO in the state machine itself.
- Slightly more boilerplate for event types; one place to audit safety invariants.
- Barge-in/panic behavior is explicit and measurable (≤300 ms stop).

## Evidence

Current REI has no state machine, no asyncio, no cancellation code. Architectural requirements §4.2, §7, §10 of the brief.
