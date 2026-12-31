# ADR-0023: Half-duplex by default; AEC opt-in via PipeWire echo-cancel source

- Status: Proposed (Stage 1)
- Date: 2026-12-22

## Context

The assistant must not hear itself or be triggered by its own TTS. Preferred barge-in uses OS-level echo cancellation. Audited: PipeWire 1.6.12 + WirePlumber 0.5.19; `libpipewire-module-echo-cancel.so` and spa AEC plugin files exist (`/usr/lib/pipewire-0.3/`, `/usr/lib/spa-0.2/aec/`); **no echo-cancel module is loaded and no echo-cancel source node exists**; `~/.config/pipewire` has no config; no active player/MPRIS at audit. Enabling AEC requires a PipeWire config change and reload. Default hardware is a digital mic + internal speaker; AEC quality unknown.

## Options

1. Always-on AEC assumed working — unsafe/incorrect without configuration/verification.
2. Half-duplex only (mic gated while speaking; interruption via hotkey/stop) — safe and simple, less natural barge-in.
3. Configurable `barge_in: off | ptt_only | aec`; default half-duplex (`ptt_only`), AEC enabled only after PipeWire echo-cancel source configured and self-trigger tests pass; visible mode in `doctor`.
4. Wake-word/AEC model-only software cancellation — extra model/complexity, rejected initially.

## Decision

Option 3. A2 ships half-duplex (mic gated while TTS plays; stop/cancel hotkey ≤300 ms). A7 introduces AEC: propose a new PipeWire config file dropping in `libpipewire-module-echo-cancel` (with `aec` spa plugin), select `echo-cancel-source` as mic, verify self-trigger/speech tests and latency, then allow `barge_in: aec` opt-in. Any interruption stops audio, cancels LLM/tools, records that the reply was interrupted in context. `rei doctor` reports module presence, loaded state, source nodes, and which mode is active. Requires user approval to modify `~/.config/pipewire` and reload PipeWire.

## Consequences

- Safe default; barge-in quality only when verified. No self-hearing with half-duplex.
- AEC depends on hardware/room and PipeWire config; may need tuning (mic/speaker node selection, delay/websocket/no websocket); can be disabled cleanly.
- Visible indicator/mode helps user understand why voice barge-in may not interrupt.

## Evidence

Audit outputs: `ls /usr/lib/pipewire-0.3/` includes `libpipewire-module-echo-cancel.so`; `ls /usr/lib/spa-0.2/` includes `aec`; `pw-dump | grep -i echo` empty; `~/.config/pipewire` absent; `wpctl status` sources list only `HiFi__Mic1__source`; requirement §6.A.7.
