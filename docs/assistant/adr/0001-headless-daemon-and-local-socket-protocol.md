# ADR-0001: Headless daemon with a local Unix-socket protocol and thin clients

- Status: Proposed (Stage 1; pending approval)
- Date: 2026-12-22

## Context

The assistant must survive UI crashes, be testable without a UI, run in the background as a user service, and expose the same capabilities to CLI, TUI, Qt UI and tests. The existing REI project is a file-based CLI/library with no daemon or IPC.

## Options

1. In-process assistant library with each client embedding the core.
2. Headless daemon (`rei-assistantd`) owning state/audio/tools; clients connect over a local Unix domain socket with versioned JSON lines.
3. Network TCP/WebSocket API.

## Decision

Option 2. The daemon owns event bus, state machine, audio, policy, tools, memory and audit. Clients are thin and speak protocol v1 over `$XDG_RUNTIME_DIR/rei-assistant/control.sock`. The socket directory is 0700 and the socket 0600; peer uid is verified via `SO_PEERCRED`; messages are size-capped JSON lines with a `v` field; unsupported versions get a clear error.

## Consequences

- UI crash/reconnect does not lose a turn; tests can drive the daemon exactly like a UI.
- One more process boundary and protocol schema to maintain; IPC tests are required.
- No network listener and no remote access by design (network policy independent).
- A CLI REPL client is part of A1; later clients are additive.

## Evidence

No daemon/IPC exists today (`src/rei` is library + `cli.py`). Local runtime dir is `$XDG_RUNTIME_DIR`; `systemd --user` is running on the audited machine.
