# ADR-0015: Trusted, plan-hash-bound, expiring confirmation channel

- Status: Proposed (Stage 1)
- Date: 2026-12-22

## Context

Voice alone is spoofable by audio injection (TV, media, another speaker). T2/T3 actions need explicit user approval that cannot be forged by ambient audio or a stale/mutated plan. The daemon may have multiple clients; confirmation must never be accepted from untrusted content or an unbounded delay.

## Options

1. Voice yes/no confirmation for all tiers — rejected for T2/T3 default.
2. Unbound UI confirmation dialog — vulnerable to TOCTOU/argument swaps.
3. Confirmation object bound to canonical plan hash + exact preview + 60 s TTL + single use + trusted-channel requirement; policy re-checked before execution.
4. External approval app/device — out of scope.

## Decision

Option 3. `ConfirmationManager.create(plan_hash, preview, tier, ttl=60s)` sends a request to authenticated local clients. Trusted channels: UI confirmation click/dialog (local IPC client identity verified via peer uid/socket), hotkey chord, or typed phrase. T2 defaults to non-audio; per-tool opt-in voice confirmation is logged and is **blocked** while media is playing or when the request originated from tainted content. T3 always trusted channel, never voice-only, requires fresh interaction, and is disabled by default. Approvals are single-use and bound to the canonical hash (tool, validated args, scope/cwd, plan steps); any mutation, expiry, or mismatch cancels. Re-run `PolicyEngine.decide` immediately before execution. Denials/expiries are audited.

## Consequences

- Stronger policy against audio/content injection with low implementation cost (dataclass + hash + clock).
- UX requires a client/typed fallback if no GUI is running; confirmation cannot complete headless without typed phrase/hotkey.
- Confirmation UI must clearly render exact args/paths/preview and provenance labels.

## Evidence

Threat model A-06, A-15, A-16; requirement §7.4. Current REI has no confirmation mechanism. Client protocol/`ConfirmationManager` planned for A1; end-to-end flow hardened in A5.
