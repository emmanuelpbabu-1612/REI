# ADR-0014: Deterministic policy engine separate from the LLM, risk tiers T0–T3, fail-closed

- Status: Proposed (Stage 1)
- Date: 2026-12-22

## Context

The LLM proposes tool calls; it must never decide permissions or execute code. The brief requires typed tools, risk tiers T0–T3, scope checks, taint escalation, capability toggles, rate limits, and a pure exhaustively tested policy engine with `allow | confirm(tier, preview) | deny(reason)`.

## Options

1. Let the LLM choose/confirm actions with prompt rules — not enforceable, injection-prone.
2. Policy checks scattered in tool implementations — inconsistent.
3. Pure deterministic `PolicyEngine.decide(PolicyRequest, rate_state, confirmations) -> Decision` outside the LLM; tools declare metadata (`risk_tier`, capabilities, schema, scope, timeout, cancellable, dry_run/undo); executor enforces result/budgets/sandbox.

## Decision

Option 3. Tier semantics exactly as brief:
- T0 read-only: auto after capability enabled, logged.
- T1 reversible local changes inside workspace: auto with summary + undo journal (trash instead of delete).
- T2 destructive/broad/outside workspace/settings/package install: explicit confirmation on trusted channel (non-audio default), exact preview.
- T3 external side effects / privilege (`sudo`, purchase, upload private files, send message/email, credentials): always trusted channel, never voice-only, disabled by default.
Policy inputs include validated args, realpath scope + deny-list (SSH/GPG keys, browser profiles, password stores, `.env`, token files), taint escalation (+1 tier), capability toggles, mode, per-tool/per-task rate limits. Tainted content escalates and preview shows provenance. Deny on any ambiguity/validation failure. Executor: argv lists only, per-command arg validators, scrubbed env, pinned cwd, output cap, timeout, cancellation, bwrap sandbox for commands. No policy code dependency on LLM or IO; clock and rate counters injected. Everything audited/hash-chained.

## A1 implementation notes (2026-12-27)

- `CommandSpec`/`ToolSpec` require `network: bool`; the policy engine raises network-capable tools to at least T2 and denies them in `offline` mode (child-process enforcement via `bwrap --unshare-net` is required in A4).
- Policy engine and confirmation manager take an injected clock; A1 adds property tests for TTL expiry, single-use, and plan-hash mismatch.
- Audit is a hash-chained JSONL log; memory writes require confirmation and reject secrets.

## Consequences

- Exhaustive unit tests possible; deterministic decisions replayable.
- Tool authors must declare accurate metadata; adding tools requires policy review/tests.
- T0/T1 still auto-execute under voice control (audio-injection residual risk), bounded by reversibility/scope/undo.

## Evidence

Requirements §6.D, §7.3–7.5. Existing REI has no tool/policy layer. A1 acceptance test #3 requires table-driven coverage; implemented and passing.
