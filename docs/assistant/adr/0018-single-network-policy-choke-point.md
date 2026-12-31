# ADR-0018: Single network-policy choke point with `offline` default and tested socket blocking

- Status: Proposed (Stage 1)
- Date: 2026-12-22

## Context

Local-first with explicit egress. Core voice + chat + safe tools must work with network disabled; cloud adapters require explicit opt-in and must show what would be sent. Relying on each adapter to "remember" not to connect is unsafe.

## Options

1. Per-adapter checks / user honour system — unenforceable.
2. OS firewall (firejail/nftables) — system-wide, needs privileges, not testable per process in CI.
3. Single in-process `NetworkGateway` (config `offline | allow_listed_providers | open`) that every adapter must use; refuses outbound connections not explicitly permitted, blocks DNS/connect; tests monkeypatch socket creation/connection to prove zero attempts in `offline`; adapters list data sent in a preview before opt-in.
4. Proxy-only architecture — heavier; can coexist later.

## Decision

Option 3. `NetworkMode`: `offline` (default in tests and recommended default config) forbids outbound connections; loopback local model servers are allowed only when explicitly configured as a local provider and still policy-checked; `allow_listed_providers` permits only named providers/endpoints; `open` requires explicit confirmation. All HTTP/model/browser traffic goes through `NetworkGateway`; browser (Playwright) gets per-domain allowlist and is disabled in `offline`. Socket-block test in A1 and per-adapter tests in A2–A4. Secrets never sent; provider payload preview shown on opt-in. Config layer documents exactly what is transmitted.

## Consequences

- Clear, auditable egress control; offline testable in CI.
- Any future adapter that bypasses the gateway is a bug; code review + tests must enforce usage (import-boundary/static check for `requests`/`httpx`/`urllib` outside gateway where practical).
- Does not defend against a compromised same-user process; OS firewall can be added later.

## A1/A4 implementation notes (2026-12-27)

- A1 implements `NetworkMode` and `NetworkGateway` with offline socket-block tests; tool specs carry `network: bool`, and the policy engine treats network-capable tools as higher risk (at least T2, denied in `offline` mode).
- A4 adds child-process enforcement for sandboxed commands: A1 already defines `CommandSpec` with required `network: bool`; when network is not explicitly granted, A4 runs commands under `bwrap --unshare-net` (plus the normal `--unshare-all` sandbox), so a command cannot bypass the in-process gateway. `doctor` reports bwrap capability.
- Read-only metadata queries approved 2026-12-27 were one-off research, not part of assistant runtime code; no runtime networking exists in A1.

## Evidence

Requirement §4.6, §7.3, A1 acceptance #8. Current REI has no network code. Machine is offline-capable (PipeWire/desktop all local); no runtime network was used in Stage 1. Read-only metadata queries were limited to approved hosts (PyPI JSON, Hugging Face API/cards, GitHub release API, ollama.com/library tags) with no file-body downloads.
