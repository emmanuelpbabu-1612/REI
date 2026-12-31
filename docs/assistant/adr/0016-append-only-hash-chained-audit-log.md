# ADR-0016: Append-only hash-chained JSONL audit log

- Status: Proposed (Stage 1)
- Date: 2026-12-22

## Context

Every action, policy decision, confirmation and result must be auditable and tamper-evident, with secrets redacted and no raw audio. An extra database/service is unnecessary; JSONL is human-inspectable and append-only.

## Options

1. Plain text logs — not tamper-evident, mixed with debug logs.
2. SQLite audit table — mutable, coupled to memory DB.
3. Append-only JSONL file with hash chain (`prev_hash` + canonical payload → sha256), sequence numbers, file mode 0600 under XDG state, `audit verify` and tamper-detection tests.
4. External SIEM/blockchain — overkill.

## Decision

Option 3. Each entry: `seq, ts, trace_id, modality, tool, redacted_args, policy_decision, effective_tier, confirmation_channel, result_status, duration_ms, evidence_refs, prev_hash, hash`. Canonical JSON serialization; genesis hash constant. Appends use `O_APPEND` with a lock; file written under `$XDG_STATE_HOME/rei/audit.jsonl` (dir 0700, file 0600). Secrets redacted before append via `SecretDetector`; never store credentials/raw audio. `verify()` recomputes chain and reports first bad index. Separate from debug logs. Note: same-user attacker with write access can recompute a chain or truncate; this detects casual/accidental modification and supports review, not a hardware root of trust (documented residual risk).

## Consequences

- Zero dependency, easy review/export; hash chain tests for edit/delete/reorder.
- No protection against root/same-user full filesystem control (scope boundary acknowledged).

## Evidence

Requirement §6.D, §7.3, A1 acceptance #6. No audit mechanism exists in current REI.
