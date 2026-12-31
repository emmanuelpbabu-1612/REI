# ADR-0013: SQLite with FTS5 for memory, separate stores, secret detection, confirm-to-save

- Status: Proposed (Stage 1)
- Date: 2026-12-22

## Context

Requirements: persistent user-approved memory, conversation history (not persisted by default), task history, project registry; full user control (list/show/edit/delete/export/wipe); no silent writes; no secrets; retrieval relevance-gated; file mode 600. Python stdlib includes `sqlite3`; no extra dependency wanted in core.

## Options

1. JSON/JSONL files.
2. SQLite + FTS5 (stdlib), separate tables/stores, WAL, 0600.
3. SQLite + embedding vector store (extra model/deps).
4. External DB/vector service.

## Decision

Option 2. SQLite (WAL, file 0600) with FTS5 full-text search; tables for conversation (not persisted by default), approved long-term memories, task history, project registry. Memory items carry `kind, key, value, source, provenance, created_at, confirmed_by_user, sensitivity, expires_at`. Writes happen only on explicit intent or propose-and-confirm; `SecretDetector` blocks credentials before write; every change audited (redacted). Embeddings/vector retrieval deferred [P2] until FTS proves insufficient. `MemoryStore` port with SQLite adapter + in-memory fake; store tested on file permissions and wipe/export.

## Consequences

- Zero new dependency; FTS5 availability must be verified in the venv (check in A1).
- No semantic recall initially; folder/keyword search only; acceptable per brief.
- Need careful schema migration/versioning and tamper expectations documented.

## Evidence

A1 requirements §6.E; current REI has no persistence layer. Python 3.13 stdlib `sqlite3` is available (FTS5 compile option to be verified in A1 tests). No memory DB exists.
