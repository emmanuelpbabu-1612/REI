# ADR-0003: Layered TOML configuration, XDG paths, secrets only from env or keyring

- Status: Proposed (Stage 1)
- Date: 2026-12-22

## Context

The assistant needs typed settings (devices, models, policy, network mode) with predictable precedence and no secrets in the repo/TOML. Python 3.11+ includes `tomllib` in the standard library.

## Options

1. Environment variables only.
2. Single JSON/YAML/TOML file.
3. Layered: defaults < `$XDG_CONFIG_HOME/rei/assistant.toml` < `REI_ASSISTANT_*` env < CLI flags; secrets only via env or system keyring.
4. Pydantic Settings / Dynaconf library.

## Decision

Option 3 with stdlib `tomllib` and frozen dataclasses with explicit validation. XDG dirs for config/data/cache/state/runtime; directories 0700 and files 0600. Config loader rejects unknown keys and rejects any secret-looking value placed in TOML. Secrets come from environment variables or the Secret Service (gnome-keyring is present on the audited machine) via a `Secrets` port; `keyring` is a lazy optional import with `secret-tool`/env fallback. No heavy config dependency in A1.

## Consequences

- Deterministic, testable config precedence; clear diagnostics; no secret persistence.
- Some validation code is ours to maintain; schema version field should be added for compatibility.
- Config changes require restart/reload policy; environment overrides are visible via `rei-assistant config show` (secrets redacted).

## Evidence

Audited machine: `org.freedesktop.secrets` owned by `gnome-keyring-daemon`; `secret-tool` installed. No config layer exists in current REI.
