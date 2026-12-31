# ADR-0020: Separate `rei-assistant` entry point and optional extras; preserve existing `rei` CLI

- Status: Proposed (Stage 1)
- Date: 2026-12-22

## Context

Existing REI has a single-purpose VAD CLI (`rei.cli:main`) and no `[project.scripts]` entry point. The assistant must not alter existing VAD CLI flags/behavior, must keep core imports light, and should allow heavy voice/LLM/desktop/UI dependencies only when installed.

## Options

1. Extend `rei` CLI with assistant subcommands and add heavy deps to core.
2. Separate `[project.scripts] rei-assistant = "rei.assistant.cli:main"` plus optional extras (`voice`, `llm`, `desktop`, `ui`, `dev`); core stays stdlib/light; lazy imports with diagnostics.
3. New distribution/package name on PyPI.

## Decision

Option 2. Add only `rei-assistant` console script; leave `rei.cli` untouched and existing `scripts/run_vad.py` behavior unchanged. Add extras as features land (A2 voice, A3 llm, A4 desktop, A6 ui, dev), not all at once; A1 adds no new packages. Missing extra raises `CapabilityUnavailable` with install hint, not a traceback. Package metadata (requires-python/version/licence/README) updated only with approval. Keep `src/rei/assistant/` importable as part of the existing distribution for now (simplest; splitting later if needed).

## Consequences

- No risk to existing CLI/flags; easy offline core install.
- Two commands from one package; extras documentation required; packaging/lock changes need approval (network sync).
- No `[project.scripts]` exists today, so adding one is purely additive.

## Evidence

`pyproject.toml` has no `[project.scripts]` and no extras; `src/rei/cli.py` is VAD-only; requirements §4.8, §8; audit shows current venv only core/dev packages.
