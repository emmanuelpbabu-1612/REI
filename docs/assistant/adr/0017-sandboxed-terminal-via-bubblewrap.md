# ADR-0017: bubblewrap for command sandboxing, systemd-run user scope as fallback

- Status: Proposed (Stage 1; A4 implementation)
- Date: 2026-12-22

## Context

Terminal/command tools are high-risk (`run_terminal_command`). Requirements: argv-only, per-command validators, scrubbed env, pinned cwd, output caps, timeouts, sandbox evaluation with bubblewrap or systemd-run user scopes. Audited machine: `bwrap 0.13.1` installed and a read-only bwrap invocation succeeded; `systemd-run --user --scope` succeeded; Landlock/bpf/yama LSMs available.

## Options

1. Unrestricted subprocess/`shell=True` — rejected.
2. bubblewrap sandbox (`--unshare-all`, read-only system binds, explicit workspace bind, no network by default, cleared env, cwd pinned, rlimits, no-new-privs).
3. `systemd-run --user --scope` with hardening options as fallback.
4. Container/VM — heavier, not needed initially.

## Decision

bubblewrap primary sandbox for command execution; fallback to `systemd-run --user --scope` with hardening if bwrap unavailable (capability reported by `doctor`). Execution uses argv lists only (no shell), allow-listed commands with argument validators (tiny T0 list: `ls`, `git status`, `git diff`, `pytest`, `ruff` inside registered projects), scrubbed environment, pinned working directory inside an allow-listed root, output size caps, timeout, cancellation kills the sandbox, no network unless explicitly granted by policy. `sudo`/privilege escalation remains T3 and disabled. Rules survive missing tools (clear diagnostic, deny by default).

## A1/A4 security requirements (2026-12-27)

- Every `CommandSpec` includes an explicit required `network: bool` (no default; defined in A1 at `src/rei/assistant/tools/base.py` and convertible to a `ToolSpec` with `is_command=True`); network-capable commands are treated as higher risk by the deterministic policy engine (at least T2 and denied in `offline` network mode).
- Offline network mode must be enforced in child processes, not only in the Python gateway: A4 sandbox runs use `bwrap --unshare-net` (with `--unshare-all` / no network namespace) whenever network is not explicitly granted; this is capability-checked and reported by `doctor`.

## Consequences

- Strong isolation for allowed commands without root; workspace access must be mediated carefully (writable only for approved paths).
- Some developer commands need read access to system libs/configs; bind layout must be tested on this system in A4.
- sandbox not equivalence to VM; residual same-kernel risk.

## Evidence

`command -v bwrap` -> `/usr/bin/bwrap`; `bwrap --version` -> `bubblewrap 0.13.1`; read-only bwrap test exited 0; `systemd-run --user --scope --quiet true` exited 0; `/sys/kernel/security/lsm` -> `capability,landlock,lockdown,yama,bpf`.
