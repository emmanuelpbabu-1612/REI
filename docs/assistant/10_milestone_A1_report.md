# 10 — Milestone A1 Report (implemented, verified, uncommitted)

- Date: 2026-12-27
- Worktree: `/home/eman1612/Projects/REI-assistant` on branch `assistant/foundation`
- Base commit (unchanged): `8e5bc1c Implement Milestone 2 evaluation framework and AVA-Speech metadata ingestion`
- Original checkout `/home/eman1612/Projects/REI` was not modified.
- **No commits, pushes, or Git writes were made.** `git status --short` shows only:

```text
 M pyproject.toml
?? docs/
?? src/rei/assistant/
?? tests/assistant/
```

- A1 runs entirely on stdlib-only fakes: no audio, hardware, network, model downloads, or new dependencies. Existing `src/rei/**` and `tests/**` files are unchanged.

## 1. What was delivered

- Headless asyncio daemon skeleton with a sequential turn runner and cancellation propagation; no orphan tasks.
- Explicit conversation state machine (`idle`, `capturing`, `transcribing`, `thinking`, `executing`, `awaiting_confirmation`, `speaking`, `cancelling`) with exhaustive transition/cancellation tests.
- Event bus, structured logging/tracing with secret redaction, injected clock.
- Layered TOML config (defaults < file < env `REI_ASSISTANT_*` < CLI overrides), schema validation, secret handling through env/keyring abstraction (lazy optional `keyring`), offline default.
- Single `NetworkMode`/`NetworkGateway` choke point: `offline` blocks outbound sockets (tested), `allow_listed_providers`, `open`.
- Deterministic policy engine: risk tiers T0–T3, capabilities, path/domain scope, taint/provenance, rate limits, injected clock, network-capable tools raised to at least T2 and denied in `offline` mode; confirmations with plan hashes, TTL, single-use, mismatch rejection (property tests).
- `ToolSpec` and `CommandSpec` both carry `network: bool` (`CommandSpec.network` is required with no default; converts to a command `ToolSpec` for A4). A4 child-process enforcement is documented as `bwrap --unshare-net`.
- Tool registry with JSON-schema subset validation, result/evidence contracts, fake tools (`fake_get_time`, `fake_create_note`, `fake_delete_note`, `fake_fail`, `fake_echo`, `fake_send`) and read-only builtins; fake LLM adapter (`DemoFakeLLM` in CLI, scriptable fake in tests).
- Honesty composer rewrites/refuses success claims when no successful tool evidence exists.
- Hash-chained JSONL audit log: append, verify, tamper detection, tail, stats.
- SQLite FTS5 memory skeleton: confirmed-user-only writes, CRUD/export/wipe, secret-pattern rejection, `0600` file permissions, CLI lifecycle.
- IPC protocol v1 over a Unix socket: JSON-lines messages, `SO_PEERCRED` peer credentials, hello/handshake, requests/tool events/confirmations/cancellations/panic, malformed/oversized/unknown message rejection; golden fixtures in `tests/assistant/fixtures/ipc/*.jsonl`.
- Text REPL client over the socket with `:state`, `:cancel`, `:panic`, `:help`, `:quit`, interactive confirmation prompt.
- `rei-assistant doctor`: Python/venv, config, XDG, network, available RAM with configurable warning threshold, Niri session, PipeWire/PulseAudio, optional extras, model residency interface (`idle_unload_seconds`/`keep_warm`, implementation deferred to A3), keyring, uinput, AT-SPI via system Python helper, desktop tools, memory/audit paths.
- CLI subcommands: `daemon`, `repl`, `doctor`, `audit {tail,verify}`, `memory {list,show,add,edit,delete,export,wipe}`, `panic`, `config {show,validate}`, `stats`.

## 2. Files created/modified

Only these paths were changed or added:

- Modified: `pyproject.toml` (additive only: `rei-assistant = "rei.assistant.cli:main"` script and `hardware`, `realmodel`, `ui` pytest markers; `dependencies` unchanged; `requires-python >=3.11` unchanged).
- Created `src/rei/assistant/` (45 Python modules + `memory/schema.sql`, 46 files):
  - `__init__.py`, `__main__.py`, `cli.py`
  - `audit/{__init__,chain,log}.py`
  - `clients/{__init__,repl}.py`
  - `config/{__init__,loader,paths,schema}.py`
  - `core/{__init__,cancellation,clock,daemon,events,honesty,ipc,network,residency,session,state_machine}.py`
  - `llm/{__init__,base,fake}.py`
  - `memory/{__init__,schema.sql,secrets,store}.py`
  - `observability/{__init__,doctor,logging,tracing}.py`
  - `policy/{__init__,confirmations,engine,scope,taint,tiers}.py`
  - `tools/{__init__,base,builtin_fake,builtin_readonly,registry,results}.py`
- Created `tests/assistant/` (22 test modules + `conftest.py` + 2 golden IPC fixtures = 25 files):
  `test_audit_log.py`, `test_cancellation.py`, `test_cli.py`, `test_config.py`, `test_confirmations.py`, `test_daemon.py`, `test_doctor.py`, `test_events.py`, `test_honesty.py`, `test_import_boundaries.py`, `test_ipc.py`, `test_memory_store.py`, `test_network_policy.py`, `test_packaging.py`, `test_policy_engine.py`, `test_registry.py`, `test_scope.py`, `test_secrets.py`, `test_state_machine.py`, `test_taint.py`, `test_tools_fake.py`, `test_tools_readonly.py`; fixtures `fixtures/ipc/{client_messages,server_messages}.jsonl`.
- Created `docs/assistant/` (Stage 1 architecture/ADRs + this report; 33 files, including 23 ADRs).
- Demo artifacts were written only under `/tmp/opencode/rei-a1-demo2/` with an isolated `HOME`/`XDG_*`, so no user state outside the worktree was used.

## 3. Verification

### Tests

```text
$ PYTHONPATH=src .venv/bin/python -m pytest tests/assistant -q
214 passed in 2.87s

$ PYTHONPATH=src .venv/bin/python -m pytest -q
376 passed, 2 skipped in 3.71s
```

The two skips are pre-existing, environment-dependent tests unchanged by A1:
`tests/test_ava_real_metadata.py::...` (real AVA-Speech metadata absent) and `tests/test_scripts_compat.py::...` (golden baseline / FSDD data absent).

### Ruff

```text
$ .venv/bin/ruff check .
All checks passed!
```

### A1 acceptance coverage

| # | Acceptance area | Modules |
|---|---|---|
| 1 | Import-boundary AST | `test_import_boundaries.py`, `test_packaging.py` |
| 2 | State machine, cancellation, no orphan tasks | `test_state_machine.py`, `test_cancellation.py`, `test_events.py`, `test_daemon.py` |
| 3 | Policy tiers/scope/taint/capabilities/rate limits/determinism, TTL/single-use/plan-hash properties, network risk | `test_policy_engine.py`, `test_scope.py`, `test_taint.py`, `test_confirmations.py`, `test_network_policy.py` |
| 4 | Tool registry validation/results, required `network` flag (`ToolSpec`/`CommandSpec`) | `test_registry.py`, `test_tools_fake.py`, `test_tools_readonly.py` |
| 5 | Honesty rewrite after failed tool | `test_honesty.py`, `test_daemon.py` |
| 6 | Audit append/chain/tamper | `test_audit_log.py`, `test_cli.py` |
| 7 | Memory CRUD, secret rejection, `0600` | `test_memory_store.py`, `test_secrets.py` |
| 8 | Config layering, secrets, offline socket block | `test_config.py`, `test_network_policy.py` |
| 9 | IPC Unix socket, peer creds, events, confirmations, cancel, malformed/oversized rejection | `test_ipc.py` + `fixtures/ipc/*.jsonl` |
| 10 | `doctor` capability report and RAM warning/residency interface | `test_doctor.py` |
| 11 | Existing tests green, Ruff clean, no heavy deps | Full run above + `test_packaging.py`, `test_import_boundaries.py` |

## 4. Metadata results (read-only, 2026-12-27; no downloads/installs)

Approved scope only: PyPI JSON API (Option B), Hugging Face API/model cards, GitHub release metadata, `ollama.com/library` tags/sizes. Full tables are in `03_tech_evaluation.md` §3 and §5. Key findings:

- Python 3.13 wheels exist for the A2 chain: `sounddevice 0.5.6` (MIT, pure, 0.03 MB), `faster-whisper 1.2.1` (MIT, pure, 1.12 MB), `ctranslate2 4.9.5` (MIT, cp313 30.68 MB), `tokenizers 1.0.1` (Apache-2.0, cp311-abi3, 1.95 MB), `onnxruntime 1.32.0` (MIT, cp313 27.78 MB), `av 19.1.0` (BSD-3-Clause, cp312-abi3, 29.63 MB), `huggingface-hub 2.8.0` (Apache-2.0, 0.87 MB). A single 3.13 assistant env remains viable; `requires-python >=3.11` for the VAD core is unchanged.
- Whisper models: `Systran/faster-whisper-base` MIT, `model.bin` 145,217,532 B (~138.5 MiB), total ~141.0 MiB; `Systran/faster-whisper-small` MIT, `model.bin` 483,546,902 B (~461.1 MiB), total ~463.7 MiB.
- `piper-tts 1.9.2` is **GPL-3.0-or-later** (corrects earlier MIT assumption), `cp39-abi3` manylinux wheel 34.81 MB; deps `onnxruntime`, `pathvalidate`.
- No `en_IN` voice exists in `rhasspy/piper-voices` (only `en_GB`/`en_US`). Permissive candidates with sizes/licences: `en_US-kristin-medium` public domain, 63,531,379 B (~60.6 MiB); `en_US-joe-medium` CC0, 63,221,984 B (~60.3 MiB); `en_US-reza_ibrahim-medium` CC0, 63,221,984 B (~60.3 MiB), `fa_IR/en_US`; `en_US-ljspeech-high` public domain, 114,199,011 B (~108.9 MiB). Excluded: NonCommercial/restrictive (`en_GB-alan-medium`, `en_US-hfc_*`, `en_US-ryan-high`, `en_US-lessac-medium` unverified).
- LLM candidates (A3 only; nothing downloaded): `qwen3:1.7b` 1.4 GB Apache-2.0; `qwen3:4b` 2.5 GB Apache-2.0; `llama3.2:3b-instruct-q4_K_M` 2.0 GB community licence (gated); `gemma3:4b-it-q4_K_M` 3.4 GB Gemma terms (gated); `phi4-mini:3.8b-q4_K_M` 2.5 GB MIT. Ollama latest release metadata `v0.40.26` (2026-12-24).
- `openwakeword 0.6.0` pure wheel (Apache-2.0) but its Linux dep `tflite-runtime 2.14.0` has no cp313/cp312 wheel (sdist only) — A7 risk noted.
- `PySide6 6.12.1` has cp310-abi3 manylinux wheels; full meta ~264 MB wheels (`Essentials` 84.59, `Addons` 59.36, `WebEngine` 117.04, `Pdf` 2.85, `shiboken6` 0.30 MB); licence `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only`; A6 spike decision still pending.
- AT-SPI decision recorded: out-of-process helper using system `/usr/bin/python3` (3.14, has `gi`+`Atspi`), not the 3.13 venv; A4 note updated.

## 5. Demo evidence (real commands, isolated temp XDG)

Run with `HOME=/tmp/opencode/rei-a1-demo2/home`, isolated `XDG_*`, `PYTHONPATH=src .venv/bin/python -m rei.assistant ...`.

### `doctor`

```text
REI Assistant Doctor
====================
[ OK ] python: CPython 3.13.17 (/home/eman1612/Projects/REI-assistant/.venv/bin/python, venv)
[ OK ] config: configuration schema is valid
[WARN] xdg: missing directories: /tmp/opencode/rei-a1-demo2/config/rei, /tmp/opencode/rei-a1-demo2/data/rei, /tmp/opencode/rei-a1-demo2/state/rei, /tmp/opencode/rei-a1-demo2/run/rei-assistant
       fix: run the daemon or create them with mode 700
[ OK ] network: offline (outbound sockets blocked by policy gateway)
[ OK ] ram: available 5914.5 MiB (threshold 1024 MiB)
[ OK ] session: session=wayland desktop=Niri wayland=wayland-1 niri=/run/user/1000/niri.wayland-1.1127.sock
[WARN] audio: pactl info failed: Connection failure: Connection refused
pa_context_connect() failed: Connection refused
       fix: start PipeWire/PulseAudio for the user session
[INFO] extras: installed=none; not installed=sounddevice, faster_whisper, piper, PySide6, jeepney, keyring, playwright
       fix: extras are optional and require approval (A2/A3)
[INFO] models: llm.provider=fake model=fake; residency interface defined (idle_unload_seconds=600, keep_warm=False); no models required in A1
       fix: model implementations arrive in A3 after explicit approval
[INFO] keyring: keyring module not installed; secret-tool=present
       fix: use environment variables or install the approved keyring extra
[ OK ] uinput: /dev/uinput is readable/writable (not used in A1)
[INFO] atspi: bus=present; gi+Atspi ok
       fix: AT-SPI runs out-of-process via system Python in A4 (not the venv)
[INFO] desktop_tools: present=niri, grim, slurp, playerctl, wl-paste, bwrap, gio, gtk-launch; missing=none
       fix: desktop adapters arrive in A4
[INFO] memory: memory DB not created yet (/tmp/opencode/rei-a1-demo2/data/rei/memory.db)
       fix: created on first daemon start or memory command
[INFO] audit: audit log not created yet (/tmp/opencode/rei-a1-demo2/state/rei/audit.jsonl)
       fix: created on first tool decision or daemon start
RAM available: 5914.5 MiB (threshold 1024 MiB)
Result: OK (info=7, ok=6, warn=2)
```

(The `xdg`/`audio` warnings are expected in the isolated temp environment / inactive user audio session; every reported capability reflects the real system.)

### Daemon + piped REPL session

Daemon output:

```text
rei-assistant daemon listening on /tmp/opencode/rei-a1-demo2/run/rei-assistant/assistant.sock (fake LLM, offline=True)
```

REPL scripted input: `time`, `create note demo hello world`, `delete note demo` + `y`, `fail test`, `echo hello`, `:state`, `:help`, `:quit`.

Key outputs from the real run:

```text
assistant: The injected clock reads 1798380180.6908383 (fake time).
[turn] status=ok

[tool] proposed fake_create_note {"content": "hello world", "name": "demo"}
[policy] fake_create_note: allow (tier 1; auto-allowed by tier)
assistant: Done, created note 'demo'.

Confirmation required (tier 2):
  plan: sha256:014c4dee3766996b5d8ddec0191a809708c5a02d05661a2a4a2b4d69feed47d9
  preview: {"args":{"name":"demo"},"domain":null,"network":false,"provenance":["user_typed"],"scope_paths":["notes/demo.txt"],"tainted":false,"tier":"T2","tool":"fake_delete_note"}
  expires_at: 1798380240.6988332
Approve? [y/N]
[confirmation] sha256:014c4dee3766996b5d8ddec0191a809708c5a02d05661a2a4a2b4d69feed47d9 -> approved
assistant: Done, deleted note 'demo'.

[tool] proposed fake_fail {"reason": "test"}
[tool] fake_fail -> failed
assistant: I couldn't do that: the action did not complete successfully (failed). No success is claimed.
[honesty] reply rewritten: no successful tool evidence

assistant: You said: hello
state: idle
Commands: :state, :cancel <reason>, :panic, :quit
```

### Audit chain, tamper detection, stats

```text
$ rei-assistant audit verify
audit chain OK (5 entries)

$ rei-assistant audit tail -n 4
1798380180.6958773 trace=d1694ef40c054e03838579625c8e4bf3 tool=fake_create_note decision=allow status=ok
1798380180.699629 trace=e162564828764bd4ace4f6bdaeae2b7f tool=fake_delete_note decision=confirm status=ok
1798380180.7015324 trace=9df4dedb562f4430ae9b2a2357448df3 tool=fake_fail decision=allow status=failed
1798380180.7039776 trace=a02cc23f370d4fb28d942f7df338ba82 tool=fake_echo decision=allow status=ok
```

After `panic` (`panic sent`), 6 entries exist and `stats` reports `audit_chain_ok: True`. Tampering entry 0 (`fake_get_time` → `tampered_tool`) produced:

```text
audit chain BROKEN at entry 0: hash mismatch
tamper exit=1
```

Restoring the backup returned `audit chain OK (6 entries)`.

### Memory lifecycle + secret rejection

```text
added id=6f181e93033c41518df381e9078c0651
6f181e93033c41518df381e9078c0651 preference editor=niri with foot
updated
[... "value": "niri with alacritty" ...]
deleted
after delete:
memory is empty
secret rejection: memory write rejected: memory value appears to contain a secret
exit=2
```

### Config + shutdown

```text
$ rei-assistant config validate
config OK
daemon exit=0
```

## 6. Niri push-to-talk snippet (print only; no config edited)

Per the user's Q5 decision, PTT is a toggle bound to a `spawn` action, and no evdev helper is built. `~/.config/niri` was **not** modified. The `rei-assistant ptt` client command is planned with voice capture in A2; this is the snippet for the user to add manually (choose an unused binding; `Mod+Space` is already bound to the user's launcher, so `Mod+Alt+Space` is shown as an example):

```kdl
    Mod+Alt+Space { spawn "rei-assistant" "ptt"; }
```

## 7. Approvals still needed before A2/A3 downloads

- **A2 per-item confirmation with sizes shown (user requires separate approval per item):** `sounddevice` (0.03 MB + cffi/numpy), `faster-whisper` and dependency chain, Whisper `base` (~141 MiB) and/or `small` (~464 MiB), `piper-tts` engine (34.81 MB, **GPL-3.0-or-later**), and one Piper voice (user must choose; no `en_IN` voice exists; permissive candidates listed above).
- **A3 only:** Ollama install + one LLM model (Qwen3 1.7B/4B, Phi-4-mini, etc.) after CPU-first capability/latency benchmark.
- **A6:** PySide6 vs Quickshell spike over the socket protocol; do not touch Quickshell config without separate approval.
- **A7:** pretrained wake-word phrase prototype; custom "Hey REI" deferred; any AEC configuration is a separate approval.
