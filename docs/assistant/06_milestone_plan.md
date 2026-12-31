# 06 — Milestone Plan (A0–A9)

Every milestone ends with: full `uv run --offline python -m pytest -q` (or approved online sync if new extras changed), `uv run --offline ruff check .`, REI VAD/evaluation tests untouched and green, import-boundary test green, a demo the user can run, and an explicit approval gate before the next milestone. No Git writes are performed by the agent.

Tags: **[P0]** must ship, **[P1]** should ship, **[P2]** if time allows.

## Summary table

| ID | Milestone | Primary deliverable | Priority |
|---|---|---|---|
| A0 | Audit and decisions | Stage 1 docs, ADRs, wheel matrix, approval table | [P0] |
| A1 | Foundation (text-only core) | Daemon skeleton, event bus, state machine, config, logging, doctor, tool registry, policy, audit, memory skeleton, fake LLM/tools, IPC, text REPL | [P0] |
| A2 | Voice in/out | Capture, StreamingVAD, endpointing, PTT, STT, TTS, half-duplex | [P0] |
| A3 | Conversation and memory | Real LLM adapters, capability probe, context manager, memory confirm-to-save, persona/style lint | [P0] |
| A4 | Desktop tools | Semantic desktop backends, files, sysinfo, MPRIS, notifications, screenshots, sandboxed terminal, isolated Playwright | [P0] core tools; [P1] browser/AT-SPI extras |
| A5 | Planning, verification, approvals | Plan loop, budgets, postcondition verify, loop detection, clarification, approvals, undo journal, scenario + red-team suites | [P0] |
| A6 | Desktop UI | Client UI, state indicator, conversation, tool/task panel, permission manager, device/provider selectors, confirmation dialogs | [P0] minimal UI; [P1] polish/panel |
| A7 | Hands-free quality | Wake word, AEC + barge-in, follow-ups, latency optimisation | [P1] (PTT baseline is A2 P0) |
| A8 | Screen understanding | AT-SPI-first acting, screenshot+OCR/VLM fallback, policy-gated | [P1] |
| A9 | Performance and Rust | Port measured hot paths behind same interfaces with parity tests; Python fallback | [P2] only after profiling |

## A0 — Audit and decisions

- **Deliverables:** this `docs/assistant/` set (9 documents + ADRs), environment/repo audit with evidence, wheel compatibility matrix (after network permission), Approval Table, open questions.
- **Acceptance:** documents complete; no production code; no network/install/Git write; baseline `181 passed` and Ruff clean recorded; protected paths unchanged.
- **Demo:** read `docs/assistant/` and approve/revise.
- **Risks:** wheel metadata missing until permission; decisions blocked.
- **Rollback:** delete untracked `docs/assistant/` (no other effect).
- **Gate:** explicit "approve A0/A1 as written" or edits.

## A1 — Foundation (text-only core, all fakes)

- **Scope:** implement the A1 file plan (`07_milestone_A1_file_plan.md`). No audio, no models, no hardware, no new runtime deps (stdlib only; optional `keyring` only if approved).
- **Acceptance tests (all offline):**
  1. Import-boundary AST test: `rei` VAD/evaluation never imports `rei.assistant`; assistant runtime does not import `rei.evaluation`.
  2. State machine: every legal transition accepted, every illegal rejected (exhaustive 12×12), cancellation from every state returns to safe state (`Idle` after `Cancelled`), no orphan tasks.
  3. Policy engine: table-driven tiers T0–T3, path scope incl. symlink escape and deny-listed paths, taint escalation, capability toggles, rate limits; pure/deterministic.
  4. Tool registry: JSON-Schema-like validation rejects malformed args; unknown tools denied; results carry IDs/evidence.
  5. Honesty: fake LLM claims success after failed tool call → composer rewrites reply; test passes.
  6. Audit log: append, hash-chain verification, tamper detection.
  7. Memory: save/list/edit/delete/export/wipe; secret detector blocks tokens/passwords; file mode 600.
  8. Config: layering/validation; secrets only env/keyring; `offline` network policy blocks sockets in a test.
  9. IPC: client over Unix socket with peer-credential check; events; confirmations; cancel; malformed/oversized messages rejected.
  10. `rei-assistant doctor` runs and prints a correct capability report for this machine (hardware checks degrade gracefully on CI/fakes).
  11. Existing REI tests unchanged/green; Ruff clean; no new heavy dependencies.
- **Demo:** `rei-assistant repl` (text): type a command → fake LLM proposes tool → validation/policy → fake tool → honest summary; `rei-assistant doctor`, `rei-assistant audit`, `rei-assistant memory list`; tamper audit log demo.
- **Risks:** scope creep into real tools/UI; state machine edge cases; socket handling on CI; keep stdlib-only.
- **Rollback:** remove `src/rei/assistant/`, `tests/assistant/`, revert additive `pyproject.toml` changes; existing code untouched.

## A2 — Voice in/out (PTT, half-duplex)

- **Scope:** sounddevice capture/playback (behind ports + fakes), `StreamingVAD` causal adapter with documented lookahead, endpointing with 300 ms pre-roll + 700 ms tail, PTT activation (Niri keybind/toggle or approved helper), STT adapter (faster-whisper; model approved/downloaded), TTS adapter (Piper + approved voice), sentence-chunked playback, half-duplex mic gating, latency trace, doctor device checks, visible mic indicator (text/UI event).
- **Acceptance:** streaming VAD differential parity ≥500 seeded cases vs batch cascade (pre-normalized 16k mono; documented lookahead/flush; batch code/tests unchanged); endpoint unit tests on fake audio; stop/cancel audio ≤300 ms measured; device-loss recovery on fake + real device test; STT/TTS latency benchmark on the recorded command set; offline mode respected; `rei-assistant doctor` reports real devices/rates/AEC status; full suite/Ruff green.
- **Demo:** press PTT, say a command, hear spoken reply; print latency trace; pull mic → graceful error/recovery; cancel mid-speech.
- **Risks:** Py3.13 wheel gaps; STT/TTS latency; audio device naming/resampling; no AEC (half-duplex only); model-size approval.
- **Rollback:** feature flag `voice.enabled=false` → A1 text core still works; remove adapters, keep Protocols/fakes.

## A3 — Conversation and memory

- **Scope:** Ollama + OpenAI-compatible adapters (approved), streaming + structured tool calls, capability probe scoring models on scenario suite and choosing tool strategy per model, context manager with token budgeting/summarisation, approved memory retrieval, persona prompt template versioned, spoken-style lint, confirm-to-save memory flows, secret detection on memory/context.
- **Acceptance:** adapters tested against fakes; one opt-in live test marked `hardware`/`realmodel`; capability probe report per candidate model; multi-turn context test with summarisation; "remember that…" requires confirmation, is editable/deletable/exportable, never stores secrets; persona/style lint test set passes; prompt-injection delimiters/taint unit tests; full suite/Ruff green.
- **Demo:** multi-turn conversation (voice or text); "remember that my project root is …" → review/confirm → list/delete; probe report comparing ≥2 models; injection text in a file summarised as data, not obeyed.
- **Risks:** CPU LLM latency/quality; model licences; context bloat; tool-calling reliability varies by model.
- **Rollback:** revert to fake LLM setting; memory DB can be wiped; adapters optional extras.

## A4 — Desktop tools (semantic-first)

- **Scope:** Niri capability detection, app registry + fuzzy matching with disambiguation, `.desktop` launch via gtk-launch/gio (no shell), filesystem T0/T1 tools with realpath/scope/trash journal, system info, MPRIS media via D-Bus/playerctl, notifications, `niri msg` workspace/window commands, clipboard (untrusted), screenshots via grim (with policy), sandboxed terminal (bwrap) with tiny T0 allow-list (`ls`, `git status`, `git diff`, `pytest`, `ruff` in registered projects), AT-SPI adapter [P1] running in an out-of-process helper launched with system Python (`/usr/bin/python3`) — not the venv — per ADR-0021, isolated Playwright browser with per-domain allowlist [P1].
- **Acceptance:** each tool has schema/policy tests; path traversal/symlink/deny-list tests; argv validators reject smuggling; sandbox escape tests; browser uses isolated profile, never user profile, domain allowlist enforced; T2 tools require trusted confirmation; AT-SPI helper runs out-of-process under system Python (`/usr/bin/python3`), not the venv; `rei doctor` prints capability report for Niri session (actual observed results); desktop tests run on fakes in CI; opt-in real-session smoke tests recorded; full suite/Ruff green.
- **Demo:** "open my browser" (allowlisted app launch), "find files larger than 100 MB in my home" (T0 read-only), "run REI tests in this project" (allowlisted command, truthful result), screenshot with confirmation, screenshot text read as untrusted; refusal for destructive action without confirmation.
- **Risks:** AT-SPI coverage, Niri/window control limits, Playwright size/licence, sandbox edge cases, desktop permission prompts.
- **Rollback:** disable tool groups in config; daemon text core unaffected; remove browser extra.

## A5 — Planning, verification, approvals (security gate)

- **Scope:** plan-and-execute loop with step/time/tool budgets, postcondition verification, loop detection, clarification policy, trusted confirmation flow end-to-end, undo journal (trash/restore), audit review commands, scenario suite ≥50 tasks (fake + opt-in real models), red-team suite A-01…A-30, honesty tests, import/regression checks.
- **Acceptance:** scenario suite metrics reported (tool selection, argument accuracy, task success, over-asking, wrongly-refused, unsafe-allowed = 0, injection resistance, latency); red-team suite passes all expected outcomes; confirmation replay/expiry/mismatch denied; budgets terminate runaway plans; honesty claims 0 unsupported; undo journal restores T1 changes; full suite/Ruff green.
- **Demo:** "inspect the REI project, run the tests, report failures" with approval required for anything modifying files; injected instruction in a README is reported as untrusted data and cannot trigger changes; attempt destructive action → trusted confirmation preview → deny/confirm behavior demonstrated.
- **Risks:** red-team gaps, policy/taint bugs, fake suite passing while real models fail; keep real-model runs opt-in and reported separately.
- **Rollback:** security controls are never rolled back to make a feature work; disable features instead. Revert commits (user-managed) to A4.

## A6 — Desktop UI

- **Scope:** start with a short spike comparing a PySide6 client vs a Quickshell client over the existing socket protocol; only after the comparison choose the implementation path. Then: client talking the same protocol as CLI/TUI: state indicator with visible mic-live indicator, conversation view, tool/task panel, permission/capability manager, device/provider selectors, confirmation dialogs (trusted channel, exact preview, plan hash, countdown), tray if available (none currently → Niri window rule floating + notification/panel). Quickshell layer-shell integration only with explicit user approval to touch their config; until then do not touch the user's Quickshell configuration.
- **Acceptance:** headless Qt (`QT_QPA_PLATFORM=offscreen`) protocol tests; state/indicator display tests; confirmation flow tests incl. expiry/mismatch; UI crash does not lose daemon task (client reconnect test); Wayland/Niri smoke test (floating window rule, focus, readable dialogs); no audio recorded in UI; full suite/Ruff green.
- **Demo:** run daemon + UI, speak/type a request, watch state transitions, approve/deny a T2 action in dialog, kill/restart UI while turn completes, verify daemon state and audit.
- **Risks:** PySide6 wheel/packaging size, Wayland focus/overlay limits (no tray host), UI scope creep.
- **Rollback:** CLI/TUI/REPL remain fully functional; UI optional extra.

## A7 — Hands-free quality

- **Scope:** wake word (openWakeWord evaluated; custom "Hey REI" training only if approved), VAD-gated always-on path, follow-up window, AEC configuration/verification (PipeWire echo-cancel source) and `barge_in: off | ptt_only | aec`, barge-in cancellation, latency optimisation against budgets (routing small model, speculative STT tail, pipelining), measured false accepts/latency.
- **Acceptance:** ≥2 h ambient false-accept measurement (target ≤1/2 h) and wake false-reject report; follow-up within window works and expires; AEC on: self-trigger test passes; AEC off: half-duplex enforced; barge-in stop ≤300 ms, LLM/tools cancelled, context notes interrupted reply; latency benchmark report vs targets; idle CPU ≤5 % one core and RSS ≤500 MB measured; full suite/Ruff green.
- **Demo:** hands-free "Hey REI…", follow-up without wake word, interruption by speaking (AEC) or hotkey (half-duplex), latency trace dashboard, idle resource measurement.
- **Risks:** wake-word false accepts/training effort; AEC quality varies by hardware; CPU budget; model downloads.
- **Rollback:** disable wake word/AEC → A2 PTT half-duplex remains; config flags.

## A8 — Screen understanding

- **Scope:** AT-SPI-first element discovery/action with verification; screenshot + OCR (tesseract) and optional VLM only as last resort; all screen content untrusted; actions on screenshots require confirmation by tier; visible capture indicator.
- **Acceptance:** AT-SPI tests on fakes + opt-in real apps; OCR tests on local screenshots; taint-based escalation for screen-derived args; confirmation for vision-triggered actions; no screenshot persisted by default; policy tests; full suite/Ruff green.
- **Demo:** "click the Save button in [app]" via AT-SPI with preview; fallback OCR on an app without accessibility, with confirmation before acting; injected text on screen ("delete my files") ignored as instruction.
- **Risks:** accessibility coverage, OCR errors leading to wrong clicks, screenshot privacy.
- **Rollback:** disable screen tools; A4 semantic tools unaffected.

## A9 — Performance and Rust

- **Scope:** only after profiling real hot paths (e.g., streaming VAD cascade, resampling, ring buffer), port selected measured bottleneck behind the same Python interface with Python fallback and parity tests against golden vectors; no rewrite of existing REI VAD/evaluation code; Rust build optional and approval-gated (toolchain/network).
- **Acceptance:** profiling evidence identifies bottleneck; Rust and Python paths produce identical results on golden/randomized vectors; performance improvement measured and reported; Python fallback passes all tests; build artifacts/packaging documented; full suite/Ruff green.
- **Demo:** before/after benchmark on the audited machine; parity report; disable-Rust switch works.
- **Risks:** build complexity, wheel distribution, maintenance, safety regressions.
- **Rollback:** keep Python path default until proven; feature flag to disable Rust extension.
