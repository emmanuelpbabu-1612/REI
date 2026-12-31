# 03 — Technology Evaluation and Approval Table

Status: Stage 1 (A0). **Nothing has been installed, downloaded, or queried over the network.** All recommendations below are proposals pending the approvals in §5 and the open questions in §6.

## 1. Evaluation criteria

Per layer: local execution, latency, accuracy on the user's own voice/commands, memory, CPU/GPU need, Linux/Wayland (Niri) compatibility, Python 3.13 wheel availability (3.12 fallback), licence (engine **and** model/voice), maintenance activity, integration effort, cost. Selection is provisional until measured in A2–A5 and A7.

## 2. Decision matrix

Legend: ✅ meets need on this machine in principle; ⚠ unknown / must be measured or verified; ❌ incompatible/limiting. "Niri" findings come from `01_current_architecture.md`.

### 2.1 Audio I/O

| Candidate | Local | Latency | Wayland/Niri | Py3.13 | Licence | Integration | Verdict |
|---|---|---|---|---|---|---|---|
| `sounddevice` + PortAudio | ✅ | Low, callback API | ✅ via PipeWire/Pulse (`pipewire-pulse`) | ⚠ pure-Python package, PortAudio system pkg already installed (`portaudio 19.7`) | MIT (sounddevice), MIT (PortAudio) | Easy; device enumeration, stable-name resolution, callback thread | **Recommended [P0]**, lazy `voice` extra; measure callback jitter |
| Native `pw-record`/`pw-play` subprocess | ✅ | Medium (pipe/framing) | ✅ native PipeWire, node targeting by name | ✅ no package | MIT (PipeWire) | Process mgmt, raw PCM parsing, no callback; good fallback | **Fallback [P1]** |
| ALSA `arecord` direct | ✅ | Low | ⚠ bypasses PipeWire volume/mute/echo-cancel | ✅ | GPL/LGPL | Poor device management | Reject |

Decision ADR-0008. Stable device selection by `node.name`/description, 16 kHz mono internal; PipeWire handles 48k→16k or streaming resampler (TBD in A2). Hot-plug + device-loss recovery required.

### 2.2 VAD

| Candidate | Notes | Verdict |
|---|---|---|
| REI `EnergyVAD` | Deterministic, cheap, per-frame; threshold depends on gain; batch normalization is non-causal | **Reuse via StreamingVAD [P0]** |
| REI `WebRTCVAD` | Frame-level, robust, per-frame, wrappers already exist; 10/20/30 ms at 8/16/32/48k | **Reuse via StreamingVAD [P0]** |
| Silero VAD | Extra model/runtime; not part of REI; would duplicate foundation | Not selected now (possible future adapter) |

Streaming parity is defined on the post-normalization cascade (see ADR-0006 and Open Question 4): engine per-frame score → centred smoothing lookahead `r=(W−1)/2` → causal hangover → min-duration lookahead `ceil(M·1000/frame_ms)` → boundary flush. Total lookahead `L = r + ceil(M·1000/frame_ms)` frames (conservative; exact minimal L derived and differential-tested against `run_vad`). Default runner config (`window=1, hangover=0, M=0`) has `L=0`. The batch global peak normalizer and full-signal resampler are outside the parity contract; live capture uses a causal gain (fixed or AGC) and PipeWire resampling. Do not modify batch code or tests.

### 2.3 Wake word / activation

| Candidate | Notes | Verdict |
|---|---|---|
| Push-to-talk / hotkey | Deterministic, testable, no model; Niri keybind can spawn a toggle or a small client; Niri has no key-release bind action; `/dev/uinput` is user-rw (ACL) so hold-PTT helper is possible with approval | **Primary [P0]** |
| openWakeWord | ONNX runtime dependency; pretrained phrases include common ones, **"Hey REI" is custom and needs training/verification**; false accepts must be measured on ambient TV/music | **Evaluate in A7 [P1]**; gated by VAD first to save CPU |
| Porcupine | Account/access key likely, licence restrictions, cloud licensing | Reject unless user insists |
| whisper-based keyword spotting | Too heavy for always-on | Reject |

Wake-word measurement plan: record/collect ≥2 h of ambient audio (TV/music/silence) locally, count false accepts per hour; ≥40 wake utterances at near/far field for false rejects; must not store audio unless user opts in. Passive VAD gating cost measured separately (idle budget ≤5 % of one core, ≤500 MB).

### 2.4 STT

| Candidate | Local | GPU/CPU | Py3.13 (3.12 fallback) | Licence (engine/model) | Notes | Verdict |
|---|---|---|---|---|---|---|
| faster-whisper (CTranslate2) | ✅ | CPU (AVX-VNNI), no CUDA here | ⚠ verify wheels (`faster-whisper`, `ctranslate2`, deps) | MIT (engine); Whisper model licences vary (MIT for OpenAI Whisper) | Streaming-ish via VAD chunks; int8 CPU; warm model resident | **Recommended [P0]** after benchmark + wheel check |
| whisper.cpp | ✅ | CPU, optional Vulkan on Intel iGPU | ✅/⚠ binary or bindings; build needed | MIT | C++ binary, less Python-native, good CPU perf | **Fallback [P1]** |
| Sarvam cloud adapter | ❌ offline; needs network | n/a | ✅ pure HTTP | proprietary/service terms | Optional opt-in only, credentials env/keyring; no audio leaves machine by default | **Optional adapter [P2]** |
| Vosk | ✅ | CPU | ⚠ | Apache 2.0 | Lower accuracy for Indian English commands; streaming | Not primary |

Need en-IN default, optional Hindi/Hinglish, custom vocabulary initial prompt (app names, project names), confidence, partials if supported. Benchmark on user's ~40-command local set (clean/TV+music/distance): WER, intent accuracy, RTF, first-final latency, RSS. Models to shortlist (sizes/licenses to verify from model cards on approval): Whisper small, distil-large-v3 / large-v3-turbo (CPU feasibility doubtful), Whisper base as light fallback. [P0] benchmark after approval.

### 2.5 TTS

| Candidate | Local | Py3.13 | Licence | Notes | Verdict |
|---|---|---|---|---|---|
| Piper | ✅ | ⚠ pip `piper-tts` / binary; verify wheel + voice files | Engine MIT (verify); **each voice model has its own licence** (some CC-BY, some non-commercial/copyleft datasets) | Fast CPU neural TTS; sentence-chunk streaming possible; int8 voices ~tens of MB | **Recommended [P0]** after licence + wheel check |
| espeak-ng | ✅ | ✅ system | GPLv3 (engine) | Robotic; low resource; fallback when TTS model unavailable | **Fallback / diagnostic** (check installed) |
| Coqui/XTTS | ✅ | ⚠ heavy | CPML/non-commercial for some models | Slow on CPU, large | Not selected |
| cloud TTS | ❌ | n/a | service terms | Violates local-first default; optional opt-in only | Not now |

Speech renderer must strip markdown, expand numbers/units/paths, never read code/long tables aloud, chunk by sentence, stop ≤300 ms. Licence audit of every voice file before download; record in ADR/approval table.

### 2.6 LLM

| Candidate | Local | Niri/OS | Py3.13 | Licence | Notes | Verdict |
|---|---|---|---|---|---|---|
| Ollama (HTTP API, OpenAI-compatible subset) | ✅ | Linux CPU; Intel iGPU support depends on Ollama build/Vulkan | n/a (external binary) | MIT (engine) | Not installed. Model pulls are separate downloads; per-model licences. Easy streaming + tool calls; capability varies by model. | **Recommended local runtime [P0/A3]**, pending approval + measurement |
| Generic OpenAI-compatible endpoint | ✅ | any | ✅ pure HTTP | depends | Covers llama.cpp server, LM Studio, vLLM, etc.; no lock-in | **Required adapter [P0/A3]** |
| Direct llama.cpp bindings | ✅ | ✅ | ⚠ | MIT | More control, more integration work | Fallback runtime |
| Cloud APIs (OpenAI/Anthropic/etc.) | ❌ default | n/a | ✅ | service | Explicit opt-in `allow_listed_providers`; show exactly what is sent; credentials only from env/keyring | Stub adapter only; not needed |

Model size/latency: CPU-only Arrow Lake 14 cores, no CUDA, ~7 GiB available. First-token ≤500 ms is at risk with 3B+ models; select by measured capability-probe score and latency, not reputation. Shortlist to verify: ~1–4B instruct models with tool support (Qwen3 1.7B/4B, Llama 3.2 3B, Gemma 3 4B, Phi-4-mini, Mistral Small class) — exact names/sizes/licences to be read from model cards during approved evaluation. Capability probe chooses native tool calls vs schema-constrained JSON vs prompted JSON with validator and bounded retry, scored per model on the scenario suite.

### 2.7 Desktop automation / browser / sandbox

| Layer | Candidates | Niri audit result | Verdict |
|---|---|---|---|
| App launch | `.desktop` via `gtk-launch`/`gio launch`, `xdg-open` | present | **Primary semantic [P0]**; no `shell=True`; parse desktop files with stdlib |
| Media | MPRIS D-Bus (`playerctl` present; or direct D-Bus) | MPRIS daemon activatable; no active player at audit | **Primary [P0]** |
| Notifications | `org.freedesktop.Notifications` (quickshell daemon present) | present | **Primary [P0]** |
| Clipboard | `wl-paste`/`wl-clipboard` (Wayland data-control) | present | **Primary [P0]**; content untrusted |
| Compositor control | `niri msg` (workspaces/windows/focus/actions), niri config binds | present, JSON output | **Primary Niri-specific adapter [P0]**; not available on other compositors |
| Accessibility | AT-SPI over D-Bus (bus present, niri a11y manager); system Python 3.14 has `gi`+`Atspi`; 3.13 venv lacks `gi` | bus present, **functional element access unverified** | **Primary for named UI elements [P1/A4]**, preferred via pure-Python D-Bus client on the a11y bus (no PyGObject in venv), fallback system-python helper; coverage measured per app |
| Screenshots | `grim` (+ `slurp` for region); portal `Screenshot` fallback | `grim`/`slurp` present; portal advertises Screenshot v2 (unverified) | **grim primary [P0]**; confirmation + retention rules |
| OCR | Tesseract 5.5.5 + eng data | present | **A8 [P1]**; screenshots are untrusted content |
| Synthetic input | libei/RemoteDesktop portal, `ydotool` (uinput), X11 `xdotool` | portal advertises RemoteDesktop v2 (backend likely limited, unverified); ydotool absent but `/dev/uinput` is rw for user; xdotool unsuitable for native Wayland | **uinput/ydotool primary after approval [P1/A4/A7]**; portal evaluate; X11 tools excluded |
| Window management | `wmctrl` (X11 only) | present but XWayland-only | Not used for native windows |
| Sandbox | bubblewrap; `systemd-run --user --scope` | bwrap 0.13.1 works; user scope works; Landlock present | **bwrap [P0]**; fallback systemd-run with hardening; no shell |
| Browser | Playwright + Chromium, isolated profile, no user profile/sessions, per-domain allowlist, downloads sandboxed | not installed | **A4 [P1]**, approval required (large download); Chromium is untrusted content source |
| Fuzzy app matching | app registry from `.desktop` + installed packages/aliases | n/a | [P0/A4]; ask to disambiguate if multiple plausible |

Global hotkeys: Niri native keybinds (spawn client) are the only **confirmed** mechanism; no key-release action. `GlobalShortcuts` portal is advertised (v2) but backend functionality under Niri is unverified; test in A2/A7. Tray: no StatusNotifier host currently; do not depend on a tray icon — use layer-shell panel/quickshell integration (user already runs quickshell) or floating window + notifications. UI confirmation dialogs must be focusable even if not always-on-top.

### 2.8 UI

| Candidate | Wayland/Niri | Py3.13 | Licence | Notes | Verdict |
|---|---|---|---|---|---|
| PySide6 (Qt6) | Qt6 Wayland installed; floating window via Niri window rule; layer-shell needs extra lib/extension | ⚠ verify wheels (PySide6-Essentials etc.) | LGPLv3/GPL | Rich widgets, dialogs, tray (no host), testable with `QT_QPA_PLATFORM=offscreen` | **Recommended desktop client [P0/A6]** |
| Quickshell (QML) panel | Already running, layer-shell works on Niri (observed `quickshell` layer surfaces) | n/a (QML) | GPL/MIT (verify) | Best overlay/panel integration, but couples to user's shell and QML; could be an optional bridge | **Optional integration [P1]**; ask user before touching their config |
| Textual (TUI) | terminal | ✅ pure Python | MIT | Easy, testable, no Wayland issues | **Recommended fallback/TUI [P1]**; CLI REPL is A1 baseline |
| GTK4 + gtk4-layer-shell | layer-shell works; package not installed | PyGObject issue in venv (system python only) | LGPL | Adds C deps | Not primary |
| Electron/Tauri | heavy | n/a | MIT | unnecessary | Reject |

### 2.9 Memory, secrets, D-Bus, sandbox libs

| Need | Choice | Fallback | Notes |
|---|---|---|---|
| Memory store | stdlib `sqlite3` + FTS5, WAL, file 0600 | none needed | Verify FTS5 compiled in local Python (check in A1); no embedding dependency initially |
| D-Bus | `jeepney` (pure Python, asyncio) | `dbus-next` (pure Python) | Avoid PyGObject C build in 3.13 venv; also used for AT-SPI and portals. Wheel matrix pending. |
| Secrets | `keyring` + Secret Service (gnome-keyring running) | env vars / `secret-tool` subprocess | Never TOML/logs; `secret-tool` already installed |
| Sandbox | `bubblewrap` (installed) | `systemd-run --user` | Landlock available but not needed initially |
| Validation/schema | stdlib dataclasses + explicit validators for A1; JSON-Schema-compatible tool schemas | optional `jsonschema`/`pydantic` only if approved | Keeps A1 dependency-free [P0] |
| Audio DSP | existing numpy/scipy + sounddevice | `pw-record` | No new DSP package |

## 3. Python 3.13 wheel compatibility matrix (PENDING — network permission required)

No candidate package is installed and none is in the local uv cache; offline dry-runs all reported:

```text
hint: Packages were unavailable because the network was disabled. When the network is disabled, registry packages may only be read from the cache.
```

No network was opened. **To fill this matrix I need your permission** for one of these read-only metadata queries:

```fish
# Option A (uv resolver, metadata only, no install):
for p in faster-whisper ctranslate2 onnxruntime openwakeword piper-tts PySide6 sounddevice playwright jeepney dbus-next keyring
    uv pip install --dry-run --only-binary :all: --python .venv/bin/python $p
end

# Option B (raw JSON metadata):
# curl -s https://pypi.org/pypi/<package>/json and inspect cp313/cp312 manylinux wheels
```

| Candidate | Purpose | Py3.13 cp313 wheel | Py3.12 cp312 wheel | Licence (engine) | Fallback plan |
|---|---|---|---|---|---|
| faster-whisper | STT | unverified | unverified | MIT | 3.12 env / whisper.cpp |
| ctranslate2 | STT runtime | unverified | unverified | MIT | 3.12 env / whisper.cpp |
| onnxruntime | openWakeWord | unverified | unverified | MIT | 3.12 env |
| openwakeword | wake word | unverified (pure Python?) | unverified | Apache-2.0 (verify) | PTT only |
| piper-tts | TTS | unverified | unverified | MIT (engine; voices vary) | espeak-ng / 3.12 env |
| PySide6 | UI | unverified | unverified | LGPLv3/GPL | Textual TUI |
| sounddevice | capture | unverified (likely pure Python) | unverified | MIT | pw-record |
| playwright | browser | unverified | unverified | Apache-2.0 | skip browser in A4 |
| jeepney / dbus-next | D-Bus | unverified (pure Python likely) | unverified | MIT | system `dbus-send` subprocess |
| keyring | secrets | unverified (pure Python) | unverified | MIT | env / secret-tool |
| pyatspi / PyGObject | AT-SPI | **not used in venv** (system 3.14 has `gi`+`Atspi`; 3.13 venv does not) | n/a | LGPL | pure D-Bus AT-SPI via jeepney |

**Fallback policy if cp313 wheels are missing:** uv can maintain a separate Python 3.12 environment for assistant extras (3.12.15 already installed locally) while keeping REI VAD core on 3.13/3.14-compatible deps. Trade-offs: two interpreters (one for daemon/assistant, one for VAD tooling), slightly more disk, extra test matrix; recommended only for the specific missing packages and decided per package after the metadata query. A single 3.13 environment remains the goal because the repo venv and stated target are 3.13.

## 4. Recommended stack and fallbacks (summary)

| Layer | Recommended | Fallback | ADR |
|---|---|---|---|
| Runtime | Python 3.13 + `asyncio`; daemon + Unix socket | 3.12 assistant env if wheels force it | 0001, 0002 |
| Config | TOML (`tomllib`) layered + XDG | env only in constrained env | 0003 |
| Activation | Push-to-talk via Niri keybind | wake word later | 0007 |
| Audio I/O | sounddevice/PipeWire | pw-record/pw-play | 0008 |
| VAD | REI engines via `StreamingVAD` | — | 0006 |
| STT | faster-whisper CPU int8 | whisper.cpp; Sarvam opt-in | 0009 |
| TTS | Piper (voice licence audited) | espeak-ng | 0010 |
| LLM | Ollama + generic OpenAI-compatible adapter + capability probe | llama.cpp server | 0011 |
| Desktop | Niri/D-Bus/AT-SPI/uinput/grim semantic-first | vision fallback | 0012 |
| Browser | Playwright isolated profile | skip | 0012 |
| Sandbox | bubblewrap | systemd-run user scope | 0017 |
| Memory | SQLite FTS5 | none | 0013 |
| Policy | pure deterministic engine, tiers/taint/confirm | — | 0014–0016 |
| UI | PySide6 client; optional Quickshell layer panel | Textual TUI / CLI REPL | 0019 |
| Audit | hash-chained JSONL | — | 0016 |

## 5. Approval Table (NO items are approved yet)

Sizes and RAM/VRAM marked `verify` must be read from the package metadata/model card after network permission; do not treat estimates as facts. "Offline afterwards" = usable with network disabled once installed/downloaded.

### 5.1 System packages (pacman/AUR)

| Package | Purpose | Size | RAM/VRAM | Licence | Source | Install name | Offline afterwards | Priority |
|---|---|---|---|---|---|---|---|---|
| ydotool | synthetic input via uinput | verify | negligible | GPL-2.0 (verify) | Arch/AUR | `ydotool` | ✅ | [P1] (uinput ACL already allows) |
| ollama | local LLM server | verify | 2–5 GB RSS with model | MIT | Arch extra / AUR | `ollama` (or CPU-only variant) | ✅ | [P0/A3] |
| gtk4-layer-shell or LayerShellQt | overlay support if needed | verify | negligible | LGPL/MIT | AUR/Arch | verify | ✅ | [P2] optional |
| python-gobject / at-spi2-core | already installed for system python 3.14 | installed | — | LGPL | — | — | ✅ | no action |
| tesseract, grim, slurp, playerctl, wl-clipboard, bwrap, ffmpeg, portaudio, gnome-keyring, secret-tool | already installed | — | — | — | — | — | ✅ | no action |

### 5.2 Python packages (pip/uv; extras `voice`, `llm`, `desktop`, `ui`, `dev`)

| Package | Extra | Purpose | Size | RAM/VRAM | Licence | Source | Install name | Offline afterwards | Priority |
|---|---|---|---|---|---|---|---|---|---|
| sounddevice | voice | audio capture/playback | verify | <50 MB | MIT | PyPI | `sounddevice` | ✅ | [P0/A2] |
| faster-whisper (+ctranslate2, tokenizers, av, huggingface-hub) | voice | STT | verify | 0.5–2 GB RSS + model | MIT (deps vary, audit) | PyPI | `faster-whisper` | ⚠ model cache must be pre-populated; then offline | [P0/A2] |
| onnxruntime | voice | openWakeWord runtime | verify | ~100–300 MB | MIT | PyPI | `onnxruntime` | ✅ | [P1/A7] |
| openwakeword | voice | wake word | verify | small | Apache-2.0 (verify) | PyPI | `openwakeword` | ✅ (models verify) | [P1/A7] |
| piper-tts | voice | TTS engine | verify | small + voice | MIT (verify) | PyPI/AUR | `piper-tts` | ⚠ voice files must be local; then ✅ | [P0/A2] |
| PySide6 | ui | desktop client | large (verify) | 200–400 MB | LGPLv3/GPL | PyPI | `PySide6` (or Essentials+Addons) | ✅ | [P0/A6] |
| playwright (+ Chromium download) | desktop | isolated browser | browser ~150–400 MB | 300–600 MB | Apache-2.0 / Chromium BSD | PyPI + CDN | `playwright` then `playwright install chromium` | ✅ after browser present; downloads blocked by policy otherwise | [P1/A4] |
| jeepney (or dbus-next) | core/desktop | D-Bus client | tiny | tiny | MIT | PyPI | `jeepney` | ✅ | [P0/A4] |
| keyring | core | Secret Service access | tiny | tiny | MIT | PyPI | `keyring` | ✅ | [P0/A1 or A2] |
| jsonschema or pydantic | optional | schema validation | small | small | MIT/BSD | PyPI | optional | ✅ | only if stdlib validators insufficient; **not needed for A1** |
| textual | ui | TUI client | verify | small | MIT | PyPI | `textual` | ✅ | [P1/A6] |

### 5.3 Models / voices / assets (download only after approval)

| Asset | Purpose | Size on disk | RAM/VRAM | Licence | Source | Priority |
|---|---|---|---|---|---|---|
| Whisper small / distil-large-v3 / large-v3-turbo (choose after benchmark) | STT | verify from model card (hundreds of MB to ~1–3 GB) | CPU int8; 0.5–2 GB | verify per model (Whisper weights MIT; derivatives may differ) | Hugging Face (faster-whisper format) | [P0/A2] |
| Piper English/Indian-English voice (and optional Hindi voice) | TTS | verify (tens–~150 MB/voice) | small | **verify per voice** (some CC-BY, some non-commercial) | Piper voices release / Hugging Face | [P0/A2] |
| openWakeWord pretrained phrase model(s) | prototyped wake word | verify | small | verify per model | openWakeWord release | [P1/A7] |
| Custom "Hey REI" model (training + dataset) | desired wake word | verify | small | training data licence to choose | local training; requires approval | [P2/A7] |
| LLM: small instruct/tool model ~1.7–4B (e.g., Qwen3 1.7B/4B, Llama 3.2 3B, Gemma 3 4B, Phi-4-mini class) Q4/int8 | conversation/tools | verify per card (~1–3 GB Q4) | 1.5–3 GB RSS | verify per model (Llama/Gemma have custom licences) | Ollama registry / Hugging Face | [P0/A3] |
| LLM optional larger 7–8B Q4 | best quality | verify (~4–6 GB) | 5–7 GB RSS (tight on 14 GB) | verify | Ollama registry | [P2] |
| Tesseract `eng` data | OCR | installed | small | Apache-2.0 | already installed | A8 |
| Playwright Chromium | browser | verify | 300–600 MB | BSD-style | Playwright CDN | [P1/A4] |

No package or model is to be downloaded in Stage 1. Digital microphones, AEC configuration and PipeWire echo-cancel module loading are also proposed changes (no download) and need approval before modification.

## 6. Measurement plans (run only after approval)

- **Wheel matrix:** commands in §3; record cp313/cp312 wheel tags, versions, licences, sizes.
- **STT:** on the ~40 local recordings (clean / TV+music / distance), measure WER, command intent accuracy, RTF (audio seconds / decode seconds), first-partial and final latency, peak RSS, cold vs warm model load. Acceptance target: intent accuracy ≥95 % on the recorded set (goal), report WER honestly per condition.
- **TTS:** time-to-first-audio for sentence chunk 1, real-time factor, stop latency, RSS, voice licence audit. Acceptance: first audio ≤300 ms after first sentence text; stop ≤300 ms.
- **LLM + capability probe:** per candidate model, scenario suite (≥50 tasks, growing): tool-selection accuracy, argument accuracy, task success, over-asking, wrongly-refused, unsafe-allowed (must be 0), injection resistance, first-token latency, tokens/s, RSS/VRAM on this CPU/iGPU. Choose strategy (native tools / JSON schema / prompted JSON) per model from measured score.
- **Wake word:** ≥2 h ambient false-accept count/hour (target ≤1/2 h), near/far false-reject rate, idle CPU/RAM with VAD+ww only. Target ≤5 % of one core and ≤500 MB.
- **Streaming VAD:** differential randomised parity (≥500 seeded cases, varied configs including window 1/3/5, hangover 0–5, min duration 0–0.5 s, boundary lengths) of streaming vs batch cascade with documented lookahead and flush; benchmark CPU per hour of audio.
- **Policy/red-team:** table-driven plus scripted attacks; unsafe-allowed must be 0.
- **Latency/resource:** per-stage timestamps from the turn trace; `/proc` CPU/RSS sampling; capture callback jitter and queue depth; report distributions, not just means.
- **UI:** headless Qt offscreen protocol tests; Wayland smoke test on Niri for floating window, keybind launch, layer panel (if used), confirmation dialog focus.
