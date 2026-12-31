# 03 — Technology Evaluation and Approval Table

Status: Stage 1 (A0) updated with **read-only metadata queried 2026-12-27** under the user-approved scope (PyPI JSON API Option B, Hugging Face model card/API, GitHub release metadata, `ollama.com/library` tags/sizes). **No package, wheel, model, voice, or browser was installed or downloaded.** All recommendations remain proposals pending the approvals in §5; the user's A2/A3/A6 decisions are recorded in §5.0 and `09_open_questions.md`.

## 1. Evaluation criteria

Per layer: local execution, latency, accuracy on the user's own voice/commands, memory, CPU/GPU need, Linux/Wayland (Niri) compatibility, Python 3.13 wheel availability (3.12 fallback), licence (engine **and** model/voice), maintenance activity, integration effort, cost. Selection is provisional until measured in A2–A5 and A7.

## 2. Decision matrix

Legend: ✅ meets need on this machine in principle; ⚠ unknown / must be measured or verified; ❌ incompatible/limiting. "Niri" findings come from `01_current_architecture.md`.

### 2.1 Audio I/O

| Candidate | Local | Latency | Wayland/Niri | Py3.13 | Licence | Integration | Verdict |
|---|---|---|---|---|---|---|---|
| `sounddevice` + PortAudio | ✅ | Low, callback API | ✅ via PipeWire/Pulse (`pipewire-pulse`) | ✅ `sounddevice 0.5.6` `py3-none-any` wheel (0.03 MB, requires >=3.7); PortAudio system pkg already installed (`portaudio 19.7`) | MIT (`sounddevice` `license_expression`), MIT (PortAudio) | Easy; device enumeration, stable-name resolution, callback thread | **Recommended [P0]**, approved in principle for A2 (Q4) pending per-item size confirmation; lazy `voice` extra; measure callback jitter |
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
| faster-whisper (CTranslate2) | ✅ | CPU (AVX-VNNI), no CUDA here | ✅ verified cp313 wheels: `faster-whisper 1.2.1` `py3-none-any` 1.12 MB; `ctranslate2 4.9.5` `cp313` manylinux 30.68 MB; `tokenizers 1.0.1` `cp311-abi3` 1.95 MB (requires >=3.11); `av 19.1.0` `cp312-abi3` 29.63 MB (requires >=3.12); `onnxruntime 1.32.0` `cp313` 27.78 MB; `huggingface-hub 2.8.0` `py3-none-any` 0.87 MB | MIT (engine); `Systran/faster-whisper-base` and `-small` model cards: MIT | Streaming-ish via VAD chunks; int8 CPU; warm model resident | **Recommended [P0]**, approved in principle for A2 (Q4) with Whisper base/small pending per-item size confirmation |
| whisper.cpp | ✅ | CPU, optional Vulkan on Intel iGPU | ✅/⚠ binary or bindings; build needed | MIT | C++ binary, less Python-native, good CPU perf | **Fallback [P1]** |
| Sarvam cloud adapter | ❌ offline; needs network | n/a | ✅ pure HTTP | proprietary/service terms | Optional opt-in only, credentials env/keyring; no audio leaves machine by default | **Optional adapter [P2]** |
| Vosk | ✅ | CPU | ⚠ | Apache 2.0 | Lower accuracy for Indian English commands; streaming | Not primary |

Need en-IN default, optional Hindi/Hinglish, custom vocabulary initial prompt (app names, project names), confidence, partials if supported. Benchmark on user's ~40-command local set (clean/TV+music/distance): WER, intent accuracy, RTF, first-final latency, RSS. Model metadata verified from Hugging Face model cards (2026-12-27, no download):

| Model | Licence | `model.bin` | Other repo files | Total | Status |
|---|---|---|---|---|---|
| `Systran/faster-whisper-base` (sha `ebe41f70…`) | MIT | 145,217,532 B (~138.5 MiB) | config/tokenizer/vocabulary/README/gitattributes ~2.66 MB | 147,886,409 B (~141.0 MiB) | **Approved in principle A2 (Q4)**; await per-item confirmation |
| `Systran/faster-whisper-small` (sha `536b0662…`) | MIT | 483,546,902 B (~461.1 MiB) | config/tokenizer/vocabulary/README/gitattributes ~2.67 MB | 486,215,847 B (~463.7 MiB) | **Approved in principle A2 (Q4)**; await per-item confirmation |

Larger models (distil-large-v3 / large-v3-turbo) were not queried under the approved scope (not in Q4's A2 approval; CPU feasibility doubtful). A2 benchmark picks base vs small on the user's recordings.

### 2.5 TTS

| Candidate | Local | Py3.13 | Licence | Notes | Verdict |
|---|---|---|---|---|---|
| Piper | ✅ | ✅ `piper-tts 1.9.2` `cp39-abi3` manylinux wheel 34.81 MB (requires >=3.9; deps `onnxruntime` 27.78 MB, `pathvalidate 3.3.1` MIT 0.02 MB) | **Engine `GPL-3.0-or-later` (PyPI metadata; earlier MIT assumption corrected)**; **each voice model has its own licence** (some CC0/public domain, some CC-BY-NC, all-rights-reserved) | Fast CPU neural TTS; sentence-chunk streaming possible; medium voices ~60 MiB, high ~109 MiB | **Recommended [P0]**, approved in principle for A2 (Q4) with one voice after licence check; awaits per-item engine GPL + voice approval |
| espeak-ng | ✅ | ✅ system | GPLv3 (engine) | Robotic; low resource; fallback when TTS model unavailable | **Fallback / diagnostic** (check installed) |
| Coqui/XTTS | ✅ | ⚠ heavy | CPML/non-commercial for some models | Slow on CPU, large | Not selected |
| cloud TTS | ❌ | n/a | service terms | Violates local-first default; optional opt-in only | Not now |

Speech renderer must strip markdown, expand numbers/units/paths, never read code/long tables aloud, chunk by sentence, stop ≤300 ms. Licence audit of every voice file before download; record in ADR/approval table.

**Piper voice metadata (Hugging Face `rhasspy/piper-voices`, 2026-12-27; no download).** The repo card says MIT overall, but each voice's `MODEL_CARD` sets its own dataset/voice terms; no `en_IN` voice exists (only `en_GB` and `en_US`):

| Voice | `.onnx` size | Config | Licence from `MODEL_CARD` | Note |
|---|---|---|---|---|
| `en_US-kristin-medium` | 63,531,379 B (60.6 MiB) | 4,968 B | public domain (LibriVox) | Recommended permissive candidate |
| `en_US-joe-medium` | 63,221,984 B (60.3 MiB) | 6,284 B | CC0 | Permissive candidate |
| `en_US-reza_ibrahim-medium` | 63,221,984 B (60.3 MiB) | 6,492 B | CC0 | `fa_IR/en_US`, not Indian English |
| `en_US-ljspeech-high` | 114,199,011 B (108.9 MiB) | 4,970 B | public domain (LJ Speech) | Higher quality, larger |
| `en_GB-alan-medium` | 63,221,984 B (60.3 MiB) | 6,251 B | **all rights reserved, non-commercial** | Excluded for default |
| `en_US-hfc_female`/`hfc_male`, `en_US-ryan-high` | ~60–120 MiB | — | CC BY-NC-SA 4.0 | Excluded (non-commercial) |
| `en_US-lessac-medium` | 63,201,294 B (60.3 MiB) | 4,885 B | external Blizzard 2013 licence linked; not fetched from approved hosts | Treat as unverified/restrictive |

The user's "en-IN only" decision applies to A2 test recordings; because Piper has no `en_IN` voice, the user must choose one of the permissive candidates (or accept another TTS) per-item before any download.

### 2.6 LLM

| Candidate | Local | Niri/OS | Py3.13 | Licence | Notes | Verdict |
|---|---|---|---|---|---|---|
| Ollama (HTTP API, OpenAI-compatible subset) | ✅ | Linux CPU; Intel iGPU support depends on Ollama build/Vulkan | n/a (external binary) | MIT (engine) | Not installed. Model pulls are separate downloads; per-model licences. Easy streaming + tool calls; capability varies by model. | **Recommended local runtime [P0/A3]**, pending approval + measurement |
| Generic OpenAI-compatible endpoint | ✅ | any | ✅ pure HTTP | depends | Covers llama.cpp server, LM Studio, vLLM, etc.; no lock-in | **Required adapter [P0/A3]** |
| Direct llama.cpp bindings | ✅ | ✅ | ⚠ | MIT | More control, more integration work | Fallback runtime |
| Cloud APIs (OpenAI/Anthropic/etc.) | ❌ default | n/a | ✅ | service | Explicit opt-in `allow_listed_providers`; show exactly what is sent; credentials only from env/keyring | Stub adapter only; not needed |

Model size/latency: CPU-only Arrow Lake 14 cores, no CUDA, ~7 GiB available. First-token ≤500 ms is at risk with 3B+ models; select by measured capability-probe score and latency, not reputation. Read-only metadata (2026-12-27; **no LLM downloaded; A3 decision only — waits for A3 per Q7**):

| Candidate | Ollama tag size (`ollama.com/library/.../tags`) | Licence (Hugging Face model card API) | Note |
|---|---|---|---|
| Qwen3 1.7B | `qwen3:1.7b` 1.4 GB | Apache-2.0 (`Qwen/Qwen3-1.7B`) | Small CPU-first candidate |
| Qwen3 4B | `qwen3:4b` 2.5 GB | Apache-2.0 (`Qwen/Qwen3-4B`) | Larger candidate |
| Llama 3.2 3B | `llama3.2:3b-instruct-q4_K_M` 2.0 GB | `llama3.2` community licence (gated `meta-llama/Llama-3.2-3B-Instruct`) | Terms review required |
| Gemma 3 4B | `gemma3:4b-it-q4_K_M` 3.4 GB | Gemma terms (gated `google/gemma-3-4b-it`) | Terms review required |
| Phi-4-mini 3.8B | `phi4-mini:3.8b-q4_K_M` 2.5 GB | MIT (`microsoft/Phi-4-mini-instruct`) | Perceptive candidate; verify tool-calling |

Ollama latest GitHub release metadata: `v0.40.26` (2026-12-24). Smaller `qwen3:0.6b` 523 MB is also listed. Capability probe chooses native tool calls vs schema-constrained JSON vs prompted JSON with validator and bounded retry, scored per model on the scenario suite.

### 2.7 Desktop automation / browser / sandbox

| Layer | Candidates | Niri audit result | Verdict |
|---|---|---|---|
| App launch | `.desktop` via `gtk-launch`/`gio launch`, `xdg-open` | present | **Primary semantic [P0]**; no `shell=True`; parse desktop files with stdlib |
| Media | MPRIS D-Bus (`playerctl` present; or direct D-Bus) | MPRIS daemon activatable; no active player at audit | **Primary [P0]** |
| Notifications | `org.freedesktop.Notifications` (quickshell daemon present) | present | **Primary [P0]** |
| Clipboard | `wl-paste`/`wl-clipboard` (Wayland data-control) | present | **Primary [P0]**; content untrusted |
| Compositor control | `niri msg` (workspaces/windows/focus/actions), niri config binds | present, JSON output | **Primary Niri-specific adapter [P0]**; not available on other compositors |
| Accessibility | AT-SPI over D-Bus (bus present, niri a11y manager); system Python 3.14 has `gi`+`Atspi`; 3.13 venv lacks `gi` | bus present, **functional element access unverified** | **Primary for named UI elements [P1/A4]**, run as an **out-of-process helper using system Python `/usr/bin/python3` (not the venv)** per ADR-0021/user decision; coverage measured per app |
| Screenshots | `grim` (+ `slurp` for region); portal `Screenshot` fallback | `grim`/`slurp` present; portal advertises Screenshot v2 (unverified) | **grim primary [P0]**; confirmation + retention rules |
| OCR | Tesseract 5.5.5 + eng data | present | **A8 [P1]**; screenshots are untrusted content |
| Synthetic input | libei/RemoteDesktop portal, `ydotool` (uinput), X11 `xdotool` | portal advertises RemoteDesktop v2 (backend likely limited, unverified); ydotool absent but `/dev/uinput` is rw for user; xdotool unsuitable for native Wayland | **No evdev helper for PTT (Q5)**; any synthetic input for desktop tools is [P1/A4/A7] and needs separate approval; portal evaluate; X11 tools excluded |
| Window management | `wmctrl` (X11 only) | present but XWayland-only | Not used for native windows |
| Sandbox | bubblewrap; `systemd-run --user --scope` | bwrap 0.13.1 works; user scope works; Landlock present | **bwrap [P0]**; fallback systemd-run with hardening; no shell |
| Browser | Playwright + Chromium, isolated profile, no user profile/sessions, per-domain allowlist, downloads sandboxed | not installed | **A4 [P1]**, approval required (large download); Chromium is untrusted content source |
| Fuzzy app matching | app registry from `.desktop` + installed packages/aliases | n/a | [P0/A4]; ask to disambiguate if multiple plausible |

Global hotkeys: Niri native keybinds (spawn client) are the only **confirmed** mechanism; no key-release action. `GlobalShortcuts` portal is advertised (v2) but backend functionality under Niri is unverified; test in A2/A7. Tray: no StatusNotifier host currently; do not depend on a tray icon — use layer-shell panel/quickshell integration (user already runs quickshell) or floating window + notifications. UI confirmation dialogs must be focusable even if not always-on-top.

### 2.8 UI

| Candidate | Wayland/Niri | Py3.13 | Licence | Notes | Verdict |
|---|---|---|---|---|---|
| PySide6 (Qt6) | Qt6 Wayland installed; floating window via Niri window rule; layer-shell needs extra lib/extension | ✅ `PySide6 6.12.1` meta: `Essentials` 84.59 MB + `Addons` 59.36 MB + `WebEngine` 117.04 MB + `Pdf` 2.85 MB + `shiboken6` 0.30 MB (~264 MB wheels; `cp310-abi3` manylinux_2_34 x86_64; requires `<3.16,>=3.10`) | `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only` | Rich widgets, dialogs, tray (no host), testable with `QT_QPA_PLATFORM=offscreen` | **A6 spike candidate** alongside Quickshell, over same socket protocol; install only after spike decision/approval |
| Quickshell (QML) panel | Already running, layer-shell works on Niri (observed `quickshell` layer surfaces) | n/a (QML) | verify | Best overlay/panel integration, but couples to user's shell and QML | **A6 spike candidate**; do **not** touch user's config without separate approval |
| Textual (TUI) | terminal | ✅ pure Python | MIT | Easy, testable, no Wayland issues | **Recommended fallback/TUI [P1]**; CLI REPL is A1 baseline |
| GTK4 + gtk4-layer-shell | layer-shell works; package not installed | PyGObject issue in venv (system python only) | LGPL | Adds C deps | Not primary |
| Electron/Tauri | heavy | n/a | MIT | unnecessary | Reject |

### 2.9 Memory, secrets, D-Bus, sandbox libs

| Need | Choice | Fallback | Notes |
|---|---|---|---|
| Memory store | stdlib `sqlite3` + FTS5, WAL, file 0600 | none needed | Verify FTS5 compiled in local Python (check in A1); no embedding dependency initially |
| D-Bus | `jeepney 0.9.0` (pure Python, asyncio; 0.05 MB MIT) | `dbus-next 0.2.3` (pure Python; 0.06 MB MIT) | Both have `py3-none-any` wheels for 3.13/3.12 (verified 2026-12-27); A4+ proposal. AT-SPI itself uses the system-Python helper per ADR-0021, not a venv D-Bus client. |
| Secrets | `keyring` + Secret Service (gnome-keyring running) | env vars / `secret-tool` subprocess | Never TOML/logs; `secret-tool` already installed |
| Sandbox | `bubblewrap` (installed) | `systemd-run --user` | Landlock available but not needed initially |
| Validation/schema | stdlib dataclasses + explicit validators for A1; JSON-Schema-compatible tool schemas | optional `jsonschema`/`pydantic` only if approved | Keeps A1 dependency-free [P0] |
| Audio DSP | existing numpy/scipy + sounddevice | `pw-record` | No new DSP package |

## 3. Python wheel compatibility matrix (VERIFIED — metadata queried 2026-12-27)

Read-only metadata was queried via Option B (PyPI JSON API), Hugging Face API/model cards, GitHub release API, and `ollama.com/library/<model>/tags` only. **Nothing was installed or downloaded.** Versions are what those endpoints reported on 2026-12-27. Wheel sizes are the Linux x86_64 manylinux (or `none-any`) files; abi3 wheels apply to newer CPython including 3.13/3.12 as indicated.

| Candidate | Purpose | Version | Py3.13 wheel | Py3.12 wheel | Linux x86_64 wheel size | Licence (engine) | Notes / fallback |
|---|---|---|---|---|---|---|---|
| faster-whisper | STT | 1.2.1 | ✅ `py3-none-any` | ✅ `py3-none-any` | 1.12 MB | MIT | requires >=3.9; deps ctranslate2, huggingface-hub, tokenizers, onnxruntime, av, tqdm |
| ctranslate2 | STT runtime | 4.9.5 | ✅ `cp313-cp313-manylinux...` | ✅ `cp312-cp312-manylinux...` | 30.68 MB | MIT | requires >=3.9; deps numpy, pyyaml |
| tokenizers | STT tokenizer | 1.0.1 | ✅ `cp311-abi3-manylinux...` | ✅ `cp311-abi3-manylinux...` | 1.95 MB | Apache-2.0 | requires >=3.11; dep huggingface-hub |
| onnxruntime | STT / Piper / openWakeWord | 1.32.0 | ✅ `cp313-cp313-manylinux_2_28_x86_64` | ✅ `cp312-cp312-manylinux_2_28_x86_64` | 27.78 MB | MIT | requires >=3.11 |
| openwakeword | wake word | 0.6.0 | ✅ `py3-none-any` | ✅ `py3-none-any` | 0.06 MB | Apache-2.0 | pure wheel, but Linux requires `tflite-runtime<3,>=2.8`; PyPI `tflite-runtime 2.14.0` published **no wheel** for cp313/cp312 (sdist only) → **A7 risk, verify before install** |
| piper-tts | TTS | 1.9.2 | ✅ `cp39-abi3-manylinux...` | ✅ `cp39-abi3-manylinux...` | 34.81 MB | **GPL-3.0-or-later** | requires >=3.9; deps onnxruntime, pathvalidate (MIT, 0.02 MB) |
| PySide6 | UI | 6.12.1 | ✅ `cp310-abi3-manylinux_2_34_x86_64` | ✅ `cp310-abi3-manylinux_2_34_x86_64` | ~264.14 MB total (meta 0.00 + Essentials 84.59 + Addons 59.36 + WebEngine 117.04 + Pdf 2.85 + shiboken6 0.30) | `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only` | requires `<3.16,>=3.10`; A6 spike only; install Essentials/Addons vs full meta is a decision point |
| sounddevice | capture | 0.5.6 | ✅ `py3-none-any` | ✅ `py3-none-any` | 0.03 MB | MIT | requires >=3.7; deps cffi (MIT-0 0.22 MB), numpy; PortAudio system pkg 19.7 installed |
| playwright | browser | 1.66.1 | ✅ `py3-none-manylinux1_x86_64` | ✅ `py3-none-manylinux1_x86_64` | 54.77 MB | Apache-2.0 | requires >=3.10; dep greenlet 3.5.6 cp313/cp312 0.62 MB (`MIT AND PSF-2.0`); Chromium browser download not fetched (size verify) |
| jeepney | D-Bus | 0.9.0 | ✅ `py3-none-any` | ✅ `py3-none-any` | 0.05 MB | MIT | pure Python; requires >=3.7 |
| dbus-next | D-Bus fallback | 0.2.3 | ✅ `py3-none-any` | ✅ `py3-none-any` | 0.06 MB | MIT | pure Python |
| keyring | secrets | 25.7.0 | ✅ `py3-none-any` | ✅ `py3-none-any` | 0.04 MB | MIT | deps on Linux: SecretStorage 3.5.0 BSD-3-Clause 0.02 MB, jeepney 0.05 MB; lazy optional in A1 |
| av | STT media dep | 19.1.0 | ✅ `cp312-abi3-manylinux_2_28_x86_64` | ✅ `cp312-abi3-manylinux_2_28_x86_64` | 29.63 MB | BSD-3-Clause | requires >=3.12 |
| huggingface-hub | STT dep | 2.8.0 | ✅ `py3-none-any` | ✅ `py3-none-any` | 0.87 MB | Apache-2.0 | requires >=3.10; pulls hf-xet 4.42 MB Apache-2.0, httpx2 0.10 MB BSD-3-Clause, click 0.13 MB, filelock 0.25 MB MIT, fsspec 0.22 MB, tqdm 0.08 MB MPL-2.0 AND MIT, etc. |
| numpy | existing REI dep | 2.5.5 | ✅ `cp313-cp313-manylinux_2_27_x86_64` | ✅ `cp312-cp312-manylinux_2_27_x86_64` | 15.71 MB (cp313) | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | latest requires >=3.12; already present in repo venv; Python 3.11 users need an older numpy 2.x pin |
| scipy | existing REI dep | 1.18.1 | ✅ `cp313-cp313-manylinux_2_27_x86_64` | ✅ `cp312-cp312-manylinux_2_27_x86_64` | 35.31 MB (cp313) | BSD-3-Clause (bundles OpenBLAS/LAPACK/GCC runtime notices) | latest requires >=3.12; already present |
| soundfile | existing REI dep | 0.14.0 | ✅ `py2.py3-none-any` | ✅ `py2.py3-none-any` | 0.03 MB | BSD-3-Clause | already present |
| webrtcvad-wheels | existing REI dep | 2.0.14.post1 | ✅ `cp313-cp313-manylinux2014_x86_64` | ✅ `cp312-cp312-manylinux2014_x86_64` | 0.08 MB | MIT | already present; requires >=3.10 |
| textual | optional TUI | 8.2.8 | ✅ `py3-none-any` | ✅ `py3-none-any` | 0.73 MB | MIT | optional fallback UI, not needed for A1 |
| pyatspi / PyGObject | AT-SPI | n/a (not in venv) | **not used in venv** | n/a | — | LGPL | A4 uses out-of-process helper launched with system `/usr/bin/python3` (3.14 has `gi`+`Atspi`) per ADR-0021; not installed in venv |

**Fallback policy:** keep `requires-python >=3.11` for the VAD core (user decision Q3). The metadata shows cp313-compatible x86_64 wheels for all A2/A3 candidates (`sounddevice`, `faster-whisper` + dependency chain, `piper-tts`, Ollama is an external binary), so a single Python 3.13 assistant environment remains viable for A2. If a later package lacks cp313 wheels (currently `tflite-runtime` for openWakeWord on Linux is the main risk in A7), uv can maintain a separate Python 3.12 environment for assistant-only extras (3.12.15 installed locally) per package, leaving the VAD core on its existing compatibility range. Trade-offs: two interpreters, more disk, extra test matrix. Decision deferred until that package is actually proposed.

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

## 5. Approval Table (A2 approved in principle; per-item confirmation still required)

Metadata was verified 2026-12-27. **No package, model, voice, or browser has been installed or downloaded.** Sizes come from the metadata in §3 and model card/tree APIs; entries marked `verify` were not queried under the approved scope (do not treat estimates as facts). "Offline afterwards" = usable with network disabled once installed/downloaded.

### 5.0 Resolved scope (user decisions, 2026-12-27)

- **A2 approved in principle (Q4):** `sounddevice`, `faster-whisper`, Whisper base and small, and one Piper voice after licence check — separate per-item approval and sizes shown first. No installs/downloads have happened yet.
- **A3 only (Q7):** Ollama + OpenAI-compatible adapter, CPU-first; iGPU evaluation only after CPU baseline. No Ollama/LLM download until A3.
- **A7 (Q6/Q8):** half-duplex default; AEC configuration is a separate approval in A7; wake word prototype with a pretrained phrase; custom "Hey REI" deferred to A7.
- **Activation (Q5):** Niri keybind PTT toggle; print the config snippet for the user to add; no edits to `~/.config/niri`; no evdev helper.
- **UI (A6/Q5):** short spike comparing PySide6 vs Quickshell over the socket protocol; no touching the user's Quickshell config without separate approval.
- **AT-SPI (A4):** out-of-process helper run with system `/usr/bin/python3` (3.14), not the venv.
- **Metadata scope (Q1):** read-only metadata only; no file bodies >1 MB; no downloads/installs. Completed for this table.

### 5.1 System packages (pacman/AUR)

| Package | Purpose | Size | RAM/VRAM | Licence | Source | Install name | Offline afterwards | Priority / status |
|---|---|---|---|---|---|---|---|---|
| ydotool | synthetic input via uinput | verify | negligible | GPL-2.0 (verify) | Arch/AUR | `ydotool` | ✅ | **Not planned** (Q5: no evdev helper) |
| ollama | local LLM server | verify (GitHub release metadata: `v0.40.26`, 2026-12-24) | 2–5 GB RSS with model | MIT | Arch extra / AUR | `ollama` (or CPU-only variant) | ✅ | A3 approval pending; CPU-first |
| gtk4-layer-shell or LayerShellQt | overlay support if needed | verify | negligible | LGPL/MIT | AUR/Arch | verify | ✅ | [P2] optional |
| python-gobject / at-spi2-core | already installed for system Python 3.14 | installed | — | LGPL | — | — | ✅ | no action; A4 helper uses `/usr/bin/python3`, not venv |
| tesseract, grim, slurp, playerctl, wl-clipboard, bwrap, ffmpeg, portaudio, gnome-keyring, secret-tool | already installed | — | — | — | — | — | ✅ | no action |

### 5.2 Python packages (pip/uv; extras `voice`, `llm`, `desktop`, `ui`, `dev`)

| Package | Extra | Purpose | Size (Linux x86_64 wheel metadata) | RAM/VRAM | Licence | Source | Install name | Offline afterwards | Priority / status |
|---|---|---|---|---|---|---|---|---|---|
| sounddevice | voice | audio capture/playback | 0.03 MB (+ cffi 0.22 MB, numpy 15.71 MB) | <50 MB | MIT | PyPI | `sounddevice` | ✅ | **Approved in principle A2 (Q4)**; per-item confirmation before install |
| faster-whisper (+ ctranslate2, tokenizers, av, huggingface-hub, onnxruntime, tqdm) | voice | STT | 1.12 MB + ctranslate2 30.68 + tokenizers 1.95 + av 29.63 + onnxruntime 27.78 + huggingface-hub 0.87 (+hf-xet 4.42, etc.) + tqdm 0.08 MB | 0.5–2 GB RSS + model | MIT engine; deps MIT/Apache-2.0/BSD-3-Clause (§3) | PyPI | `faster-whisper` | ⚠ model cache must be pre-populated; then offline | **Approved in principle A2 (Q4)**; per-item confirmation before install |
| onnxruntime | voice | faster-whisper / Piper / openWakeWord runtime | 27.78 MB | ~100–300 MB | MIT | PyPI | `onnxruntime` | ✅ | A2 transitive approval in principle; A7 separate |
| openwakeword | voice | wake word | 0.06 MB; Linux dep `tflite-runtime 2.14.0` has **no cp313/cp312 wheel** (sdist only, published as `2.14.0`) | small | Apache-2.0 | PyPI | `openwakeword` | ✅ (models verify) | A7; resolve `tflite-runtime` wheel risk before proposing install |
| piper-tts | voice | TTS engine | 34.81 MB + pathvalidate 0.02 MB + onnxruntime 27.78 MB | small + voice | **GPL-3.0-or-later** (engine) | PyPI | `piper-tts` | ⚠ voice files must be local; then ✅ | **Approved in principle A2 (Q4)** with one voice after licence check; engine GPL + voice choice await per-item confirmation |
| PySide6 | ui | desktop client | `Essentials` 84.59 + `Addons` 59.36 MB (~144 MB); full meta adds `WebEngine` 117.04 + `Pdf` 2.85 + `shiboken6` 0.30 MB (~264 MB total) | 200–400 MB | `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only` | PyPI | `PySide6` (or Essentials+Addons) | ✅ | A6 spike only; wait for spike decision + approval |
| playwright (+ Chromium download) | desktop | isolated browser | 54.77 MB + greenlet 0.62 MB; Chromium download ~150–400 MB `verify` | 300–600 MB | Apache-2.0 / Chromium BSD | PyPI + CDN | `playwright` then `playwright install chromium` | ✅ after browser present; downloads blocked by policy otherwise | [P1/A4], not approved |
| jeepney (or dbus-next) | core/desktop | D-Bus client | 0.05 MB (dbus-next 0.06 MB) | tiny | MIT | PyPI | `jeepney` | ✅ | [P0/A4] not approved yet |
| keyring | core | Secret Service access | 0.04 MB (+ SecretStorage 0.02 MB BSD-3-Clause + jeepney 0.05 MB) | tiny | MIT | PyPI | `keyring` | ✅ | lazy optional import in A1; **not installed** |
| jsonschema or pydantic | optional | schema validation | not queried (not needed in A1) | small | MIT/BSD | PyPI | optional | ✅ | only if stdlib validators insufficient |
| textual | ui | TUI client | 0.73 MB | small | MIT | PyPI | `textual` | ✅ | optional fallback; not needed for A1 |

### 5.3 Models / voices / assets (download only after approval; nothing downloaded)

| Asset | Purpose | Size on disk | RAM/VRAM | Licence | Source | Priority / status |
|---|---|---|---|---|---|---|
| `Systran/faster-whisper-base` (sha `ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66`) | STT | `model.bin` 145,217,532 B (~138.5 MiB); total repo files 147,886,409 B (~141.0 MiB) | CPU int8; 0.5–2 GB | MIT | Hugging Face | **Approved in principle A2 (Q4)**; per-item confirmation before download |
| `Systran/faster-whisper-small` (sha `536b0662742c02347bc0e980a01041f333bce120`) | STT | `model.bin` 483,546,902 B (~461.1 MiB); total repo files 486,215,847 B (~463.7 MiB) | CPU int8; 0.5–2 GB | MIT | Hugging Face | **Approved in principle A2 (Q4)**; per-item confirmation before download |
| Piper voice (one, after licence check) | TTS | `en_US-kristin-medium` 63,531,379 B (60.6 MiB) + 4,968 B config, public domain; `en_US-joe-medium` 63,221,984 B (60.3 MiB) + 6,284 B, CC0; `en_US-reza_ibrahim-medium` 63,221,984 B (60.3 MiB) + 6,492 B, CC0 (`fa_IR/en_US`); `en_US-ljspeech-high` 114,199,011 B (108.9 MiB) + 4,970 B, public domain | small | per-voice card (above); repo overall MIT; **no `en_IN` voice exists** | Hugging Face `rhasspy/piper-voices` | **A2 approved in principle**, but user must choose voice; per-item confirmation; avoid non-commercial/restrictive voices |
| openWakeWord pretrained phrase model(s) | prototyped wake word | verify | small | verify per model | openWakeWord release | A7 (Q8: pretrained phrase prototype) |
| Custom "Hey REI" model (training + dataset) | desired wake word | verify | small | training data licence to choose | local training; requires approval | A7 deferred (Q8) |
| Qwen3 1.7B (`qwen3:1.7b`) | LLM candidate | 1.4 GB (Ollama tag) | 1.5–3 GB RSS | Apache-2.0 (`Qwen/Qwen3-1.7B`) | Ollama library / HF | A3, approval pending; CPU-first |
| Qwen3 4B (`qwen3:4b`) | LLM candidate | 2.5 GB | 2–4 GB RSS | Apache-2.0 (`Qwen/Qwen3-4B`) | Ollama library / HF | A3, approval pending |
| Llama 3.2 3B (`llama3.2:3b-instruct-q4_K_M`) | LLM candidate | 2.0 GB | 2–4 GB RSS | `llama3.2` community licence (gated) | Ollama library / HF | A3, terms review required |
| Gemma 3 4B (`gemma3:4b-it-q4_K_M`) | LLM candidate | 3.4 GB | 2–4 GB RSS | Gemma terms (gated) | Ollama library / HF | A3, terms review required |
| Phi-4-mini 3.8B (`phi4-mini:3.8b-q4_K_M`) | LLM candidate | 2.5 GB | 2–4 GB RSS | MIT (`microsoft/Phi-4-mini-instruct`) | Ollama library / HF | A3, approval pending; verify tool calling |
| LLM optional larger 7–8B Q4 | best quality | verify (~4–6 GB) | 5–7 GB RSS (tight on 14 GB) | verify | Ollama registry | [P2] |
| Tesseract `eng` data | OCR | installed | small | Apache-2.0 | already installed | A8 |
| Playwright Chromium | browser | verify (~150–400 MB) | 300–600 MB | BSD-style | Playwright CDN | [P1/A4] |

No package or model is to be downloaded in Stage 1/A1. Digital microphones, AEC configuration and PipeWire echo-cancel module loading are also proposed changes (no download) and need approval before modification; AEC is deferred to A7. The Niri PTT keybind snippet is printed by the agent for the user to add manually; `~/.config/niri` is not edited.

## 6. Measurement plans (run only after approval)

- **Wheel matrix (completed 2026-12-27, read-only metadata):** results in §3; record cp313/cp312 wheel tags, versions, licences, sizes. No installs performed.
- **STT:** on the ~40 local recordings (clean / TV+music / distance), measure WER, command intent accuracy, RTF (audio seconds / decode seconds), first-partial and final latency, peak RSS, cold vs warm model load. Acceptance target: intent accuracy ≥95 % on the recorded set (goal), report WER honestly per condition.
- **TTS:** time-to-first-audio for sentence chunk 1, real-time factor, stop latency, RSS, voice licence audit. Acceptance: first audio ≤300 ms after first sentence text; stop ≤300 ms.
- **LLM + capability probe:** per candidate model, scenario suite (≥50 tasks, growing): tool-selection accuracy, argument accuracy, task success, over-asking, wrongly-refused, unsafe-allowed (must be 0), injection resistance, first-token latency, tokens/s, RSS/VRAM on this CPU/iGPU. Choose strategy (native tools / JSON schema / prompted JSON) per model from measured score.
- **Wake word:** ≥2 h ambient false-accept count/hour (target ≤1/2 h), near/far false-reject rate, idle CPU/RAM with VAD+ww only. Target ≤5 % of one core and ≤500 MB.
- **Streaming VAD:** differential randomised parity (≥500 seeded cases, varied configs including window 1/3/5, hangover 0–5, min duration 0–0.5 s, boundary lengths) of streaming vs batch cascade with documented lookahead and flush; benchmark CPU per hour of audio.
- **Policy/red-team:** table-driven plus scripted attacks; unsafe-allowed must be 0.
- **Latency/resource:** per-stage timestamps from the turn trace; `/proc` CPU/RSS sampling; capture callback jitter and queue depth; report distributions, not just means.
- **UI:** headless Qt offscreen protocol tests; Wayland smoke test on Niri for floating window, keybind launch, layer panel (if used), confirmation dialog focus.
