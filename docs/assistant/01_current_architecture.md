# 01 — Current Architecture Audit (Stage 1)

Date: 2026-12-22. Read-only audit. No installs, no downloads, no network, no Git writes.

## 1. Repository state

Command:

```fish
git status --short --branch
git log --oneline -5
git rev-parse HEAD
```

Observed output:

```text
## main...origin/main
 M configs/ava_speech_subset.json
 M scripts/evaluate_vad.py
 M scripts/experiment_vad.py
 M src/rei/evaluation/stats.py
 M tests/test_scripts_compat.py
?? configs/tuning_protocol_ava_dev.json
?? scripts/ava_prepare.py
?? scripts/compare_reports.py
?? src/rei/evaluation/alignment.py
?? src/rei/evaluation/analysis.py
?? src/rei/evaluation/baselines.py
?? src/rei/evaluation/cache.py
?? src/rei/evaluation/datasets/ava_acquire.py
?? src/rei/evaluation/datasets/ava_adapter.py
?? src/rei/evaluation/tuning.py
?? tests/test_ava_acquire.py
?? tests/test_m3_evaluation.py
```

- Branch: `main`, HEAD `8e5bc1cec902f6b8cae3e369dc88b42300e05a06` ("Implement Milestone 2 evaluation framework and AVA-Speech metadata ingestion").
- The working tree is dirty with in-progress AVA-Speech / evaluation work (modified files under `configs/`, `scripts/`, `src/rei/evaluation/`, `tests/`; untracked evaluation modules/tests and `configs/tuning_protocol_ava_dev.json`). All of it is treated as protected user work and was read-only.
- `docs/` exists and is empty. `notebooks/` exists and is empty. `README.md` is 0 lines.
- No `.github/` CI configuration. No `LICENSE` file. `.gitignore` ignores `.venv/`, caches, `data/raw/*`, `data/processed/*`, `data/labels/*`, `data/metadata/*`, `data/local/`, `outputs/{segments,figures,reports,benchmarks}/*` — **note `docs/` and `src/rei/assistant/` are not ignored**, so new assistant deliverables/sources will be visible to Git as untracked. `outputs/benchmarks/` is ignored yet tracked files exist there.
- `data/local/` and `data/metadata/` contain local AVA/FSDD artefacts (not read beyond directory listing). `data/local/heldout_ledger.jsonl` is referenced by `src/rei/evaluation/guard.py`; it was not opened.

## 2. Package metadata (`pyproject.toml`)

| Field | Value |
|---|---|
| name / version | `rei-vad` / `0.1.0` |
| requires-python | `>=3.11` (NOT 3.13; ruff `target-version = "py311"`) |
| runtime deps | `numpy>=2.0`, `scipy>=1.14`, `soundfile>=0.13`, `webrtcvad-wheels>=2.0.14.post1` |
| dev group | `pytest>=9.2.0`, `ruff>=0.17.6` |
| build backend | setuptools>=75 (`src/` layout) |
| pytest config | `testpaths = ["tests"]`, `pythonpath = ["src"]`, `addopts = "-ra"`, markers `realdata`, `slow` |
| ruff config | line-length 88, target py311; no lint rule selection beyond default E/F |
| extras | **none** (`voice`, `llm`, `desktop`, `ui`, `dev` do not exist yet) |
| entry points | **none** (`[project.scripts]` absent; `src/rei/cli.py:main` is reachable only via `scripts/run_vad.py` or `python -m` with an adapter that does not exist) |

Environment versions from the audit:

```text
python --version -> Python 3.14.10
uv --version     -> uv 0.13.5 (x86_64-unknown-linux-gnu)
.venv/bin/python --version -> Python 3.13.17
```

Installed in `.venv` (`uv pip list --offline`):

```text
cffi 2.1.1, iniconfig 2.3.1, numpy 2.5.5, packaging 26.4, pluggy 1.7.0,
pycparser 3.12, pygments 2.21.0, pytest 9.2.0, rei-vad 0.1.0 (editable),
ruff 0.17.6, scipy 1.18.1, soundfile 0.14.0, typing-extensions 4.16.0,
webrtcvad-wheels 2.0.14.post1
```

Locally installed Pythons (`uv python list --only-installed`): 3.12.15, 3.13.17, 3.14.10. `uv.lock` (revision 5) is present.

## 3. Baseline test and lint results

Commands run offline to guarantee no network access:

```fish
uv run --offline python -m pytest -q
uv run --offline ruff check .
```

Observed output:

```text
........................................................................ [ 39%]
........................................................................ [ 79%]
.....................................                                    [100%]
181 passed in 9.56s

All checks passed!
```

`181 tests collected in 0.97s` (no skipped tests in this environment). Baseline is green; every milestone must preserve this.

## 4. Source tree and modules

`src/rei/` (~7.3k lines of Python; `tests/` ~3.2k lines, 33 test files):

| Package | Files | Role / public surface |
|---|---|---|
| `rei.audio` | `io.py`: `AudioData`, `load_audio`; `framing.py`: `AudioFrame`, `frame_audio`; `normalize.py`: `to_mono`, `normalize_audio`; `resample.py`: `resample_audio`; `preprocessing.py`: `ProcessedAudio`, `preprocess_audio` | File loading (libsndfile), mono conversion, peak normalization, polyphase resampling, fixed framing |
| `rei.engines` | `base.py`: `BaseVAD` (ABC, `predict(frames: list[AudioFrame]) -> list[bool]`); `energy.py`: `frame_rms_db`, `EnergyVAD` (`.score()`, `.predict()`); `webrtc.py`: `WebRTCVAD` (`.predict()`, `VALID_SAMPLE_RATES`, `VALID_FRAME_DURATIONS`) | Batch VAD engines |
| `rei.postprocessing` | `smoothing.py`: `smooth_predictions`; `hangover.py`: `apply_hangover`; `segments.py`: `SpeechSegment`, `extract_segments` | Batch smoothing/hangover/segment extraction |
| `rei.pipeline` | `runner.py`: `VADResult`, `run_vad`, `run_energy_vad` | File-in → `VADResult` batch orchestration |
| `rei.evaluation` | `evaluator.py`, `metrics.py`, `intervals.py`, `alignment.py`, `analysis.py`, `baselines.py`, `cache.py`, `diagnostics.py`, `guard.py`, `provenance.py`, `reporting.py`, `segments.py`, `stats.py`, `tuning.py`, `datasets/*` | Reproducible VAD evaluation, held-out split guard, append-only ledger, reporting. **Protected — do not modify.** |
| `rei.cli` | `cli.py`: `build_parser`, `result_to_dict`, `main` | `rei <audio> [--engine ...]` file VAD CLI |
| `scripts/` | `run_vad.py`, `evaluate_vad.py`, `experiment_vad.py`, `bench_evaluation.py`, `make_golden_vectors.py`, `ava_prepare.py`, `compare_reports.py` | Thin CLI/benchmark drivers |
| `tests/` | 33 files incl. `test_evaluation_guard.py`, `test_scripts_compat.py`, `tests/golden/evaluation_kernels.json` | Unit/integration tests for all of the above |

No `rei.assistant` package exists yet. No module under `src/rei/` currently imports `rei.assistant`.

## 5. Reusable public APIs (for the assistant)

Directly reusable without modification:

- `rei.audio.framing.AudioFrame`, `frame_audio` — canonical frame representation/timing for parity tests.
- `rei.engines.energy.EnergyVAD`, `frame_rms_db`, `rei.engines.webrtc.WebRTCVAD` — per-frame `predict`/`score` semantics; usable one frame at a time by a streaming wrapper (the list API accepts length-1 lists).
- `rei.postprocessing.smoothing.smooth_predictions`, `hangover.apply_hangover`, `segments.extract_segments`, `SpeechSegment` — the batch reference semantics the streaming cascade must match.
- `rei.pipeline.runner.run_vad` / `VADResult` — the batch oracle for differential parity tests (tests only).
- `rei.audio.normalize.to_mono`, `normalize_audio`, `resample_audio`, `preprocess_audio` — usable on complete utterances for batch tools/tests, **not** on a live stream (see limits).
- `rei.evaluation.metrics` etc. — available to offline evaluation tooling, but the assistant runtime should not import the evaluation package (keeps runtime light and avoids held-out/ledger coupling). Proposed as a rule in the import-boundary test.
- `scripts/run_vad.py` demonstrates the existing CLI invocation pattern; `rei.cli.main` must remain unchanged.

## 6. Architectural limits found (evidence)

1. **Batch/file-only input.** Every entry point loads a whole file via `soundfile.read` (`audio/io.py:load_audio`); `run_vad(file_path, ...)` takes a path. There is no capture, device, ring buffer, or streaming entry point.
2. **Batch-only VAD interface.** `BaseVAD.predict` takes `list[AudioFrame]` and returns a list; `WebRTCVAD` constructs `webrtcvad.Vad` per instance but is stateless per frame, and `EnergyVAD` is per-frame. A length-1 streaming wrapper is feasible, but no stateful API exists.
3. **Non-causal pipeline stages.**
   - `preprocess_audio` calls `normalize_audio` with the **global peak of the entire file** (`audio/normalize.py`, `audio/preprocessing.py`). A live stream cannot know the future peak; exact batch parity including this stage is mathematically impossible causally.
   - `resample_poly` (`audio/resample.py`) is a full-signal FIR polyphase filter; streaming requires stateful chunked resampling or resampling in PipeWire before capture.
   - `smooth_predictions` is a **centred** majority filter (`radius = window_size // 2`): lookahead of `r = (window_size - 1) / 2` frames. It truncates windows at sequence boundaries (edge behaviour must be replicated at flush).
   - `extract_segments(min_duration=M)` is **non-causal**: whether a speech segment's frames are kept depends on the segment reaching `M` seconds; short segments are dropped retroactively. Needs lookahead up to `ceil(M / frame_ms)` frames.
   - `frame_audio` drops the final partial frame (`range(0, len - frame_length + 1, hop)`); flush semantics must replicate this.
   - `apply_hangover` is causal (no lookahead) but extends speech by `hangover_frames`; default runner params are `smoothing_window=1`, `hangover_frames=0`, `min_segment_duration=0.0` (so default lookahead is 0, but tunable configs can create lookahead).
4. **No configuration system.** No TOML loading, env layering, XDG paths, or secret handling. `run_vad` parameters are defaults passed by callers.
5. **No daemon/IPC/state.** No asyncio code, no event bus, no state machine, no socket server, no cancellation tokens, no structured logging/observability.
6. **No persistence.** No SQLite, audit log, memory store, or keyring integration.
7. **CLI is single-purpose.** `rei.cli.build_parser` is VAD-only; no subcommand group and no console entry point. A separate `rei-assistant` console script can be added without touching `rei`.
8. **Packaging gaps.** No extras, no dependency pins for assistant stack, no README/LICENSE, Python target inconsistent (`>=3.11` / ruff py311 vs stated 3.13 target and 3.13 venv).
9. **Dev environment constraints.** System Python 3.14.10 has PyGObject/Atspi (`/usr/bin/python3 -c "import gi; ... Atspi"` succeeded), but the 3.13 `.venv` does not (`ModuleNotFoundError: No module named 'gi'`). None of the candidate assistant packages are installed in either Python 3.12 or 3.13 (all `ModuleNotFoundError`), and no candidate wheels are in the local uv cache (offline dry-runs failed with "Packages were unavailable because the network was disabled").

## 7. Protected surface (must stay untouched)

- `src/rei/evaluation/` (including `guard.py`, ledger handling, tuning, datasets, stats, alignment).
- `configs/tuning_protocol_ava_dev.json`, `configs/ava_speech_subset.json` and any tuning protocol.
- Data under `data/` (`raw`, `processed`, `metadata`, `labels`, `local` incl. held-out ledger/locks).
- `tests/golden/` and golden vectors; existing VAD engines, pipeline, postprocessing, CLI flags, and existing tests.
- The currently dirty/untracked AVA work in Git.

## 8. Environment audit (observed)

### 8.1 Session, OS, hardware

```text
SESSION: wayland | DESKTOP: Niri | WAYLAND: wayland-1 | DISPLAY: :1
Linux laplace 7.3.7-2-cachyos #1 SMP PREEMPT_DYNAMIC Thu, 03 Dec 2026 10:41:20 +0000 x86_64 GNU/Linux
NAME="CachyOS Linux"; PRETTY_NAME="CachyOS"; ID=cachyos; ID_LIKE=arch
```

- CPU: `Intel(R) Core(TM) Ultra 5 225H`, 14 CPUs, max 4.9 GHz, flags include `avx2`, `avx_vnni`, `vaes`, `vpclmulqdq`, **no AVX-512**. 14 GiB RAM total (8.0 GiB used, 6.8–6.9 GiB available), 14 GiB swap (240 MiB used).
- Disk: `/dev/nvme0n1p2`, 473G total, 315G available on `/home` (34% used).
- GPU: `Intel Corporation Arrow Lake-P [Intel Graphics] (rev 03)` on PCI; `nvidia-smi` absent; no NVIDIA/CUDA. No `vainfo`/`intel_gpu_top` on PATH.
- Audio hardware: `Intel Corporation Core Ultra 200H/200V Series Processors HD Audio` (`00:1f.3`).

### 8.2 Compositor and Wayland capabilities (critical findings)

- Compositor `niri 26.04 (8ed0da4)`, Wayland, XWayland running (`Xwayland` pid present, `DISPLAY=:1`), output `eDP-1` 1920x1200 @ 60 Hz, scale 1.
- Layer-shell is in active use (`niri msg layers` shows `quickshell`, `wallpaper-bg`, widget namespaces). So layer-shell surfaces work on this session.
- `~/.config/niri/config.kdl` includes `config/keybinds.kdl`; keybinds invoke `spawn "serpantinum" ...` (a custom quickshell-based shell, `serpantinum-audio` PipeWire client and a `Serpantinum` sink exist). Existing binds use press-only `spawn` actions. **Niri has no key-release bind action**, so a true hold-to-talk global hotkey is not expressible via niri binds alone; toggle-press is; hold requires evdev/uinput or portal input capture.
- No StatusNotifier/AppIndicator tray host is present on the user bus (`busctl --user list` has no `StatusNotifierWatcher`). Notification daemon is `quickshell` (`org.freedesktop.Notifications`, pid 1260); `notify-send` is installed. `org.freedesktop.secrets` is provided by `gnome-keyring-daemon`; `secret-tool` installed.
- Portal: `xdg-desktop-portal 1.22.1`, backends installed: `xdg-desktop-portal-gnome 51.0` and `xdg-desktop-portal-gtk 1.15.3` (plus gnome-keyring portal). Interfaces advertised on the bus: `GlobalShortcuts` (v2), `RemoteDesktop` (v2), `ScreenCast` (v2), `Screenshot` (v2), `Clipboard`, `Notification`, `Secret`, etc. **Advertised ≠ functional**: under Niri with GNOME/GTK backends, actual backend support (especially GlobalShortcuts/RemoteDesktop) is unverified and likely limited. No portal prompt was triggered during this audit.
- Tools present: `grim`, `slurp` (native screenshot on Niri), `tesseract 5.5.5` (+ `tesseract-data-eng`), `ffmpeg n9.1`, `playerctl 2.4.1`, `wl-paste`/`wl-copy` (`wl-clipboard 2.3.0`), `xdg-open`, `gtk-launch`, `gio`, `busctl`, `dbus-send`, `notify-send`, `bwrap 0.13.1`, `systemd-run`, `niri msg`.
- Tools absent: `ollama`, `ydotool`/`ydotoold`, `xdotool`, `spectacle`, `kdotool`, `kioclient`, `qdbus`. `wmctrl` exists but targets X11 only and is not usable for native Wayland windows.
- Input/sandbox: user `eman1612` (uid 1000) is not in `input` group; `/dev/uinput` is `crw-rw----+ root root` with ACL `user:eman1612:rw-` — **the user can open `/dev/uinput` today**, so a ydotoold-style tool can work without a udev change once installed. Kernel LSMs: `capability,landlock,lockdown,yama,bpf`. `bwrap --ro-bind / / --dev /dev --proc /proc true` exited successfully; `systemd-run --user --scope --quiet true` exited successfully. No user PipeWire/WirePlumber config files exist (`~/.config/pipewire` absent).
- Desktop helpers: AT-SPI bus present (`org.a11y.Bus`, `org.freedesktop.a11y.Manager` owned by niri). System `/usr/bin/python3` (3.14) imports `gi`/`Atspi`; the 3.13 venv does not. Player: `playerctl -l` → "No players found" at audit time (MPRIS daemon `playerctld` is activatable).

### 8.3 Audio stack

- PipeWire `1.6.12`, WirePlumber `0.5.19`, pulse compatibility active (`pactl info`: `Server Name: PulseAudio (on PipeWire 1.6.12)`, default spec `float32le 2ch 48000Hz`).
- Default source: `alsa_input.pci-0000_00_1f.3-platform-skl_hda_dsp_generic.HiFi__Mic1__source` — "Core Ultra 200H/200V Series Processors HD Audio Digital Microphone", `s32le 2ch 48000Hz`.
- Default sink: `alsa_output.pci-0000_00_1f.3-platform-skl_hda_dsp_generic.HiFi__Speaker__sink` (plus HDMI/DisplayPort sinks and a custom `serpantinum_sink`).
- Current rate is 48 kHz; no ALSA `stream0` details exposed for the DSP HDA device. PipeWire can resample to 16 kHz mono internally; no 16 kHz-specific hardware limitation is assumed.
- Echo cancellation: **module and AEC SPA plugin are installed but not loaded** — `/usr/lib/pipewire-0.3/libpipewire-module-echo-cancel.so` and `/usr/lib/spa-0.2/aec/` exist; `pw-dump | grep -i echo` returned nothing. No echo-cancel source node currently exists.
- `portaudio` 19.7 installed system-wide; `sounddevice` is not installed.

## 9. Hardware practical limits (summary)

- **No CUDA/ROCm GPU.** LLM inference is CPU-only unless Intel iGPU backends (Vulkan/SYCL/OpenVINO) are evaluated; CTranslate2 (faster-whisper) is CPU-only here.
- **~7 GiB RAM available at audit time with the browser/IDE running**; a resident 7–8B Q4 LLM plus Whisper plus desktop could pressure swap. "Light/balanced" configurations should target small models; "best quality" will likely require closing other apps or accepting latency.
- **Niri/Wayland**: native layer-shell and grim work; tray absent; X11 automation tools do not apply; global hotkey release and portal-based remote control are the weak points. Plan must rely on Niri-native binds + uinput + AT-SPI + D-Bus, not KWin/GNOME/KDE tools.
- **CPU ASR/LLM** on 14 cores with AVX-VNNI: faster-whisper small/distil is plausible near budget; 3–8B LLM first-token ≤500 ms is at risk and must be measured before committing to a model.
- **Storage is not a constraint** (315 GiB free); RAM and latency are.
