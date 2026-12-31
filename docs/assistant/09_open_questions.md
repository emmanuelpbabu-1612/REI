# 09 — Open Questions (max 8, prioritised)

These block finalising decisions. Defaults proposed are what I will proceed with if you approve A0/A1 as written.

1. **Permission to query package metadata (network, read-only).** May I run `uv pip install --dry-run --only-binary :all:` against PyPI (or fetch PyPI JSON metadata) for: `faster-whisper`, `ctranslate2`, `onnxruntime`, `openwakeword`, `piper-tts`, `PySide6`, `sounddevice`, `playwright`, `jeepney`, `dbus-next`, `keyring`? No installs, no model downloads. This is required to fill the Python 3.13/3.12 wheel matrix and verify licences/sizes.
   *Proposed default:* run Option A/B in `03_tech_evaluation.md` §3 only after your yes, then present the completed matrix before A2 installs.

2. **Streaming VAD parity contract (non-causal batch pre-processing).** The batch pipeline peak-normalizes over the whole file (`normalize_audio`) and resamples the whole file (`resample_poly`); exact causal parity including those stages is impossible. May I define parity as the causal cascade (per-frame engine → centred smoothing with lookahead r → hangover → min-duration segment lookahead, documented flush) on 16 kHz mono audio already at the agreed gain (normalized input in differential tests; causal gain/PipeWire resampling in live capture), leaving batch code/tests untouched?
   *Proposed default:* yes (ADR-0006); document `L = (W−1)/2 + ceil(M·1000/frame_ms)` frames and differential-test ≥500 seeded cases.

3. **Python version target.** `pyproject.toml` says `requires-python = ">=3.11"` and ruff targets `py311`, while the venv and the brief target 3.13 (system Python is 3.14; 3.12.15 is also installed). Should I (a) keep core at `>=3.11` and target 3.13 for assistant extras, (b) raise the project to `>=3.13`, or (c) allow a uv-managed 3.12 environment for assistant-only extras if a wheel is missing?
   *Proposed default:* (a)+(c) until wheel evidence; no change to `requires-python` without your approval.

4. **Approval of the package/model Approval Table and first downloads.** Which packages/models do you approve for A2/A3 (at minimum: sounddevice, faster-whisper + one Whisper model, Piper + one English/Indian-English voice, Ollama + one small LLM)? Do you want a separate approval per item, and do you accept a 3.12 fallback venv for any missing cp313 wheel? Note current resources: ~6.8 GiB available RAM, no CUDA, Intel iGPU only.

5. **Activation and UI integration on Niri.** Niri binds only support press actions (`spawn`), no key-release; no StatusNotifier tray host; Quickshell is already running with working layer-shell surfaces. Do you approve: (a) a Niri keybind spawning a PTT **toggle** client (and optionally an evdev/uinput hold-PTT helper, since `/dev/uinput` is already rw for your user), (b) PySide6 floating window for UI/confirmations, and (c) an optional later Quickshell panel widget only if you explicitly want your config touched?
   *Proposed default:* (a) toggle + (b) PySide6; no Quickshell config changes without separate approval.

6. **Echo cancellation / barge-in.** The PipeWire echo-cancel module and AEC plugin are installed but not loaded, and no echo-cancel source exists. Do you approve (a) keeping half-duplex (mic gated while speaking, hotkey interruption) as the default through A2/A6, and (b) later adding a PipeWire echo-cancel config (new file under `~/.config/pipewire/pipewire.conf.d/`) with `barge_in: off | ptt_only | aec`, verified by `rei doctor` and self-trigger tests before enabling `aec`?
   *Proposed default:* yes, half-duplex first; AEC opt-in test in A7.

7. **LLM runtime and latency expectations.** Ollama is not installed. Do you approve Ollama as the local runtime (plus generic OpenAI-compatible adapter), and do you accept that with CPU-only Intel graphics the 1.5 s typical / 500 ms first-token targets may need revision (e.g., small router model for short commands, larger model for hard tasks) after measurement? Is Intel iGPU inference (Vulkan/SYCL) worth evaluating, or CPU-first?
   *Proposed default:* Ollama + OpenAI-compatible adapter, CPU-first, small-model router; measure and report before adjusting targets.

8. **Voice test data and wake-word scope.** Will you record ~40 command phrases (clean, with TV/music, at distance) with transcripts and store them in a git-ignored local path (e.g., `data/assistant/` or `~/.local/share/rei/`), and is en-IN-only acceptable for A2 (Hindi/Hinglish later)? For wake word: is the target phrase "Hey REI" fixed (custom openWakeWord training effort required) or may a pretrained phrase be used for prototyping?
   *Proposed default:* en-IN first; recordings optional/local-only (no audio persisted from live use); prototype with a pretrained wake phrase in A7 and evaluate custom "Hey REI" training separately with your approval.
