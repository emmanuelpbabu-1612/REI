# ADR-0009: STT with faster-whisper on CPU as primary; whisper.cpp and optional cloud adapter

- Status: Proposed (Stage 1; benchmark + wheel check required)
- Date: 2026-12-22

## Context

The assistant needs local en-IN speech recognition with optional Hindi/Hinglish, custom vocabulary/initial prompt, confidence, partials if available, low latency (≤400 ms after endpoint), and offline operation. The machine is CPU-only (Intel Core Ultra 5 225H, 14 cores, AVX-VNNI, no CUDA), ~7 GiB available RAM. Candidate wheels are unverified for Python 3.13. User's own ~40-phrase command set will be the benchmark.

## Options

1. faster-whisper (CTranslate2) — MIT engine, CPU int8, Python API, model formats from Hugging Face; dependencies include ctranslate2/tokenizers/av; cp313 wheels unverified.
2. whisper.cpp — MIT C++ engine, CPU/Vulkan possible, binary/build integration, less Python-native.
3. Sarvam or other cloud STT — accuracy for Indian languages, but network/egress, credentials, not offline; optional adapter only.
4. Vosk — streaming CPU, lower accuracy likely.

## Decision

Primary: faster-whisper behind `Stt` port (lazy `voice` extra), CPU int8, warm model, language `en-IN` default with configurable Hindi/Hinglish, initial prompt for vocabulary, cancellation support. Fallback: whisper.cpp (consider Vulkan on Intel iGPU only if measured). Optional Sarvam cloud adapter is [P2], opt-in, credentials only from env/keyring, routed through `NetworkGateway`, never default. Model selection (small vs distil/large-turbo) is by measured RTF/WER/intent accuracy on the user's recordings, not reputation; sizes/licences verified from model cards after approval.

## Consequences

- Strong local accuracy/latency likely feasible with small int8 model; CPU contention with LLM must be measured.
- Dependency/wheel risk must be resolved before A2; a 3.12 assistant env is fallback.
- No audio leaves the machine by default; cloud STT disabled.

## Evidence

`lscpu`: Intel Core Ultra 5 225H, no AVX-512, 14 CPUs; `nvidia-smi` absent; `uv pip install --offline --dry-run faster-whisper` failed (no cached metadata); `python3.13 -c "import faster_whisper"` -> ModuleNotFoundError. Sizes/wheels unverified (no network in Stage 1).
