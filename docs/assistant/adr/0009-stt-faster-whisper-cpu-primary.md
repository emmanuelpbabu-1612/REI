# ADR-0009: STT with faster-whisper on CPU as primary; whisper.cpp and optional cloud adapter

- Status: Accepted in principle for A2 (wheels verified; benchmark still required)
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

## Metadata results (2026-12-27, read-only, no download)

- PyPI JSON: `faster-whisper 1.2.1` MIT, `py3-none-any` 1.12 MB; deps include `ctranslate2 4.9.5` MIT with cp313/cp312 manylinux wheels (30.68 MB), `tokenizers 1.0.1` Apache-2.0 `cp311-abi3` (1.95 MB), `av 19.1.0` BSD-3-Clause `cp312-abi3` (29.63 MB, requires >=3.12), `onnxruntime 1.32.0` MIT cp313/cp312 (27.78 MB), `huggingface-hub 2.8.0` Apache-2.0 (0.87 MB), `numpy 2.5.5` (15.71 MB cp313), `tqdm 4.70.2` (0.08 MB).
- HF model cards: `Systran/faster-whisper-base` MIT, `model.bin` 145,217,532 B (~138.5 MiB), total ~141.0 MiB; `Systran/faster-whisper-small` MIT, `model.bin` 483,546,902 B (~461.1 MiB), total ~463.7 MiB. Both config/tokenizer/vocabulary file sets are tiny (~2.7 MB total).
- User decision (Q4): A2 only approves `sounddevice`, `faster-whisper`, Whisper base and small, and one Piper voice after licence check, with per-item approval and sizes shown first. Nothing installed/downloaded yet.
- User decision (Q3): keep VAD core at `requires-python >=3.11`; 3.12 fallback env allowed if needed, but cp313 wheels exist for the A2 chain.

## Evidence

`lscpu`: Intel Core Ultra 5 225H, no AVX-512, 14 CPUs; `nvidia-smi` absent; `uv pip install --offline --dry-run faster-whisper` failed (no cached metadata); `python3.13 -c "import faster_whisper"` -> ModuleNotFoundError. Metadata verified 2026-12-27; sizes/wheels in §3 of `03_tech_evaluation.md`.
