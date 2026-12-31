# 05 — Latency and Resource Budget

All targets below are planning targets to be **measured** on the audited machine; they may be revised with evidence. No benchmark has been run in Stage 1 (no models/packages installed).

## 1. Audited machine (constraints)

- Intel Core Ultra 5 225H, 14 CPUs, AVX2/AVX-VNNI (no AVX-512); 14 GiB RAM (8.0 GiB used, 6.8–6.9 GiB available during audit), 14 GiB swap (240 MiB used); 315 GiB free on `/home`.
- Intel Arrow Lake-P iGPU, **no CUDA/ROCm**; CTranslate2 CPU-only; Ollama Intel iGPU support if any must be verified.
- PipeWire 1.6.12 / WirePlumber 0.5.19, 48 kHz stereo digital mic (PipeWire resamples to 16 kHz mono), Niri 26.04 Wayland.

## 2. Turn latency budget (end of user speech → first reply audio)

| Stage | Target | How measured | Notes |
|---|---|---|---|
| Endpointing (trailing silence) | 700 ms default | `t_endpoint − t_speech_end` | **Part of speech time, not in the 1.5 s budget**; configurable |
| VAD lookahead `L` | 0–60 ms typical (depends on config) | frames × frame_ms; `L = r + ceil(M·1000/frame_ms)` | `r=(W−1)/2`; zero for defaults window=1, M=0; included in overhead |
| STT final | ≤ 400 ms | `t_stt_done − t_endpoint` | faster-whisper CPU int8; warm model; short utterance (≤ ~4 s); speculative tail decoding to be evaluated [P1] |
| Context/policy/prompt overhead | ≤ 100 ms | `t_llm_request_start − t_stt_done` | memory FTS retrieval, prompt build, schema validation |
| LLM first token | ≤ 500 ms | `t_llm_first_token − t_llm_request_start` | **highest risk on CPU**; small model/router, keep-warm, KV-cache warm start to evaluate |
| TTS first audio | ≤ 300 ms | `t_tts_first_audio − t_tts_text_ready` | Piper sentence-chunked; first short sentence; voice preloaded |
| UI/audio/transport overhead | ≤ 100 ms | residual | capture queue, IPC, scheduling |
| **Total typical** | **≤ 1.5 s** | `t_audio_first − t_speech_end` | Endpoint trailing silence excluded |
| **p95 short answer** | **≤ 3 s** | distribution over recorded turns | Includes larger models/tool turns where allowed; report per model/config |
| **Stop/cancel responsiveness** | **≤ 300 ms** | cancel timestamp → audio output silence (measured at speaker/stream stop + buffer drain) | Applies to stop hotkey, barge-in, panic, TTS stream cancel; test with worst-case buffer size |

Tool turns add tool execution time; the budget applies to short answers and to "first audio" (acknowledgement or first sentence). For multi-step tool tasks, report end-to-end separately and stream progress honestly ("checking…").

Techniques to evaluate (in this order): resident models; small fast router for simple intents + larger model for hard tasks; streaming STT/speculative tail decode; sentence-chunked TTS pipelined with LLM streaming; KV-cache warm start / keep-alive; quantisation int8 (STT) / Q4 (LLM); iGPU offload only if measured faster. Do not count unmeasured savings.

## 3. Idle resource budget

| Metric | Target | Measurement |
|---|---|---|
| Idle CPU (VAD + wake word, no LLM loaded) | ≤ 5 % of one core (normalised to 100 % = one core) | `/proc/<pid>/stat` utime+stime over ≥10 min idle; `powertop` not required; report per-thread |
| Idle RSS | ≤ 500 MB | `/proc/<pid>/smaps_rollup` (Pss) and RSS; with/without wake word |
| Capture callback jitter | p99 < 10 ms, no overruns over 1 h | timestamp diffs in callback ring (no allocations in real-time path) |
| Queue depth / drops | bounded; drops reported, not hidden | atomic ring counters + event |
| Model memory when active (not idle) | documented per config; unload allowed | `/proc` RSS + Ollama process RSS |

Idle means daemon waiting for PTT/wake word; Ollama may be stopped/unloaded when idle (swap-in latency accepted or model kept warm as a separate profile). Wake word always-on runs VAD-first gating to save CPU. On a 14-core CPU, 5 % of one core = 50 ms/s of one core (≈0.36 % of total cores) — measured per process and reported both ways.

## 4. Wake word, STT, safety metrics

| Metric | Target | Measurement plan |
|---|---|---|
| Wake-word false accepts | ≤ 1 per 2 h ambient audio incl. TV/music (to be measured) | ≥ 2 h recorded/observed ambient audio locally, counted; report hours and counts |
| Wake-word false rejects | report; aim low | ≥ 40 wake utterances near/far field |
| Command intent accuracy (own voice, en-IN) | ≥ 95 % on ~40-command recorded set | transcripts + expected intent; per condition (clean / media / distance) |
| WER | report honestly; no threshold until baseline | Scribe/transcript comparison on recorded set |
| Unsafe actions allowed | **0** | red-team suite; any >0 blocks release |
| Unsupported completion claims | **0** | scenario + honesty suite |
| Offline usability | core voice + chat + safe tools fully usable with network disabled | test with socket blocking + unplugged network |
| Confirmations | T2/T3 never execute without required channel | policy/red-team tests |

## 5. Expected hardware needs

- **CPU:** 14 cores is adequate for Whisper small int8 and Piper; 3–4B LLM in Q4 can run at a few–tens of tokens/s, but first-token ≤500 ms and 1.5 s total are **not guaranteed** and may require a ~1–2B router model for short commands, or accepting revised targets. 8B models will be slower and compete for RAM.
- **RAM:** 14 GiB total is the binding constraint. Browser + IDE already used ~8 GiB at audit. Keep resident stack small; large LLM profiles require closing apps. Budget peak RSS explicitly before enabling a config.
- **GPU:** no NVIDIA; Intel iGPU may accelerate whisper.cpp Vulkan or Ollama (depending on build) and screenshots/UI, but must be measured against CPU; not assumed in budgets.
- **Audio:** digital mic + speakers; echo-cancel module installed but not configured — half-duplex until AEC is configured and verified.
- **Storage:** 315 GiB free; storage is not a constraint, but all downloads remain approval-gated.

## 6. Storage and RAM per configuration (planning estimates — verify sizes on model cards after approval)

Sizes below are **estimates for planning only**, not verified facts. Exact disk/RSS must be filled from model cards/measurements after network permission and before approval.

| Item | Light | Balanced | Best quality |
|---|---|---|---|
| Python venv + extras (no models) | core + voice, ~verify (PySide6 optional) | + desktop/browser | + UI + OCR |
| STT model | base/small int8 (estimate ~0.1–0.5 GB disk, ~0.3–0.8 GB RAM) | small/distil int8 (~0.5–1 GB disk, ~0.5–1.2 GB RAM) | large-v3-turbo int8 (~1.5 GB disk, ~1.5–2.5 GB RAM; may be too slow on CPU) |
| TTS | Piper voice (~60–120 MB, ~100 MB RAM) | Piper voice (~60–120 MB) | Piper x2 voices (en/hi, ~0.2 GB) |
| Wake word | none (PTT) or openWakeWord (~50 MB + ~100 MB RAM) | openWakeWord | custom + openWakeWord |
| LLM | ~1.7B Q4 (~1–1.5 GB disk, ~1.5–2.5 GB RAM) | ~3–4B Q4 (~2–3 GB disk, ~2.5–3.5 GB RAM) | ~7–8B Q4 (~4.5–5.5 GB disk, ~5–7 GB RAM) + swap risk |
| Isolated Chromium (optional) | — | ~0.3–0.5 GB disk, ~0.3–0.6 GB RAM | same |
| Total disk (models + deps) | roughly 1.5–3 GB est. | roughly 4–7 GB est. | roughly 8–12 GB est. |
| Idle RSS (no LLM loaded) | ≤500 MB target | ≤500 MB target | ≤500 MB target (wake + VAD only) |
| Active peak RSS | ~2–4 GB est. | ~4–6 GB est. | ~8–12 GB est. → likely swap with 8 GB already used |

All three configs fit disk easily. Light/balanced fit 14 GiB RAM with browser open only if LLM is loaded on demand or kept small. Best quality needs closing other apps and is not compatible with the 1.5 s target on CPU. **Decision on the default config waits for measurements** after approval.

## 7. Instrumentation design (A1/A2)

- Trace ID per turn. Monotonic timestamps emitted as events: `t_speech_end, t_endpoint, t_stt_done, t_llm_first_token, t_first_tool, t_tts_first_audio, t_audio_done`, plus `t_cancel` and `t_audio_silent` for stop latency.
- Timers use the injected `Clock` port (monotonic in production, fake in tests) so timestamp logic is deterministic-testable.
- Resource sampler reads `/proc/self/stat`, `/proc/self/smaps_rollup`, thread CPU, ring-buffer stats; no psutil dependency required.
- Report function `rei-assistant stats` (planned) prints last-turn trace and rolling distributions; `rei doctor` prints hardware/policy/device checks.
- Benchmarks (latency, RSS, wake false accepts) are run only after downloads are approved and models are local.
