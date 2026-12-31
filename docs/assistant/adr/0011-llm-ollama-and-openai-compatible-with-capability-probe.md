# ADR-0011: LLM providers via Ollama and generic OpenAI-compatible adapter, model capability probe

- Status: Proposed (Stage 1; install/model approvals pending)
- Date: 2026-12-22

## Context

No model or provider may be hard-coded. Local-first default; optional allow-listed cloud providers later. Not every local model supports tool calling reliably. Machine: CPU-only Intel, 14 GiB RAM (~6.8 GiB available), 315 GiB disk; `ollama` not installed; no LLM models locally. Target first-token ≤500 ms is at risk on CPU.

## Options

1. Ollama local server (HTTP, tool-calling subset) — easy model management/streaming; model licences vary.
2. Generic OpenAI-compatible HTTP adapter — covers llama.cpp server, vLLM, LM Studio, hosted providers with allow-list.
3. Direct llama.cpp Python/CLI integration — more control, more work.
4. Only one vendor SDK — lock-in, rejected.

## Decision

Implement two adapters in A3 behind the `Llm` port: Ollama and generic OpenAI-compatible endpoints. Nothing hard-coded: provider endpoints/models in config; model choice by measured **capability probe** score on the scenario suite plus latency/RSS. Per-model tool strategy selected automatically: native tool calls → schema-constrained JSON → prompted JSON with validator and bounded retry. All outbound HTTP routed through `NetworkGateway`; localhost Ollama allowed only by config; cloud providers opt-in via `allow_listed_providers` and secrets via env/keyring. Use a small fast model for simple intents and a larger one for hard tasks if measurements justify it. A1 uses `FakeLLM` only.

## Consequences

- Flexible and offline-friendly; two adapters to maintain (OpenAI-compatible covers llama.cpp server as fallback runtime).
- Ollama install and model downloads require Approval Table; model licences/quantisation sizes verified from cards.
- Latency target may need revision based on measurements; capability probe is required to avoid trusting reputation.

## Evidence

`command -v ollama` absent; `python3.13` has no LLM packages; hardware `lscpu`/`free -h`/no NVIDIA. Current REI has no LLM code.
