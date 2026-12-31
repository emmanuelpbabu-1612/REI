# ADR-0022: Honesty composer builds completion claims from tool-result evidence

- Status: Proposed (Stage 1)
- Date: 2026-12-22

## Context

LLMs routinely claim success after a failed, denied, timed-out or never-executed tool call. The assistant must be honest: "0 completion claims unsupported by a successful tool result" in tests and scenarios. Prompt instructions alone are not reliable.

## Options

1. Rely on system prompt ("never claim success without evidence").
2. Post-process LLM text with an LLM judge — non-deterministic, extra model call.
3. Deterministic composer: track `ToolResult` records (id, status, evidence, timings); detect completion claims in candidate reply text (phrase/intent patterns, configurable); require matching successful result(s) for claimed actions; rewrite blocked claims to factual failure/denial/not-run statements; expose evidence IDs in trace; tests with fake LLM claims.

## Decision

Option 3. `ReplyComposer.compose(llm_text, tool_results) -> ComposedReply` in `core/honesty.py` (A1). Responses are composed after the tool loop; if a completion claim has no corresponding `status=OK` tool result (or tool was denied/failed/timeout/cancelled/never ran), the claim is blocked and rewritten ("I couldn't do that — the action failed/was not run"), never silently repeated. Tests: fake LLM claiming success after failed tool; denied tool; timeout; successful tool kept; no-tool reply unchanged. Spoken text is derived only from composed reply. Evidence references recorded in trace/audit.

## Consequences

- Deterministic, testable honesty guarantee without extra model cost.
- Phrase detection can over/under-trigger; keep conservative patterns, prefer understating success; review with scenario suite; always pair with structured result records so the trace shows truth.
- Requires every tool path to return a `ToolResult` (executor enforces even on exceptions).

## Evidence

Requirement §6.B honesty architecture, A1 acceptance #5, threat A-08. Current REI has no LLM/tool code.
