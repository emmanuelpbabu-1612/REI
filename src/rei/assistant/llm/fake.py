"""Deterministic scripted fake LLM for A1 tests and demos."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass, field
from typing import Any

from ..core.cancellation import CancellationToken, CancelledError
from ..core.clock import Clock, FakeClock
from ..policy.taint import Provenance
from .base import LLMChunk, Message, ToolCallProposal, ToolSpecRef


class ScriptExhausted(RuntimeError):
    """Raised when no scripted response remains."""


@dataclass
class FakeResponse:
    text: str = ""
    tool_calls: list[ToolCallProposal] = field(default_factory=list)
    delay_s: float = 0.0
    error: str = ""
    chunks: list[str] | None = None


class FakeLLM:
    """Scripted, deterministic provider that never opens a socket."""

    def __init__(
        self,
        script: Iterable[FakeResponse | str | dict[str, Any]] | None = None,
        *,
        clock: Clock | None = None,
        default_text: str = "No scripted response remains.",
    ) -> None:
        self.clock = clock or FakeClock()
        self.default_text = default_text
        self._queue: list[FakeResponse] = []
        self.requests: list[dict[str, Any]] = []
        for item in script or []:
            self.enqueue(item)

    def enqueue(self, item: FakeResponse | str | dict[str, Any]) -> None:
        if isinstance(item, FakeResponse):
            response = item
        elif isinstance(item, str):
            response = FakeResponse(text=item)
        elif isinstance(item, dict):
            calls = [
                ToolCallProposal(
                    name=call["name"],
                    args=dict(call.get("args", {})),
                    raw_json=call.get("raw_json", ""),
                    provenance=Provenance(
                        call.get("provenance", Provenance.USER_TYPED)
                    ),
                    parse_error=call.get("parse_error", ""),
                    call_id=call.get("call_id", ""),
                )
                for call in item.get("tool_calls", [])
            ]
            response = FakeResponse(
                text=str(item.get("text", "")),
                tool_calls=calls,
                delay_s=float(item.get("delay_s", 0.0)),
                error=str(item.get("error", "")),
                chunks=item.get("chunks"),
            )
        else:
            raise TypeError(f"unsupported fake response: {type(item)!r}")
        self._queue.append(response)

    def enqueue_text(self, text: str, *, delay_s: float = 0.0) -> None:
        self._queue.append(FakeResponse(text=text, delay_s=delay_s))

    def enqueue_tool(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        *,
        provenance: Provenance = Provenance.USER_TYPED,
        raw_json: str = "",
        parse_error: str = "",
    ) -> None:
        proposal = ToolCallProposal(
            name=name,
            args=dict(args or {}),
            raw_json=raw_json,
            provenance=provenance,
            parse_error=parse_error,
            call_id=f"call-{len(self._queue)}",
        )
        self._queue.append(FakeResponse(tool_calls=[proposal]))

    def enqueue_error(self, message: str) -> None:
        self._queue.append(FakeResponse(error=message))

    def capabilities(self) -> dict[str, Any]:
        return {"provider": "fake", "streaming": True, "tool_calls": True}

    async def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpecRef],
        *,
        cancel: CancellationToken,
        trace_id: str,
    ) -> AsyncIterator[LLMChunk]:
        self.requests.append(
            {
                "messages": list(messages),
                "tools": list(tools),
                "trace_id": trace_id,
                "fallback": not self._queue,
            }
        )
        if not self._queue:
            response = FakeResponse(text=self.default_text)
        else:
            response = self._queue.pop(0)
        if cancel.cancelled:
            raise CancelledError(cancel.reason or "cancelled")
        remaining = response.delay_s
        while remaining > 0:
            if cancel.cancelled:
                raise CancelledError(cancel.reason or "cancelled")
            step = min(remaining, 0.01)
            await asyncio.sleep(step)
            remaining -= step
        if cancel.cancelled:
            raise CancelledError(cancel.reason or "cancelled")
        if response.error:
            yield LLMChunk(kind="error", error=response.error, ts=self.clock.monotonic())
            return
        pieces = response.chunks if response.chunks is not None else [response.text]
        for piece in pieces:
            if cancel.cancelled:
                raise CancelledError(cancel.reason or "cancelled")
            if piece:
                yield LLMChunk(kind="text", text=piece, ts=self.clock.monotonic())
        for call in response.tool_calls:
            if cancel.cancelled:
                raise CancelledError(cancel.reason or "cancelled")
            yield LLMChunk(
                kind="tool_call", tool_call=call, ts=self.clock.monotonic()
            )
        yield LLMChunk(kind="done", ts=self.clock.monotonic())
