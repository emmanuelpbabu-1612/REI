"""LLM provider protocol and streaming chunk types (A1 fake only)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..core.cancellation import CancellationToken
from ..policy.taint import Provenance


@dataclass(frozen=True)
class Message:
    role: str
    content: str
    provenance: Provenance = Provenance.USER_TYPED
    tool_name: str = ""
    tool_call_id: str = ""


@dataclass(frozen=True)
class ToolSpecRef:
    name: str
    description: str
    input_schema: Mapping[str, Any]
    network: bool = False
    risk_tier: int = 0


@dataclass(frozen=True)
class ToolCallProposal:
    name: str
    args: Mapping[str, Any] = field(default_factory=dict)
    raw_json: str = ""
    provenance: Provenance = Provenance.USER_TYPED
    parse_error: str = ""
    call_id: str = ""


@dataclass(frozen=True)
class LLMChunk:
    kind: str  # "text" | "tool_call" | "done" | "error"
    text: str = ""
    tool_call: ToolCallProposal | None = None
    error: str = ""
    ts: float = 0.0


class LLMProvider(Protocol):
    def capabilities(self) -> dict[str, Any]: ...

    def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpecRef],
        *,
        cancel: CancellationToken,
        trace_id: str,
    ) -> AsyncIterator[LLMChunk]: ...
