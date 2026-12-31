"""Tool specification and protocol."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..core.cancellation import CancellationToken
from ..core.clock import Clock
from ..core.session import Session
from ..policy.tiers import RiskTier
from .results import ToolResult


@dataclass(frozen=True)
class ToolSpec:
    """Declarative metadata for a tool or command.

    ``network`` is required for every tool/command specification and marks
    network-capable actions as higher risk in the policy engine.
    """

    name: str
    description: str
    input_schema: Mapping[str, Any]
    risk_tier: RiskTier = RiskTier.T0
    required_capabilities: tuple[str, ...] = ()
    scope_kind: str = "none"
    timeout_s: float = 10.0
    cancellable: bool = True
    idempotent: bool = True
    supports_dry_run: bool = False
    supports_undo: bool = False
    result_schema: Mapping[str, Any] | None = None
    tags: tuple[str, ...] = ()
    network: bool = False
    is_command: bool = False

    def __post_init__(self) -> None:
        if not self.name or not self.name.replace("_", "").isalnum():
            raise ValueError(f"invalid tool name: {self.name!r}")
        if self.scope_kind not in {"none", "paths", "domains"}:
            raise ValueError(f"invalid scope_kind: {self.scope_kind!r}")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if not isinstance(self.risk_tier, RiskTier):
            object.__setattr__(self, "risk_tier", RiskTier(self.risk_tier))


@dataclass(frozen=True)
class CommandSpec:
    """Declarative metadata for a sandboxed command (A4 terminal tool).

    ``network`` is required with no default so every command states whether it
    needs network access. The policy engine raises network-capable commands to
    at least T2 and denies them in offline mode; A4 additionally enforces
    offline mode in the child process with ``bwrap --unshare-net``.
    """

    name: str
    description: str
    input_schema: Mapping[str, Any]
    network: bool
    risk_tier: RiskTier = RiskTier.T2
    required_capabilities: tuple[str, ...] = ()
    scope_kind: str = "paths"
    timeout_s: float = 10.0
    cancellable: bool = True
    idempotent: bool = False

    def to_tool_spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            input_schema=self.input_schema,
            risk_tier=self.risk_tier,
            required_capabilities=self.required_capabilities,
            scope_kind=self.scope_kind,
            timeout_s=self.timeout_s,
            cancellable=self.cancellable,
            idempotent=self.idempotent,
            network=self.network,
            is_command=True,
        )


@dataclass
class ToolContext:
    trace_id: str
    session: Session
    token: CancellationToken
    clock: Clock
    workspace_roots: tuple[Any, ...] = ()
    max_output_bytes: int = 64_000
    metadata: dict[str, Any] = field(default_factory=dict)


class Tool(Protocol):
    @property
    def spec(self) -> ToolSpec: ...

    def validate(self, args: Mapping[str, Any]) -> Mapping[str, Any]: ...

    def preview(self, args: Mapping[str, Any]) -> str: ...

    async def run(self, args: Mapping[str, Any], ctx: ToolContext) -> ToolResult: ...
