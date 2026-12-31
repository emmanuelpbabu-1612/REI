"""Risk tiers and policy data structures."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..tools.base import ToolSpec
    from .taint import Provenance


class RiskTier(IntEnum):
    T0 = 0
    T1 = 1
    T2 = 2
    T3 = 3


class PolicyAction(StrEnum):
    ALLOW = "allow"
    CONFIRM = "confirm"
    DENY = "deny"


@dataclass(frozen=True)
class PolicyRequest:
    tool: ToolSpec
    args: Mapping[str, Any] = field(default_factory=dict)
    scope_paths: tuple[str, ...] = ()
    domain: str | None = None
    provenance: frozenset[Provenance] = field(default_factory=frozenset)
    enabled_capabilities: frozenset[str] | None = None
    mode: str = "normal"
    trace_id: str = ""


@dataclass(frozen=True)
class Decision:
    action: PolicyAction
    effective_tier: RiskTier
    preview: str
    reason: str
    requires_channel: str | None = None
    plan_hash: str = ""
    network: bool = False
    tainted: bool = False
    missing_capabilities: tuple[str, ...] = ()
    tool_name: str = ""
