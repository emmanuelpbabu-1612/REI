"""Tool result records with stable IDs and evidence."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ResultStatus(StrEnum):
    OK = "ok"
    FAILED = "failed"
    DENIED = "denied"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    INVALID_ARGS = "invalid_args"
    NOT_FOUND = "not_found"


class ToolError(Exception):
    """Base class for tool failures."""


class ToolValidationError(ToolError):
    """Raised when arguments do not match a tool schema."""


class ToolExecutionError(ToolError):
    """Raised when a tool fails during execution."""


@dataclass(frozen=True)
class Evidence:
    kind: str
    ref: str
    sha256: str = ""
    summary: str = ""
    size: int = 0


@dataclass
class ToolResult:
    tool: str
    status: ResultStatus
    output: Any = None
    evidence: list[Evidence] = field(default_factory=list)
    started_at: float = 0.0
    duration_ms: float = 0.0
    error: str = ""
    result_id: str = field(
        default_factory=lambda: uuid.uuid4().hex, compare=False
    )

    @property
    def success(self) -> bool:
        return self.status is ResultStatus.OK
