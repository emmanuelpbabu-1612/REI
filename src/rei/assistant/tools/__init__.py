"""Tool registry, specs and builtin fake/read-only tools."""

from .base import CommandSpec, Tool, ToolContext, ToolSpec
from .registry import ToolRegistry, ValidatedCall, validate_schema
from .results import (
    Evidence,
    ResultStatus,
    ToolError,
    ToolExecutionError,
    ToolResult,
    ToolValidationError,
)

__all__ = [
    "CommandSpec",
    "Evidence",
    "ResultStatus",
    "Tool",
    "ToolContext",
    "ToolError",
    "ToolExecutionError",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "ToolValidationError",
    "ValidatedCall",
    "validate_schema",
]
