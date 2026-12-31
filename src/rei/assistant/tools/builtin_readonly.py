"""Minimal harmless read-only tools."""

from __future__ import annotations

import hashlib
import os
import platform
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..policy.scope import resolve_scoped_path
from ..policy.tiers import RiskTier
from .base import ToolContext, ToolSpec
from .results import Evidence, ResultStatus, ToolResult

_READ_CAP = 64_000


class GetSystemInfo:
    spec = ToolSpec(
        name="get_system_info",
        description="Return basic non-sensitive system information.",
        input_schema={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        risk_tier=RiskTier.T0,
        required_capabilities=("read",),
        network=False,
        tags=("readonly", "system"),
    )

    def validate(self, args: Mapping[str, Any]) -> Mapping[str, Any]:
        return dict(args)

    def preview(self, args: Mapping[str, Any]) -> str:
        del args
        return "read basic system information"

    async def run(
        self, args: Mapping[str, Any], ctx: ToolContext
    ) -> ToolResult:
        del args
        info = {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "cpu_count": os.cpu_count(),
            "session_type": os.environ.get("XDG_SESSION_TYPE", ""),
            "desktop": os.environ.get("XDG_CURRENT_DESKTOP", ""),
        }
        return ToolResult(
            tool=self.spec.name,
            status=ResultStatus.OK,
            output=info,
            evidence=[
                Evidence(kind="system", ref="stdlib", summary="system info")
            ],
            started_at=ctx.clock.now(),
        )


class ReadTextFile:
    spec = ToolSpec(
        name="read_text_file",
        description="Read a UTF-8 text file inside configured workspace roots.",
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1, "maxLength": 4096}
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        risk_tier=RiskTier.T0,
        required_capabilities=("read",),
        scope_kind="paths",
        network=False,
        tags=("readonly", "files"),
    )

    def validate(self, args: Mapping[str, Any]) -> Mapping[str, Any]:
        return dict(args)

    def preview(self, args: Mapping[str, Any]) -> str:
        return f"read {args.get('path', '')}"

    def scope_paths(self, args: Mapping[str, Any]) -> tuple[str, ...]:
        return (str(args["path"]),)

    async def run(
        self, args: Mapping[str, Any], ctx: ToolContext
    ) -> ToolResult:
        try:
            resolved = resolve_scoped_path(args["path"], ctx.workspace_roots)
        except Exception as exc:  # noqa: BLE001 - scope errors become tool errors
            return ToolResult(
                tool=self.spec.name,
                status=ResultStatus.DENIED,
                error=str(exc),
                started_at=ctx.clock.now(),
            )
        if not resolved.exists():
            return ToolResult(
                tool=self.spec.name,
                status=ResultStatus.NOT_FOUND,
                error=f"file not found: {args['path']}",
                started_at=ctx.clock.now(),
            )
        if not resolved.is_file():
            return ToolResult(
                tool=self.spec.name,
                status=ResultStatus.FAILED,
                error="path is not a regular file",
                started_at=ctx.clock.now(),
            )
        raw = resolved.read_bytes()[: _READ_CAP + 1]
        truncated = len(raw) > _READ_CAP
        payload = raw[:_READ_CAP]
        if b"\x00" in payload:
            return ToolResult(
                tool=self.spec.name,
                status=ResultStatus.FAILED,
                error="binary file is not supported",
                started_at=ctx.clock.now(),
            )
        text = payload.decode("utf-8", errors="replace")
        digest = hashlib.sha256(raw[: _READ_CAP]).hexdigest()
        return ToolResult(
            tool=self.spec.name,
            status=ResultStatus.OK,
            output={
                "path": str(resolved),
                "text": text,
                "truncated": truncated,
            },
            evidence=[
                Evidence(
                    kind="file",
                    ref=str(resolved),
                    sha256=digest,
                    summary="text file read",
                    size=len(raw),
                )
            ],
            started_at=ctx.clock.now(),
        )


def default_readonly_tools() -> list[Any]:
    return [GetSystemInfo(), ReadTextFile()]


def workspace_root_for(ctx: ToolContext) -> Path:
    if not ctx.workspace_roots:
        raise ValueError("no workspace root configured")
    return Path(ctx.workspace_roots[0])
