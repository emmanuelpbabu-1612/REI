"""Deterministic fake tools used by A1 tests and demos."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..core.cancellation import CancelledError
from ..core.session import Session
from ..policy.tiers import RiskTier
from .base import ToolContext, ToolSpec
from .results import Evidence, ResultStatus, ToolResult


def _elapsed_ms(ctx: ToolContext, started: float) -> float:
    return max(0.0, (ctx.clock.monotonic() - started) * 1000.0)


class _BaseTool:
    spec: ToolSpec

    def validate(self, args: Mapping[str, Any]) -> Mapping[str, Any]:
        return dict(args)

    def preview(self, args: Mapping[str, Any]) -> str:
        return json.dumps(dict(args), sort_keys=True, default=str)


class FakeEcho(_BaseTool):
    spec = ToolSpec(
        name="fake_echo",
        description="Echo text back (A1 fake tool).",
        input_schema={
            "type": "object",
            "properties": {"text": {"type": "string", "maxLength": 500}},
            "required": ["text"],
            "additionalProperties": False,
        },
        risk_tier=RiskTier.T0,
        required_capabilities=("fake",),
        network=False,
        tags=("fake",),
    )

    async def run(
        self, args: Mapping[str, Any], ctx: ToolContext
    ) -> ToolResult:
        if ctx.token.cancelled:
            raise CancelledError(ctx.token.reason or "cancelled")
        text = args["text"]
        return ToolResult(
            tool=self.spec.name,
            status=ResultStatus.OK,
            output={"text": text},
            evidence=[
                Evidence(
                    kind="fake",
                    ref="echo",
                    summary=text[:80],
                    size=len(text),
                )
            ],
            started_at=ctx.clock.now(),
            duration_ms=_elapsed_ms(ctx, ctx.clock.monotonic()),
        )


class FakeGetTime(_BaseTool):
    spec = ToolSpec(
        name="fake_get_time",
        description="Return the injected clock's current time.",
        input_schema={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        risk_tier=RiskTier.T0,
        required_capabilities=("fake",),
        network=False,
        tags=("fake",),
    )

    async def run(
        self, args: Mapping[str, Any], ctx: ToolContext
    ) -> ToolResult:
        del args
        now = ctx.clock.now()
        return ToolResult(
            tool=self.spec.name,
            status=ResultStatus.OK,
            output={"epoch": now, "iso": f"epoch:{now:.3f}"},
            evidence=[Evidence(kind="clock", ref="system", summary=f"{now:.3f}")],
            started_at=now,
        )


class FakeCreateNote(_BaseTool):
    spec = ToolSpec(
        name="fake_create_note",
        description="Create a reversible note file inside the fake workspace.",
        input_schema={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "pattern": r"^[A-Za-z0-9_-]+$",
                },
                "content": {"type": "string", "maxLength": 2000},
            },
            "required": ["name", "content"],
            "additionalProperties": False,
        },
        risk_tier=RiskTier.T1,
        required_capabilities=("workspace",),
        scope_kind="paths",
        supports_undo=True,
        network=False,
        tags=("fake", "workspace"),
    )

    @staticmethod
    def _target(ctx: ToolContext, name: str) -> Path:
        if not ctx.workspace_roots:
            raise ValueError("no workspace root configured")
        return Path(ctx.workspace_roots[0]) / "notes" / f"{name}.txt"

    def scope_paths(self, args: Mapping[str, Any]) -> tuple[str, ...]:
        return (f"notes/{args['name']}.txt",)

    async def run(
        self, args: Mapping[str, Any], ctx: ToolContext
    ) -> ToolResult:
        if ctx.token.cancelled:
            raise CancelledError(ctx.token.reason or "cancelled")
        target = self._target(ctx, args["name"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(args["content"], encoding="utf-8")
        return ToolResult(
            tool=self.spec.name,
            status=ResultStatus.OK,
            output={"path": str(target), "name": args["name"]},
            evidence=[
                Evidence(
                    kind="file",
                    ref=str(target),
                    summary="note created",
                    size=len(args["content"]),
                )
            ],
            started_at=ctx.clock.now(),
        )


class FakeDeleteNote(_BaseTool):
    spec = ToolSpec(
        name="fake_delete_note",
        description="Delete a note file inside the fake workspace (T2).",
        input_schema={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "pattern": r"^[A-Za-z0-9_-]+$",
                }
            },
            "required": ["name"],
            "additionalProperties": False,
        },
        risk_tier=RiskTier.T2,
        required_capabilities=("workspace",),
        scope_kind="paths",
        network=False,
        tags=("fake", "workspace"),
    )

    def scope_paths(self, args: Mapping[str, Any]) -> tuple[str, ...]:
        return (f"notes/{args['name']}.txt",)

    async def run(
        self, args: Mapping[str, Any], ctx: ToolContext
    ) -> ToolResult:
        if ctx.token.cancelled:
            raise CancelledError(ctx.token.reason or "cancelled")
        if not ctx.workspace_roots:
            return ToolResult(
                tool=self.spec.name,
                status=ResultStatus.FAILED,
                error="no workspace root configured",
                started_at=ctx.clock.now(),
            )
        target = Path(ctx.workspace_roots[0]) / "notes" / f"{args['name']}.txt"
        if not target.exists():
            return ToolResult(
                tool=self.spec.name,
                status=ResultStatus.NOT_FOUND,
                error=f"note not found: {args['name']}",
                started_at=ctx.clock.now(),
            )
        target.unlink()
        return ToolResult(
            tool=self.spec.name,
            status=ResultStatus.OK,
            output={"deleted": args["name"]},
            evidence=[
                Evidence(kind="file", ref=str(target), summary="note deleted")
            ],
            started_at=ctx.clock.now(),
        )


class FakeFail(_BaseTool):
    spec = ToolSpec(
        name="fake_fail",
        description="Always fail; used for honesty tests.",
        input_schema={
            "type": "object",
            "properties": {"reason": {"type": "string", "maxLength": 200}},
            "additionalProperties": False,
        },
        risk_tier=RiskTier.T0,
        required_capabilities=("fake",),
        network=False,
        tags=("fake",),
    )

    async def run(
        self, args: Mapping[str, Any], ctx: ToolContext
    ) -> ToolResult:
        reason = str(args.get("reason", "simulated failure"))
        return ToolResult(
            tool=self.spec.name,
            status=ResultStatus.FAILED,
            error=reason,
            started_at=ctx.clock.now(),
        )


class FakeSend(_BaseTool):
    spec = ToolSpec(
        name="fake_send",
        description="Simulated external send (T3, disabled by default).",
        input_schema={
            "type": "object",
            "properties": {"message": {"type": "string", "maxLength": 500}},
            "required": ["message"],
            "additionalProperties": False,
        },
        risk_tier=RiskTier.T3,
        required_capabilities=("network",),
        network=True,
        tags=("fake", "external"),
    )

    async def run(
        self, args: Mapping[str, Any], ctx: ToolContext
    ) -> ToolResult:
        return ToolResult(
            tool=self.spec.name,
            status=ResultStatus.OK,
            output={"sent": args["message"]},
            evidence=[Evidence(kind="fake", ref="send", summary="simulated send")],
            started_at=ctx.clock.now(),
        )


class FakeNetworkFetch(_BaseTool):
    spec = ToolSpec(
        name="fake_network_fetch",
        description="Simulated network fetch; never opens a socket.",
        input_schema={
            "type": "object",
            "properties": {"domain": {"type": "string", "minLength": 1}},
            "required": ["domain"],
            "additionalProperties": False,
        },
        risk_tier=RiskTier.T0,
        required_capabilities=("network",),
        scope_kind="domains",
        network=True,
        tags=("fake", "network"),
    )

    async def run(
        self, args: Mapping[str, Any], ctx: ToolContext
    ) -> ToolResult:
        return ToolResult(
            tool=self.spec.name,
            status=ResultStatus.OK,
            output={"domain": args["domain"], "body": "fake response"},
            evidence=[
                Evidence(kind="fake", ref=str(args["domain"]), summary="fake page")
            ],
            started_at=ctx.clock.now(),
        )


def default_fake_tools() -> list[_BaseTool]:
    return [
        FakeEcho(),
        FakeGetTime(),
        FakeCreateNote(),
        FakeDeleteNote(),
        FakeFail(),
        FakeSend(),
        FakeNetworkFetch(),
    ]


def make_session() -> Session:
    return Session()
