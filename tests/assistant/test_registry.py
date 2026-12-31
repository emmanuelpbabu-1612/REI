"""Acceptance 4: tool registry validation and result contracts."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pytest

from rei.assistant.policy.tiers import RiskTier
from rei.assistant.tools.base import CommandSpec, ToolSpec
from rei.assistant.tools.builtin_fake import (
    FakeEcho,
    FakeSend,
    default_fake_tools,
)
from rei.assistant.tools.registry import ToolRegistry, validate_schema
from rei.assistant.tools.results import (
    Evidence,
    ResultStatus,
    ToolResult,
    ToolValidationError,
)


class _DummyTool:
    def __init__(self, spec: ToolSpec) -> None:
        self.spec = spec

    def validate(self, args: Mapping[str, Any]) -> Mapping[str, Any]:
        cleaned = dict(args)
        if "text" in cleaned and isinstance(cleaned["text"], str):
            cleaned["text"] = cleaned["text"].strip()
        return cleaned

    def preview(self, args: Mapping[str, Any]) -> str:
        return json.dumps(dict(args), sort_keys=True)

    async def run(self, args, ctx):  # pragma: no cover - not executed here
        raise NotImplementedError


def _spec(**overrides: Any) -> ToolSpec:
    kwargs: dict[str, Any] = {
        "name": "dummy",
        "description": "dummy tool",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "minLength": 1, "maxLength": 10},
                "count": {"type": "integer", "minimum": 1, "maximum": 5},
                "mode": {"type": "string", "enum": ["a", "b"]},
                "flag": {"type": "boolean"},
                "items": {"type": "array", "items": {"type": "integer"}},
                "code": {"type": "string", "pattern": r"^[A-Z]{2}$"},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
        "risk_tier": RiskTier.T0,
        "required_capabilities": ("fake",),
        "network": False,
    }
    kwargs.update(overrides)
    return ToolSpec(**kwargs)


def test_command_spec_requires_network_and_carries_to_tool_spec() -> None:
    with pytest.raises(TypeError):
        CommandSpec(  # type: ignore[call-arg]
            name="run",
            description="run command",
            input_schema={"type": "object"},
        )
    command = CommandSpec(
        name="run",
        description="run command",
        input_schema={"type": "object"},
        network=True,
    )
    spec = command.to_tool_spec()
    assert command.network is True
    assert spec.network is True
    assert spec.is_command is True
    assert spec.risk_tier == RiskTier.T2


def test_spec_validation() -> None:
    assert not _spec().network
    assert _spec(network=True).network is True
    assert _spec(is_command=True).is_command is True
    with pytest.raises(ValueError):
        _spec(name="bad name!")
    with pytest.raises(ValueError):
        _spec(scope_kind="everything")
    with pytest.raises(ValueError):
        _spec(timeout_s=0)
    spec = ToolSpec(
        name="tiered",
        description="x",
        input_schema={"type": "object"},
        risk_tier=2,  # type: ignore[arg-type]
    )
    assert spec.risk_tier is RiskTier.T2


def test_register_get_list_and_duplicates() -> None:
    registry = ToolRegistry()
    first = _DummyTool(_spec(name="first"))
    second = _DummyTool(_spec(name="second", network=True))
    registry.register(first)
    registry.register(second)
    assert registry.get("first") is first
    assert [s.name for s in registry.list_specs()] == ["first", "second"]
    described = registry.describe_for_llm()
    assert described[0]["name"] == "first"
    assert described[1]["network"] is True
    with pytest.raises(ValueError, match="already registered"):
        registry.register(first)
    with pytest.raises(ToolValidationError):
        registry.get("missing")


def test_validate_schema_cases() -> None:
    schema = _spec().input_schema
    assert validate_schema({"text": "abc"}, schema) == {"text": "abc"}
    assert validate_schema(
        {
            "text": "abc",
            "count": 3,
            "mode": "a",
            "flag": True,
            "items": [1, 2],
            "code": "AB",
        },
        schema,
    )["items"] == [1, 2]
    bad_values: list[Any] = [
        {},
        {"text": 1},
        {"text": ""},
        {"text": "x" * 11},
        {"text": "x", "extra": 1},
        {"text": "x", "count": 0},
        {"text": "x", "count": 6},
        {"text": "x", "count": True},
        {"text": "x", "mode": "c"},
        {"text": "x", "flag": "yes"},
        {"text": "x", "items": ["a"]},
        {"text": "x", "code": "ab"},
    ]
    for value in bad_values:
        with pytest.raises(ToolValidationError):
            validate_schema(value, schema)


def test_validate_call_cleans_and_runs_tool_validator() -> None:
    registry = ToolRegistry()
    registry.register(_DummyTool(_spec(name="dummy")))
    call = registry.validate_call("dummy", {"text": "  hi  "})
    assert call.tool == "dummy"
    assert call.args == {"text": "hi"}
    assert call.spec.name == "dummy"
    for name, args in [
        ("missing", {"text": "hi"}),
        ("dummy", []),
        ("dummy", {"text": "hi", "extra": 1}),
        ("", {"text": "hi"}),
    ]:
        with pytest.raises(ToolValidationError):
            registry.validate_call(name, args)


def test_register_rejects_unserializable_schema() -> None:
    registry = ToolRegistry()
    spec = _spec(name="broken", input_schema={"type": "object", "x": {1, 2}})
    with pytest.raises(TypeError):
        registry.register(_DummyTool(spec))


def test_required_spec_network_for_builtin_tools() -> None:
    registry = ToolRegistry()
    for tool in default_fake_tools():
        registry.register(tool)
        assert isinstance(tool.spec.network, bool)
    assert registry.get_spec("fake_send").network is True
    assert registry.get_spec("fake_echo").network is False
    assert registry.get_spec("fake_send").risk_tier is RiskTier.T3
    echo = registry.get_spec("fake_echo")
    assert isinstance(FakeEcho().spec, ToolSpec)
    assert isinstance(FakeSend().spec, ToolSpec)
    assert echo.timeout_s > 0


def test_result_contract_evidence_and_unique_ids() -> None:
    first = ToolResult(tool="demo", status=ResultStatus.OK, output={"a": 1})
    second = ToolResult(tool="demo", status=ResultStatus.OK, output={"a": 1})
    assert first.result_id != second.result_id
    assert first.success and not ToolResult(tool="x", status=ResultStatus.FAILED).success
    evidence = Evidence(kind="file", ref="x", sha256="abc", summary="s", size=1)
    result = ToolResult(
        tool="demo",
        status=ResultStatus.OK,
        output={"x": 1},
        evidence=[evidence],
        started_at=12.5,
        duration_ms=2.0,
    )
    assert result.evidence == [evidence]
    assert dataclass_fields(result) >= {
        "result_id",
        "tool",
        "status",
        "output",
        "evidence",
        "started_at",
        "duration_ms",
        "error",
    }


def dataclass_fields(instance: Any) -> set[str]:
    return set(instance.__dict__)


@dataclass
class _DataclassProbe:
    a: int = 1
