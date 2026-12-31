"""Tool registry and stdlib JSON-schema-like validator."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .base import Tool, ToolSpec
from .results import ToolValidationError


@dataclass(frozen=True)
class ValidatedCall:
    tool: str
    args: dict[str, Any]
    spec: ToolSpec


_TYPE_CHECKS = {
    "object": lambda v: isinstance(v, Mapping),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, (list, tuple)),
    "null": lambda v: v is None,
}


def validate_schema(
    value: Any,
    schema: Mapping[str, Any],
    *,
    path: str = "$",
) -> Any:
    """Validate *value* against the supported JSON-schema subset."""
    expected = schema.get("type")
    if isinstance(expected, str):
        check = _TYPE_CHECKS.get(expected)
        if check is None:
            raise ToolValidationError(f"{path}: unsupported schema type {expected!r}")
        if not check(value):
            raise ToolValidationError(f"{path}: expected {expected}")
    if "enum" in schema and value not in schema["enum"]:
        raise ToolValidationError(f"{path}: value must be one of {schema['enum']}")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise ToolValidationError(
                f"{path}: shorter than minLength {schema['minLength']}"
            )
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise ToolValidationError(
                f"{path}: longer than maxLength {schema['maxLength']}"
            )
        pattern = schema.get("pattern")
        if pattern and re.search(pattern, value) is None:
            raise ToolValidationError(f"{path}: does not match pattern")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise ToolValidationError(f"{path}: below minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise ToolValidationError(f"{path}: above maximum {schema['maximum']}")
    if isinstance(value, (list, tuple)):
        if "minItems" in schema and len(value) < schema["minItems"]:
            raise ToolValidationError(
                f"{path}: fewer than minItems {schema['minItems']}"
            )
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise ToolValidationError(
                f"{path}: more than maxItems {schema['maxItems']}"
            )
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            return [
                validate_schema(item, item_schema, path=f"{path}[{i}]")
                for i, item in enumerate(value)
            ]
    if isinstance(value, Mapping):
        properties = schema.get("properties")
        if properties is None:
            properties = {}
        if not isinstance(properties, Mapping):
            raise ToolValidationError(f"{path}: schema properties must be an object")
        required = schema.get("required", ())
        for key in required:
            if key not in value:
                raise ToolValidationError(f"{path}: missing required key {key!r}")
        if schema.get("additionalProperties") is False:
            extra = set(value) - set(properties)
            if extra:
                raise ToolValidationError(
                    f"{path}: unexpected key(s) {sorted(extra)}"
                )
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_schema = properties.get(key)
            if key_schema is None:
                if schema.get("additionalProperties") is False:
                    raise ToolValidationError(f"{path}: unexpected key {key!r}")
                cleaned[key] = item
            else:
                cleaned[key] = validate_schema(
                    item, key_schema, path=f"{path}.{key}"
                )
        return cleaned
    return value


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._order: list[str] = []

    def register(self, tool: Tool) -> None:
        spec = tool.spec
        if spec.name in self._tools:
            raise ValueError(f"tool already registered: {spec.name}")
        # Smoke-check that the input schema itself is valid JSON.
        json.dumps(dict(spec.input_schema))
        self._tools[spec.name] = tool
        self._order.append(spec.name)

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolValidationError(f"unknown tool: {name!r}") from exc

    def get_spec(self, name: str) -> ToolSpec:
        return self.get(name).spec

    def list_specs(self) -> list[ToolSpec]:
        return [self._tools[name].spec for name in self._order]

    def describe_for_llm(self) -> list[dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "input_schema": dict(spec.input_schema),
                "risk_tier": int(spec.risk_tier),
                "network": spec.network,
            }
            for spec in self.list_specs()
        ]

    def validate_call(self, name: str, args: Any) -> ValidatedCall:
        if not isinstance(name, str) or not name:
            raise ToolValidationError("tool name must be a non-empty string")
        if not isinstance(args, Mapping):
            raise ToolValidationError("tool arguments must be an object")
        tool = self.get(name)
        cleaned = validate_schema(args, tool.spec.input_schema)
        if not isinstance(cleaned, dict):
            raise ToolValidationError("tool arguments must validate to an object")
        # Run the tool's own validator for semantics beyond the schema subset.
        extra = tool.validate(cleaned)
        if not isinstance(extra, Mapping):
            raise ToolValidationError("tool.validate must return a mapping")
        return ValidatedCall(tool=name, args=dict(extra), spec=tool.spec)
