"""Layered configuration loading and secret providers."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, Protocol

from ..core.network import NetworkMode
from ..memory.secrets import SecretDetector
from .paths import XdgPaths
from .schema import (
    AssistantConfig,
    ConfigError,
    DoctorConfig,
    LlmConfig,
    LoggingConfig,
    MemoryConfig,
    ModelResidencyConfig,
    NetworkConfig,
    PolicyConfig,
    UiConfig,
    VoiceConfig,
)

ENV_PREFIX = "REI_ASSISTANT__"
LEGACY_ENV_PREFIX = "REI_ASSISTANT_"
_SECRET_KEY_MARKERS = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "private_key",
    "credential",
)


class SecretsError(RuntimeError):
    """Raised when a secret provider is unavailable."""


class Secrets(Protocol):
    def get(self, name: str) -> str | None: ...

    def set(self, name: str, value: str) -> None: ...

    def delete(self, name: str) -> None: ...


@dataclass
class EnvSecrets:
    env: Mapping[str, str] = None  # type: ignore[assignment]
    prefix: str = LEGACY_ENV_PREFIX

    def __post_init__(self) -> None:
        if self.env is None:
            self.env = os.environ

    def get(self, name: str) -> str | None:
        return self.env.get(self.prefix + name) or self.env.get(name)

    def set(self, name: str, value: str) -> None:
        if self.env is not os.environ:
            raise SecretsError("environment secrets are read-only")
        os.environ[self.prefix + name] = value

    def delete(self, name: str) -> None:
        if self.env is not os.environ:
            raise SecretsError("environment secrets are read-only")
        self.env.pop(self.prefix + name, None)
        self.env.pop(name, None)


class KeyringSecrets:
    """Secret Service provider; imports keyring lazily."""

    def __init__(self, service: str = "rei-assistant") -> None:
        self.service = service

    @staticmethod
    def _keyring() -> Any:
        try:
            import keyring
        except Exception as exc:
            raise SecretsError(
                "keyring package is not installed; install the approved "
                "assistant extras or use environment variables"
            ) from exc
        return keyring

    def get(self, name: str) -> str | None:
        return self._keyring().get_password(self.service, name)

    def set(self, name: str, value: str) -> None:
        self._keyring().set_password(self.service, name, value)

    def delete(self, name: str) -> None:
        self._keyring().delete_password(self.service, name)


class FakeSecrets:
    def __init__(self, values: Mapping[str, str] | None = None) -> None:
        self._values = dict(values or {})
        self.deleted: list[str] = []

    def get(self, name: str) -> str | None:
        return self._values.get(name)

    def set(self, name: str, value: str) -> None:
        self._values[name] = value

    def delete(self, name: str) -> None:
        self.deleted.append(name)
        self._values.pop(name, None)


_SECTION_TYPES: dict[str, type[Any]] = {
    "policy": PolicyConfig,
    "network": NetworkConfig,
    "memory": MemoryConfig,
    "voice": VoiceConfig,
    "llm": LlmConfig,
    "logging": LoggingConfig,
    "doctor": DoctorConfig,
    "model_residency": ModelResidencyConfig,
    "ui": UiConfig,
}


def _contains_secret_key(mapping: Mapping[str, Any], path: str = "") -> str | None:
    for key, value in mapping.items():
        key_l = str(key).lower()
        full = f"{path}.{key}" if path else str(key)
        if any(marker in key_l for marker in _SECRET_KEY_MARKERS):
            return full
        if isinstance(value, Mapping):
            nested = _contains_secret_key(value, full)
            if nested:
                return nested
    return None


def _check_no_secrets_in_toml(data: Mapping[str, Any]) -> None:
    bad_key = _contains_secret_key(data)
    if bad_key:
        raise ConfigError(
            f"secret-like key {bad_key!r} is not allowed in TOML; "
            "use environment variables or the keyring"
        )
    detector = SecretDetector()

    def walk(value: Any, path: str) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                walk(item, f"{path}.{key}" if path else str(key))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{path}[{index}]")
        elif isinstance(value, str) and detector.contains_secret(value):
            raise ConfigError(
                f"secret-looking value at {path!r} is not allowed in TOML"
            )

    walk(data, "")


def _coerce(
    value: Any,
    current: Any,
    *,
    field_name: str,
    path_items: bool = False,
) -> Any:
    if isinstance(current, bool):
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"1", "true", "yes", "on"}:
                return True
            if lowered in {"0", "false", "no", "off"}:
                return False
        raise ConfigError(f"{field_name} must be a boolean")

    if isinstance(current, int):
        if isinstance(value, bool):
            raise ConfigError(f"{field_name} must be an integer")
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{field_name} must be an integer") from exc

    if isinstance(current, float):
        if isinstance(value, bool):
            raise ConfigError(f"{field_name} must be a number")
        try:
            return float(value)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{field_name} must be a number") from exc

    if isinstance(current, NetworkMode):
        try:
            return NetworkMode(str(value))
        except ValueError as exc:
            raise ConfigError(
                f"{field_name} must be offline|allow_listed_providers|open"
            ) from exc

    if isinstance(current, frozenset):
        if isinstance(value, str):
            items = [part.strip() for part in value.split(",") if part.strip()]
        elif isinstance(value, (list, tuple, set, frozenset)):
            items = [str(part).strip() for part in value if str(part).strip()]
        else:
            raise ConfigError(f"{field_name} must be a list of strings")
        return frozenset(items)

    if isinstance(current, tuple):
        if isinstance(value, str):
            separator = os.pathsep if current and isinstance(
                current[0], Path
            ) else ","
            items = [part.strip() for part in value.split(separator) if part.strip()]
        elif isinstance(value, (list, tuple, set, frozenset)):
            items = [part for part in value]
        else:
            raise ConfigError(f"{field_name} must be a list")
        if path_items or (current and isinstance(current[0], Path)):
            return tuple(Path(str(item)).expanduser() for item in items)
        return tuple(str(item) for item in items)

    if isinstance(current, str):
        if isinstance(value, (dict, list)):
            raise ConfigError(f"{field_name} must be a string")
        return str(value)

    return value


def _apply_mapping(
    config: AssistantConfig,
    mapping: Mapping[str, Any],
    *,
    source: str,
) -> AssistantConfig:
    unknown_sections = set(mapping) - set(_SECTION_TYPES)
    if unknown_sections:
        raise ConfigError(
            f"unknown config section(s) in {source}: {sorted(unknown_sections)}"
        )
    current: dict[str, Any] = {
        section: getattr(config, section) for section in _SECTION_TYPES
    }
    for section_name, section_values in mapping.items():
        section_cls = _SECTION_TYPES[section_name]
        if not isinstance(section_values, Mapping):
            raise ConfigError(f"config section {section_name!r} must be a table")
        section_obj = current[section_name]
        valid_fields = {f.name for f in fields(section_cls)}
        unknown = set(section_values) - valid_fields
        if unknown:
            raise ConfigError(
                f"unknown key(s) in [{section_name}] from {source}: {sorted(unknown)}"
            )
        updates = {}
        for key, value in section_values.items():
            existing = getattr(section_obj, key)
            updates[key] = _coerce(
                value,
                existing,
                field_name=f"{section_name}.{key}",
                path_items=(section_name == "policy" and key == "workspace_roots"),
            )
        current[section_name] = replace(section_obj, **updates)
    result = AssistantConfig(**current)
    result.validate()
    return result


def _apply_env(
    config: AssistantConfig,
    env: Mapping[str, str],
) -> AssistantConfig:
    mapping: dict[str, dict[str, Any]] = {}
    for key, value in env.items():
        remainder: str | None = None
        if key.startswith(ENV_PREFIX):
            remainder = key[len(ENV_PREFIX) :].lower()
        elif key.startswith(LEGACY_ENV_PREFIX):
            remainder = key[len(LEGACY_ENV_PREFIX) :].lower()
        if not remainder:
            continue
        for section_name in sorted(_SECTION_TYPES, key=len, reverse=True):
            for separator in ("__", "_"):
                prefix = section_name + separator
                if remainder.startswith(prefix):
                    field = remainder[len(prefix) :]
                    if field:
                        mapping.setdefault(section_name, {})[field] = value
                    break
            else:
                continue
            break
    if not mapping:
        return config
    # Accept both REI_ASSISTANT__SECTION__FIELD and REI_ASSISTANT_SECTION_FIELD.
    return _apply_mapping(config, mapping, source="environment")


def _apply_overrides(
    config: AssistantConfig,
    overrides: Mapping[str, Any],
) -> AssistantConfig:
    if not overrides:
        return config
    nested: dict[str, dict[str, Any]] = {}
    for dotted, value in overrides.items():
        section, _, field = dotted.partition(".")
        if not field:
            raise ConfigError(f"override {dotted!r} must be section.field")
        nested.setdefault(section, {})[field] = value
    return _apply_mapping(config, nested, source="CLI")


def load_config(
    *,
    config_path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    cli_overrides: Mapping[str, Any] | None = None,
    home: str | Path | None = None,
) -> AssistantConfig:
    env_map = os.environ if env is None else env
    paths = XdgPaths.resolve(env_map, home=home)
    path = Path(config_path) if config_path is not None else paths.config_file
    toml_data: Mapping[str, Any] = {}
    if path.exists():
        try:
            raw = path.read_bytes()
            toml_data = tomllib.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            raise ConfigError(f"cannot read config {path}: {exc}") from exc
        if not isinstance(toml_data, Mapping):
            raise ConfigError("config root must be a table")
        _check_no_secrets_in_toml(toml_data)
    config = AssistantConfig()
    if toml_data:
        config = _apply_mapping(config, toml_data, source=str(path))
    config = _apply_env(config, env_map)
    config = _apply_overrides(config, cli_overrides or {})
    config.validate()
    return config


def config_to_dict(config: AssistantConfig) -> dict[str, Any]:
    """Serialize config to plain data (secrets redacted elsewhere)."""

    def convert(value: Any) -> Any:
        if is_dataclass(value) and not isinstance(value, type):
            return {
                f.name: convert(getattr(value, f.name)) for f in fields(value)
            }
        if isinstance(value, NetworkMode):
            return value.value
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (frozenset, tuple, list, set)):
            return [convert(item) for item in value]
        if isinstance(value, Mapping):
            return {str(k): convert(v) for k, v in value.items()}
        return value

    return convert(config)
