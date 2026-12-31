"""Acceptance 8 (config part): layering, validation, secrets, XDG paths."""

from __future__ import annotations

import sys
import types
from dataclasses import replace
from pathlib import Path

import pytest

from rei.assistant.config.loader import (
    EnvSecrets,
    FakeSecrets,
    KeyringSecrets,
    SecretsError,
    config_to_dict,
    load_config,
)
from rei.assistant.config.paths import XdgPaths
from rei.assistant.config.schema import (
    AssistantConfig,
    ConfigError,
    LoggingConfig,
    MemoryConfig,
    ModelResidencyConfig,
    PolicyConfig,
    VoiceConfig,
)
from rei.assistant.core.network import NetworkMode


def test_defaults_are_safe_and_offline() -> None:
    config = load_config(env={}, home="/home/example")
    assert config.network.mode is NetworkMode.OFFLINE
    assert config.llm.provider == "fake"
    assert config.voice.enabled is False
    assert config.voice.barge_in == "ptt_only"
    assert config.policy.confirmation_ttl_s == 60.0
    assert config.doctor.min_available_ram_mb == 1024
    assert config.model_residency.idle_unload_seconds == 600.0
    assert config.policy.allow_t3 is False


def test_layering_toml_env_cli(tmp_path: Path) -> None:
    config_file = tmp_path / "assistant.toml"
    workspace = tmp_path / "ws"
    config_file.write_text(
        "\n".join(
            [
                "[policy]",
                f'workspace_roots = ["{workspace}"]',
                "confirmation_ttl_s = 30",
                "[memory]",
                "max_items = 500",
                "[logging]",
                'level = "WARNING"',
            ]
        ),
        encoding="utf-8",
    )
    env = {
        "REI_ASSISTANT__POLICY__MAX_PLAN_STEPS": "5",
        "REI_ASSISTANT_LOGGING_LEVEL": "DEBUG",
        "REI_ASSISTANT__MEMORY__MAX_ITEMS": "100",
    }
    config = load_config(
        config_path=config_file,
        env=env,
        cli_overrides={"memory.max_items": 42},
    )
    assert config.policy.workspace_roots == (workspace,)
    assert config.policy.confirmation_ttl_s == 30.0
    assert config.policy.max_plan_steps == 5
    assert config.logging.level == "DEBUG"
    assert config.memory.max_items == 42


def test_env_workspace_roots_are_paths(tmp_path: Path) -> None:
    first = tmp_path / "a"
    second = tmp_path / "b"
    config = load_config(
        env={
            "REI_ASSISTANT__POLICY__WORKSPACE_ROOTS": f"{first},{second}",
        }
    )
    assert config.policy.workspace_roots == (first, second)
    assert all(isinstance(path, Path) for path in config.policy.workspace_roots)


def test_env_false_and_network_mode(tmp_path: Path) -> None:
    config = load_config(
        env={
            "REI_ASSISTANT__POLICY__ALLOW_T3": "false",
            "REI_ASSISTANT__NETWORK__MODE": "allow_listed_providers",
            "REI_ASSISTANT__NETWORK__ALLOWED_PROVIDERS": "api.example.com",
            "REI_ASSISTANT__POLICY__ALLOWED_CAPABILITIES": "fake, read",
        }
    )
    assert config.policy.allow_t3 is False
    assert config.network.mode is NetworkMode.ALLOW_LISTED_PROVIDERS
    assert config.network.allowed_providers == ("api.example.com",)
    assert config.policy.allowed_capabilities == frozenset({"fake", "read"})


@pytest.mark.parametrize(
    "toml_text",
    [
        "[unknown]\nx = 1\n",
        "[policy]\nunknown_key = 1\n",
        "[memory]\nmax_items = true\n",
        "[memory]\nmax_items = 0\n",
        "[voice]\nframe_ms = 25\n",
        "[logging]\nlevel = 'LOUD'\n",
        "[policy]\nconfirmation_ttl_s = 0\n",
    ],
)
def test_invalid_config_is_rejected(tmp_path: Path, toml_text: str) -> None:
    config_file = tmp_path / "bad.toml"
    config_file.write_text(toml_text, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(config_path=config_file, env={})


def test_bad_toml_syntax_and_missing_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("[policy\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(config_path=bad, env={})
    assert load_config(config_path=tmp_path / "absent.toml", env={})


def test_secret_in_toml_key_or_value_is_rejected(tmp_path: Path) -> None:
    secret_key = tmp_path / "key.toml"
    secret_key.write_text('[llm]\napi_key = "abc"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="secret-like key"):
        load_config(config_path=secret_key, env={})
    secret_value = tmp_path / "value.toml"
    secret_value.write_text(
        '[llm]\nmodel = "sk-' + "a" * 24 + '"\n', encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="secret-looking value"):
        load_config(config_path=secret_value, env={})


def test_config_section_validation_errors() -> None:
    with pytest.raises(ConfigError):
        replace(AssistantConfig(), voice=VoiceConfig(frame_ms=25)).validate()
    with pytest.raises(ConfigError):
        replace(AssistantConfig(), logging=LoggingConfig(level="NOPE")).validate()
    with pytest.raises(ConfigError):
        replace(AssistantConfig(), memory=MemoryConfig(max_items=0)).validate()
    with pytest.raises(ConfigError):
        replace(
            AssistantConfig(), model_residency=ModelResidencyConfig(idle_unload_seconds=-1)
        ).validate()
    with pytest.raises(ConfigError):
        PolicyConfig(max_plan_steps=0).validate()


def test_config_to_dict_is_json_friendly(tmp_path: Path) -> None:
    config = AssistantConfig(policy=PolicyConfig(workspace_roots=(tmp_path,)))
    data = config_to_dict(config)
    assert data["network"]["mode"] == "offline"
    assert data["policy"]["workspace_roots"] == [str(tmp_path)]
    assert data["model_residency"]["idle_unload_seconds"] == 600.0


def test_env_secrets_and_fake_secrets() -> None:
    env_backed = EnvSecrets(env={"REI_ASSISTANT_TOKEN": "one", "OTHER": "two"})
    assert env_backed.get("TOKEN") == "one"
    assert env_backed.get("OTHER") == "two"
    with pytest.raises(SecretsError):
        env_backed.set("TOKEN", "changed")
    fake = FakeSecrets({"TOKEN": "x"})
    fake.set("TOKEN", "y")
    assert fake.get("TOKEN") == "y"
    fake.delete("TOKEN")
    assert fake.get("TOKEN") is None
    assert fake.deleted == ["TOKEN"]


def test_keyring_provider_uses_lazy_fake_module(monkeypatch) -> None:
    storage: dict[tuple[str, str], str] = {}

    def get_password(service: str, name: str) -> str | None:
        return storage.get((service, name))

    def set_password(service: str, name: str, value: str) -> None:
        storage[(service, name)] = value

    def delete_password(service: str, name: str) -> None:
        storage.pop((service, name), None)

    fake_module = types.SimpleNamespace(
        get_password=get_password,
        set_password=set_password,
        delete_password=delete_password,
    )
    monkeypatch.setitem(sys.modules, "keyring", fake_module)
    provider = KeyringSecrets()
    provider.set("api", "value")
    assert provider.get("api") == "value"
    provider.delete("api")
    assert provider.get("api") is None


def test_keyring_missing_reports_actionable_error(monkeypatch) -> None:
    def broken_import(name, *args, **kwargs):
        if name == "keyring":
            raise ImportError("no keyring")
        return __import__(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", broken_import)
    with pytest.raises(SecretsError, match="keyring"):
        KeyringSecrets().get("anything")


def test_xdg_paths_resolution_and_permissions(tmp_path: Path) -> None:
    env = {
        "HOME": str(tmp_path / "home"),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "XDG_RUNTIME_DIR": str(tmp_path / "run"),
    }
    paths = XdgPaths.resolve(env, home=tmp_path / "home")
    assert paths.config_file == tmp_path / "config" / "rei" / "assistant.toml"
    assert paths.memory_db_path == tmp_path / "data" / "rei" / "memory.db"
    assert paths.audit_log_path == tmp_path / "state" / "rei" / "audit.jsonl"
    assert paths.socket_path == tmp_path / "run" / "rei-assistant" / "assistant.sock"
    paths.ensure_dirs()
    for directory in (
        paths.config_dir,
        paths.data_dir,
        paths.cache_dir,
        paths.state_dir,
        paths.runtime_dir,
    ):
        assert directory.is_dir()
        assert directory.stat().st_mode & 0o777 == 0o700
