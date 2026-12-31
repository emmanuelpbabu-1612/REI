"""Shared offline fixtures for assistant tests."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from rei.assistant.audit.log import AuditLog
from rei.assistant.config.paths import XdgPaths
from rei.assistant.config.schema import AssistantConfig, PolicyConfig
from rei.assistant.core.clock import FakeClock
from rei.assistant.memory.store import MemoryStore


@pytest.fixture
def temp_xdg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> XdgPaths:
    root = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(root / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(root / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(root / "cache"))
    monkeypatch.setenv("XDG_STATE_HOME", str(root / "state"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(root / "run"))
    monkeypatch.setenv("HOME", str(root / "home"))
    paths = XdgPaths.resolve()
    paths.ensure_dirs()
    return paths


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock(1_700_000_000.0)


@pytest.fixture
def seeded_random() -> random.Random:
    return random.Random(20261227)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "workspace"
    root.mkdir()
    return root


@pytest.fixture
def make_config(workspace: Path):
    def factory(**policy_overrides) -> AssistantConfig:
        policy_kwargs = {
            "workspace_roots": (workspace,),
        }
        policy_kwargs.update(policy_overrides)
        return AssistantConfig(policy=PolicyConfig(**policy_kwargs))

    return factory


@pytest.fixture
def memory_store(tmp_path: Path, clock: FakeClock) -> MemoryStore:
    store = MemoryStore(tmp_path / "memory.db", clock=clock)
    store.initialize()
    yield store
    store.close()


@pytest.fixture
def audit_log(tmp_path: Path, clock: FakeClock) -> AuditLog:
    return AuditLog(tmp_path / "audit.jsonl", clock=clock)
