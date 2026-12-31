"""Acceptance 7: memory CRUD, FTS search, secret rejection, permissions."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from rei.assistant.core.clock import FakeClock
from rei.assistant.memory.store import (
    MemoryItem,
    MemoryNotFound,
    MemoryStore,
    MemoryWriteRejected,
)


def _item(
    key: str = "editor",
    value: str = "I prefer niri with alacritty",
    *,
    kind: str = "preference",
    **overrides,
) -> MemoryItem:
    kwargs = {
        "kind": kind,
        "key": key,
        "value": value,
        "source": "test",
        "provenance": "user_typed",
        "confirmed_by_user": True,
    }
    kwargs.update(overrides)
    return MemoryItem(**kwargs)


def test_schema_init_and_permissions(tmp_path: Path, clock: FakeClock) -> None:
    path = tmp_path / "nested" / "memory.db"
    store = MemoryStore(path, clock=clock)
    assert not path.exists()
    store.initialize()
    assert path.exists()
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700
    # Initializing twice is safe and keeps data.
    store.put(_item())
    store.close()
    reopened = MemoryStore(path, clock=clock)
    reopened.initialize()
    assert len(reopened.list()) == 1
    reopened.close()
    conn = sqlite3.connect(path)
    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert {"memories", "memories_fts", "schema_version"} <= tables
    conn.close()


def test_crud_and_export_wipe(memory_store: MemoryStore, clock: FakeClock) -> None:
    initial_now = clock.now()
    first_id = memory_store.put(_item())
    item = memory_store.get(first_id)
    assert item.key == "editor"
    assert item.created_at == initial_now
    assert item.updated_at == initial_now
    assert item.confirmed_by_user is True
    clock.advance(1.0)
    second_id = memory_store.put(
        _item("terminal", "use kitty", kind="fact", expires_at=None)
    )
    assert first_id != second_id
    assert [i.id for i in memory_store.list()] == [first_id, second_id]
    assert [i.id for i in memory_store.list(kind="fact")] == [second_id]

    clock.advance(5.0)
    memory_store.edit(first_id, "I prefer niri with foot")
    edited = memory_store.get(first_id)
    assert edited.value == "I prefer niri with foot"
    assert edited.updated_at == clock.now()
    assert edited.created_at == initial_now

    data = json.loads(memory_store.export_json())
    assert {entry["id"] for entry in data} == {first_id, second_id}

    memory_store.delete(second_id)
    with pytest.raises(MemoryNotFound):
        memory_store.get(second_id)
    with pytest.raises(MemoryNotFound):
        memory_store.delete(second_id)
    with pytest.raises(MemoryNotFound):
        memory_store.edit("missing", "x")

    memory_store.wipe()
    assert memory_store.list() == []
    assert json.loads(memory_store.export_json()) == []


def test_secret_and_unconfirmed_writes_rejected(memory_store: MemoryStore) -> None:
    with pytest.raises(MemoryWriteRejected, match="secret"):
        memory_store.put(_item(key="token", value="ghp_" + "a" * 36))
    with pytest.raises(MemoryWriteRejected, match="secret"):
        memory_store.put(_item(value="password=hunter2"))
    with pytest.raises(MemoryWriteRejected, match="confirmation"):
        memory_store.put(_item(confirmed_by_user=False))
    with pytest.raises(MemoryWriteRejected):
        memory_store.put(_item(key="  "))
    with pytest.raises(MemoryWriteRejected):
        memory_store.put(_item(value="  "))
    item_id = memory_store.put(_item())
    with pytest.raises(MemoryWriteRejected, match="secret"):
        memory_store.edit(item_id, "my api_key=abcd1234")
    with pytest.raises(MemoryWriteRejected, match="confirmation"):
        memory_store.edit(item_id, "fine", confirmed_by_user=False)
    assert memory_store.get(item_id).value == "I prefer niri with alacritty"


def test_fts_search_and_expiry(memory_store: MemoryStore, clock: FakeClock) -> None:
    first = memory_store.put(_item("editor", "niri compositor workspace"))
    clock.advance(1.0)
    second = memory_store.put(_item("shell", "fish shell prompt"))
    clock.advance(1.0)
    assert [i.id for i in memory_store.search("niri")] == [first]
    assert [i.id for i in memory_store.search("fish prompt")] == [second]
    assert memory_store.search("niri fish") == []
    assert memory_store.search("!!!") == []
    # FTS operators from user input are quoted, not interpreted.
    assert memory_store.search('niri OR "fish"') == []
    memory_store.edit(first, "compositor updated")
    assert [i.id for i in memory_store.search("updated")] == [first]
    assert memory_store.search("niri") == []

    memory_store.put(
        _item("temporary", "expires soon", expires_at=clock.now() + 10.0)
    )
    assert len(memory_store.list()) == 3
    clock.advance(10.0)
    assert [i.key for i in memory_store.list()] == ["editor", "shell"]
    assert memory_store.search("expires") == []
