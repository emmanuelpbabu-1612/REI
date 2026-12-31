"""Acceptance 4: deterministic fake tool behaviour."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from rei.assistant.core.cancellation import CancellationToken, CancelledError
from rei.assistant.core.clock import FakeClock
from rei.assistant.core.session import Session
from rei.assistant.tools.base import ToolContext
from rei.assistant.tools.builtin_fake import (
    FakeCreateNote,
    FakeDeleteNote,
    FakeEcho,
    FakeFail,
    FakeGetTime,
    FakeNetworkFetch,
    FakeSend,
    default_fake_tools,
    make_session,
)
from rei.assistant.tools.results import ResultStatus


def _ctx(
    clock: FakeClock,
    workspace: Path,
    *,
    token: CancellationToken | None = None,
) -> ToolContext:
    return ToolContext(
        trace_id="trace-1",
        session=Session(clock=clock),
        token=token or CancellationToken(),
        clock=clock,
        workspace_roots=(workspace,),
    )


def test_default_fake_tools_and_session_helper() -> None:
    names = [tool.spec.name for tool in default_fake_tools()]
    assert names == [
        "fake_echo",
        "fake_get_time",
        "fake_create_note",
        "fake_delete_note",
        "fake_fail",
        "fake_send",
        "fake_network_fetch",
    ]
    assert all(tool.spec.network is False for tool in default_fake_tools() if tool.spec.name not in {"fake_send", "fake_network_fetch"})
    session = make_session()
    assert "fake" in session.capabilities


def test_fake_echo_returns_evidence() -> None:
    clock = FakeClock(50.0)
    tool = FakeEcho()
    result = asyncio.run(tool.run({"text": "hello"}, _ctx(clock, Path("/tmp"))))
    assert result.status is ResultStatus.OK
    assert result.output == {"text": "hello"}
    assert result.tool == "fake_echo"
    assert result.evidence[0].kind == "fake"
    assert result.evidence[0].size == 5
    assert result.started_at == 50.0


def test_fake_echo_honours_cancellation() -> None:
    token = CancellationToken()
    token.cancel("stop now")
    with pytest.raises(CancelledError, match="stop now"):
        asyncio.run(
            FakeEcho().run({"text": "x"}, _ctx(FakeClock(1.0), Path("/tmp"), token=token))
        )


def test_fake_get_time_uses_injected_clock() -> None:
    clock = FakeClock(1234.5)
    result = asyncio.run(FakeGetTime().run({}, _ctx(clock, Path("/tmp"))))
    assert result.status is ResultStatus.OK
    assert result.output == {"epoch": 1234.5, "iso": "epoch:1234.500"}
    assert result.evidence[0].kind == "clock"


def test_fake_create_and_delete_note_roundtrip(workspace: Path) -> None:
    clock = FakeClock(10.0)
    ctx = _ctx(clock, workspace)
    create = FakeCreateNote()
    assert create.scope_paths({"name": "demo"}) == ("notes/demo.txt",)
    created = asyncio.run(create.run({"name": "demo", "content": "hello"}, ctx))
    assert created.status is ResultStatus.OK
    target = workspace / "notes" / "demo.txt"
    assert target.read_text(encoding="utf-8") == "hello"
    assert created.output["path"] == str(target)
    assert created.evidence[0].kind == "file"

    delete = FakeDeleteNote()
    assert delete.scope_paths({"name": "demo"}) == ("notes/demo.txt",)
    deleted = asyncio.run(delete.run({"name": "demo"}, ctx))
    assert deleted.status is ResultStatus.OK
    assert deleted.output == {"deleted": "demo"}
    assert not target.exists()
    missing = asyncio.run(delete.run({"name": "demo"}, ctx))
    assert missing.status is ResultStatus.NOT_FOUND
    assert "not found" in missing.error


def test_fake_create_note_requires_workspace(tmp_path: Path) -> None:
    clock = FakeClock(1.0)
    ctx = _ctx(clock, tmp_path)
    ctx.workspace_roots = ()
    with pytest.raises(ValueError):
        asyncio.run(FakeCreateNote().run({"name": "x", "content": "y"}, ctx))
    result = asyncio.run(FakeDeleteNote().run({"name": "x"}, ctx))
    assert result.status is ResultStatus.FAILED


def test_fake_fail_send_and_fetch() -> None:
    clock = FakeClock(1.0)
    ctx = _ctx(clock, Path("/tmp"))
    failed = asyncio.run(FakeFail().run({"reason": "nope"}, ctx))
    assert failed.status is ResultStatus.FAILED
    assert failed.error == "nope"
    default_failed = asyncio.run(FakeFail().run({}, ctx))
    assert default_failed.error == "simulated failure"
    sent = asyncio.run(FakeSend().run({"message": "hi"}, ctx))
    assert sent.status is ResultStatus.OK
    assert sent.output == {"sent": "hi"}
    assert FakeSend.spec.network is True
    assert FakeSend.spec.risk_tier.value == 3
    fetched = asyncio.run(FakeNetworkFetch().run({"domain": "example.com"}, ctx))
    assert fetched.status is ResultStatus.OK
    assert fetched.output == {"domain": "example.com", "body": "fake response"}
    assert FakeNetworkFetch.spec.network is True
    assert FakeNetworkFetch.spec.scope_kind == "domains"
