"""Acceptance 4: harmless read-only tools."""

from __future__ import annotations

import asyncio
from pathlib import Path

from rei.assistant.core.cancellation import CancellationToken
from rei.assistant.core.clock import FakeClock
from rei.assistant.core.session import Session
from rei.assistant.tools.base import ToolContext
from rei.assistant.tools.builtin_readonly import (
    GetSystemInfo,
    ReadTextFile,
    default_readonly_tools,
    workspace_root_for,
)
from rei.assistant.tools.results import ResultStatus


def _ctx(workspace: Path, clock: FakeClock | None = None) -> ToolContext:
    clock = clock or FakeClock(1.0)
    return ToolContext(
        trace_id="t",
        session=Session(clock=clock),
        token=CancellationToken(),
        clock=clock,
        workspace_roots=(workspace,),
    )


def test_default_readonly_tools_and_system_info(workspace: Path) -> None:
    tools = default_readonly_tools()
    assert [tool.spec.name for tool in tools] == ["get_system_info", "read_text_file"]
    assert all(tool.spec.network is False for tool in tools)
    result = asyncio.run(GetSystemInfo().run({}, _ctx(workspace)))
    assert result.status is ResultStatus.OK
    assert set(result.output) >= {
        "system",
        "release",
        "machine",
        "python",
        "cpu_count",
        "session_type",
        "desktop",
    }
    assert result.evidence[0].kind == "system"
    assert workspace_root_for(_ctx(workspace)) == workspace


def test_workspace_root_for_missing(workspace: Path) -> None:
    ctx = _ctx(workspace)
    ctx.workspace_roots = ()
    try:
        workspace_root_for(ctx)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_read_text_file_success_and_truncation(workspace: Path) -> None:
    tool = ReadTextFile()
    file = workspace / "hello.txt"
    file.write_text("héllo", encoding="utf-8")
    result = asyncio.run(tool.run({"path": "hello.txt"}, _ctx(workspace)))
    assert result.status is ResultStatus.OK
    assert result.output["text"] == "héllo"
    assert result.output["truncated"] is False
    assert result.evidence[0].kind == "file"
    assert len(result.evidence[0].sha256) == 64
    assert result.evidence[0].size == len("héllo".encode())

    big = workspace / "big.txt"
    big.write_text("a" * 70_000, encoding="utf-8")
    truncated = asyncio.run(tool.run({"path": "big.txt"}, _ctx(workspace)))
    assert truncated.status is ResultStatus.OK
    assert truncated.output["truncated"] is True
    assert len(truncated.output["text"]) == 64_000


def test_read_text_file_failures(workspace: Path, tmp_path: Path) -> None:
    tool = ReadTextFile()
    ctx = _ctx(workspace)
    missing = asyncio.run(tool.run({"path": "missing.txt"}, ctx))
    assert missing.status is ResultStatus.NOT_FOUND
    binary = workspace / "bin.dat"
    binary.write_bytes(b"abc\x00def")
    binary_result = asyncio.run(tool.run({"path": "bin.dat"}, ctx))
    assert binary_result.status is ResultStatus.FAILED
    assert "binary" in binary_result.error
    directory = workspace / "dir"
    directory.mkdir()
    dir_result = asyncio.run(tool.run({"path": "dir"}, ctx))
    assert dir_result.status is ResultStatus.FAILED
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    denied = asyncio.run(tool.run({"path": str(outside)}, ctx))
    assert denied.status is ResultStatus.DENIED
    traversal = asyncio.run(tool.run({"path": "../outside.txt"}, ctx))
    assert traversal.status is ResultStatus.DENIED
    denied_list = asyncio.run(tool.run({"path": ".env"}, ctx))
    assert denied_list.status is ResultStatus.DENIED
