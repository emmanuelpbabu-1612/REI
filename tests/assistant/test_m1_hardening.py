"""Targeted tests for remaining mutation-hardening requirements."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

from rei.assistant.config.paths import XdgPaths
from rei.assistant.config.schema import AssistantConfig, PolicyConfig
from rei.assistant.core import ipc as ipc_module
from rei.assistant.core.clock import FakeClock
from rei.assistant.core.daemon import AssistantDaemon
from rei.assistant.core.ipc import (
    ClientConnection,
    ClientMessage,
    IpcClient,
    IpcServer,
    decode_message,
    encode_message,
)
from rei.assistant.llm.base import LLMChunk, ToolCallProposal
from rei.assistant.llm.fake import FakeLLM
from rei.assistant.voice.endpointing import Endpointer, EndpointerConfig
from rei.assistant.voice.speech_renderer import render_for_speech
from rei.assistant.voice.streaming_vad import StreamingVAD, StreamingVADConfig


def test_endpointer_pre_roll_length_max_utterance_and_flush() -> None:
    cfg = EndpointerConfig(
        sample_rate=16000,
        frame_ms=20,
        pre_roll_ms=300,
        onset_confirm_frames=2,
        trailing_silence_ms=200,
        min_utterance_ms=40,
        max_utterance_ms=200,
    )
    frame_len = cfg.frame_samples
    speech = np.ones(frame_len, dtype=np.float32) * 0.1
    silence = np.zeros(frame_len, dtype=np.float32)
    assert cfg.pre_roll_frames == 15

    # Pre-roll: 5 silence frames (100 ms) are prepended before speech onset.
    ep = Endpointer(cfg)
    for _ in range(5):
        assert ep.push_frame(silence, False) is None
    assert ep.push_frame(speech, True) is None
    assert ep.push_frame(speech, True) is None
    assert ep.in_speech
    # Flush emits the in-progress utterance with pre-roll + speech frames.
    event = ep.flush()
    assert event is not None
    assert event.reason == "flush"
    assert event.duration_ms == 7 * cfg.frame_ms
    assert event.audio.size == 7 * frame_len
    assert np.allclose(event.audio[: 5 * frame_len], 0.0)
    assert np.allclose(event.audio[5 * frame_len :], 0.1)
    assert ep.flush() is None

    # Max-utterance enforcement cuts off exactly at max_utterance_ms.
    ep2 = Endpointer(cfg)
    max_event = None
    for _ in range(30):
        max_event = ep2.push_frame(speech, True)
        if max_event is not None:
            break
    assert max_event is not None
    assert max_event.reason == "max_length"
    assert max_event.duration_ms == cfg.max_utterance_ms
    assert max_event.audio.size == cfg.max_utterance_frames * frame_len

    # A longer silence history is truncated to exactly the configured pre-roll.
    cfg_pre = EndpointerConfig(
        sample_rate=16000,
        frame_ms=20,
        pre_roll_ms=300,
        onset_confirm_frames=2,
        trailing_silence_ms=200,
        min_utterance_ms=40,
        max_utterance_ms=1000,
    )
    ep_pre = Endpointer(cfg_pre)
    for _ in range(20):
        assert ep_pre.push_frame(silence, False) is None
    assert ep_pre.push_frame(speech, True) is None
    assert ep_pre.push_frame(speech, True) is None
    pre_roll_event = ep_pre.flush()
    assert pre_roll_event is not None
    assert pre_roll_event.audio.size == cfg_pre.pre_roll_frames * frame_len


def test_streaming_vad_lookahead_and_flush_behaviour() -> None:
    cfg = StreamingVADConfig(
        engine="energy",
        sample_rate=16000,
        frame_ms=20,
        threshold_db=-35.0,
        smoothing_window=5,
        hangover_frames=0,
        min_segment_duration=0.0,
    )
    assert cfg.smoothing_radius == 2
    assert cfg.lookahead_frames == 2
    frame_len = cfg.frame_length
    n_frames = 12
    chunk = np.zeros(n_frames * frame_len, dtype=np.float32)
    chunk[3 * frame_len : 7 * frame_len] = 0.2
    svad = StreamingVAD(cfg)
    out = svad.push(chunk)
    # With smoothing radius 2 the newest two frame decisions wait for lookahead.
    assert len(out) == n_frames - 2
    flushed = svad.flush()
    assert len(flushed) == 2
    assert len(svad.predictions) == n_frames
    # Flush is idempotent / no duplicate outputs.
    assert svad.flush() == []
    # min_segment_duration lookahead is ceil(seconds * 1000 / frame_ms).
    cfg_min = StreamingVADConfig(
        engine="energy", sample_rate=16000, frame_ms=20, min_segment_duration=0.05
    )
    assert cfg_min.lookahead_frames == 3


def test_speech_renderer_markdown_and_code_block_stripping() -> None:
    md = (
        "See [the docs](https://example.com/secret) and **bold** _italic_ text.\n\n"
        "```python\nprint('secret code')\n```\n"
    )
    rendered = render_for_speech(md)
    assert "the docs" in rendered
    assert "https://example.com" not in rendered
    assert "[" not in rendered and "](" not in rendered
    assert "**" not in rendered and "_italic_" not in rendered
    assert "bold" in rendered and "italic" in rendered
    assert "```" not in rendered
    assert "print('secret code')" not in rendered
    assert "code omitted" in rendered
    # Headers and inline code are stripped without losing the words.
    md2 = "# Title\nUse `niri msg` now."
    rendered2 = render_for_speech(md2)
    assert "Title" in rendered2
    assert "#" not in rendered2 and "`" not in rendered2
    table_md = "| a | b |\n|---|---|\n| 1 | 2 |\n"
    rendered_table = render_for_speech(table_md)
    assert "|" not in rendered_table
    assert "---" not in rendered_table
    assert "table details are on screen" in rendered_table.lower()


def test_ipc_confirmation_routing_only_target_connection(tmp_path: Path) -> None:
    path = tmp_path / "assistant.sock"

    async def handler(conn: ClientConnection, message) -> None:
        del conn, message

    async def scenario() -> None:
        server = IpcServer(path, clock=FakeClock(0.0))
        await server.start(handler)
        c1 = await IpcClient.open(path)
        c2 = await IpcClient.open(path)
        try:
            await c1.hello("one")
            await c1.receive()
            await c2.hello("two")
            await c2.receive()
            target = next(c for c in server.connections if c.client_name == "one")
            sent = await server.request_confirmation(
                plan_hash="sha256:" + "a" * 64,
                tier=2,
                preview="preview",
                expires_at=100.0,
                tool="fake_delete_note",
                connection=target,
            )
            assert sent == 1
            msg = await asyncio.wait_for(c1.receive(), timeout=1.0)
            assert msg is not None and msg.type == "confirmation_request"
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(c2.receive(), timeout=0.15)
        finally:
            await c1.close()
            await c2.close()
            await server.stop()

    asyncio.run(scenario())


def test_ipc_server_message_size_cap_and_unterminated_line(tmp_path: Path) -> None:
    path = tmp_path / "assistant.sock"

    async def handler(conn: ClientConnection, message) -> None:
        await conn.send_error("unexpected", "should not be reached")

    async def scenario() -> None:
        server = IpcServer(path, clock=FakeClock(0.0), max_message_bytes=256)
        await server.start(handler)
        try:
            # Message exceeds server's configured per-line limit.
            reader, writer = await asyncio.open_unix_connection(str(path))
            payload = (
                b'{"v":1,"type":"submit_text","payload":{"text":"'
                + b"a" * 400
                + b'"}}\n'
            )
            writer.write(payload)
            await writer.drain()
            line = await asyncio.wait_for(reader.readline(), timeout=1.0)
            msg = decode_message(line, direction="server")
            assert msg.type == "error"
            assert msg.payload["code"] == "message_too_large"
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

            # Unterminated partial line reports invalid_json instead of silent EOF.
            reader2, writer2 = await asyncio.open_unix_connection(str(path))
            writer2.write(b"{oops")
            await writer2.drain()
            if writer2.can_write_eof():
                writer2.write_eof()
            line2 = await asyncio.wait_for(reader2.readline(), timeout=1.0)
            msg2 = decode_message(line2, direction="server")
            assert msg2.type == "error"
            assert msg2.payload["code"] == "invalid_json"
            writer2.close()
            try:
                await writer2.wait_closed()
            except OSError:
                pass
        finally:
            await server.stop()

    asyncio.run(scenario())


def test_systemd_unit_rendering_and_cli(capsys) -> None:
    from rei.assistant.cli import main
    from rei.assistant.core.systemd_unit import render_user_unit

    unit = render_user_unit()
    for expected in (
        "ExecStart=",
        "rei-assistant daemon",
        "NoNewPrivileges=yes",
        "PrivateTmp=yes",
        "ProtectSystem=strict",
        "ReadWritePaths=%h/.local/share/rei",
        "ReadWritePaths=%h/.local/state/rei",
        "ReadWritePaths=%h/.cache/rei",
        "ReadWritePaths=%t/rei-assistant",
        "UMask=0077",
        "WantedBy=default.target",
    ):
        assert expected in unit
    assert main(["systemd-unit"]) == 0
    out = capsys.readouterr().out
    assert out == unit


def test_ipc_encode_message_size_cap(monkeypatch, tmp_path: Path) -> None:
    del tmp_path
    monkeypatch.setattr(ipc_module, "MAX_MESSAGE_BYTES", 128)
    with pytest.raises(ipc_module.IpcProtocolError) as info:
        encode_message(ClientMessage(type="cancel", payload={"reason": "x" * 200}))
    assert info.value.code == "message_too_large"
    small = encode_message(ClientMessage(type="cancel", payload={"reason": "ok"}))
    assert small.endswith(b"\n")


def test_panic_immediately_cancels_active_turn(tmp_path: Path) -> None:
    async def scenario() -> None:
        xdg = tmp_path / "xdg"
        paths = XdgPaths.resolve(
            env={
                "HOME": str(xdg / "home"),
                "XDG_CONFIG_HOME": str(xdg / "config"),
                "XDG_DATA_HOME": str(xdg / "data"),
                "XDG_CACHE_HOME": str(xdg / "cache"),
                "XDG_STATE_HOME": str(xdg / "state"),
                "XDG_RUNTIME_DIR": str(xdg / "run"),
            },
            home=xdg / "home",
        )
        paths.ensure_dirs()
        ws = tmp_path / "ws"
        ws.mkdir()
        clock = FakeClock(10.0)
        llm = FakeLLM(clock=clock)
        llm.enqueue_tool("fake_delete_note", {"name": "x"})
        daemon = AssistantDaemon(
            AssistantConfig(policy=PolicyConfig(workspace_roots=(ws,))),
            clock=clock,
            paths=paths,
            llm=llm,
        )
        await daemon.start()
        try:
            handle = daemon.submit_text("delete x")

            async def wait_pending():
                while not daemon.confirmations.list_pending():
                    await asyncio.sleep(0.005)
                return daemon.confirmations.list_pending()[0]

            pending = await asyncio.wait_for(wait_pending(), timeout=2.0)
            daemon.panic()
            assert handle.turn.token.cancelled is True
            assert daemon.state.value in {"cancelled", "idle"}
            assert daemon.confirmations.list_pending() == []
            for _ in range(50):
                if handle.done():
                    break
                await asyncio.sleep(0.01)
            assert handle.done() is True
            outcome = await asyncio.wait_for(handle.wait(), timeout=1.0)
            assert outcome.status == "cancelled"
            assert daemon.state.value == "idle"
            resolution = daemon.confirm(pending.plan_hash, True, "typed")
            assert resolution.approved is False
            assert resolution.status in {"cancelled", "replayed"}
        finally:
            await daemon.stop()

    asyncio.run(scenario())


class _ClockAdvancingLLM:
    def __init__(self, clock: FakeClock, advance_s: float) -> None:
        self.clock = clock
        self.advance_s = advance_s
        self.calls = 0

    def capabilities(self) -> dict[str, object]:
        return {"provider": "test", "streaming": True, "tool_calls": True}

    async def stream(self, messages, tools, *, cancel, trace_id):
        del messages, tools, cancel, trace_id
        self.calls += 1
        if self.calls == 1:
            self.clock.advance(self.advance_s)
            yield LLMChunk(
                kind="tool_call",
                tool_call=ToolCallProposal(name="fake_get_time", args={}),
            )
            yield LLMChunk(kind="done")
            return
        yield LLMChunk(kind="text", text="Late answer.")
        yield LLMChunk(kind="done")


def test_wall_clock_budget_exhaustion(tmp_path: Path) -> None:
    async def scenario() -> None:
        xdg = tmp_path / "xdg"
        paths = XdgPaths.resolve(
            env={
                "HOME": str(xdg / "home"),
                "XDG_CONFIG_HOME": str(xdg / "config"),
                "XDG_DATA_HOME": str(xdg / "data"),
                "XDG_CACHE_HOME": str(xdg / "cache"),
                "XDG_STATE_HOME": str(xdg / "state"),
                "XDG_RUNTIME_DIR": str(xdg / "run"),
            },
            home=xdg / "home",
        )
        paths.ensure_dirs()
        ws = tmp_path / "ws"
        ws.mkdir()
        clock = FakeClock(10.0)
        daemon = AssistantDaemon(
            AssistantConfig(policy=PolicyConfig(workspace_roots=(ws,))),
            clock=clock,
            paths=paths,
            llm=_ClockAdvancingLLM(clock, 61.0),
        )
        await daemon.start()
        try:
            outcome = await asyncio.wait_for(
                daemon.submit_text("time").wait(), timeout=2.0
            )
            assert outcome.status == "budget_exhausted"
            assert "time budget" in outcome.reply
        finally:
            await daemon.stop()

    asyncio.run(scenario())


def test_panic_revokes_session_permissions(tmp_path: Path) -> None:
    async def scenario() -> None:
        xdg = tmp_path / "xdg"
        paths = XdgPaths.resolve(
            env={
                "HOME": str(xdg / "home"),
                "XDG_CONFIG_HOME": str(xdg / "config"),
                "XDG_DATA_HOME": str(xdg / "data"),
                "XDG_CACHE_HOME": str(xdg / "cache"),
                "XDG_STATE_HOME": str(xdg / "state"),
                "XDG_RUNTIME_DIR": str(xdg / "run"),
            },
            home=xdg / "home",
        )
        paths.ensure_dirs()
        ws = tmp_path / "ws"
        ws.mkdir()
        daemon = AssistantDaemon(
            AssistantConfig(policy=PolicyConfig(workspace_roots=(ws,))),
            clock=FakeClock(10.0),
            paths=paths,
        )
        await daemon.start()
        try:
            daemon.session.permissions.add("workspace")
            daemon.panic()
            assert daemon.session.permissions == set()
        finally:
            await daemon.stop()

    asyncio.run(scenario())
