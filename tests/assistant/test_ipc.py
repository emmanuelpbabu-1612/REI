"""Acceptance 9: IPC protocol v1 codec, socket server, peer creds, bounds."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import stat
from pathlib import Path
from typing import Any

import pytest

from rei.assistant.core.clock import FakeClock
from rei.assistant.core.events import StateChanged
from rei.assistant.core.ipc import (
    MAX_MESSAGE_BYTES,
    PROTOCOL_VERSION,
    ClientConnection,
    ClientMessage,
    IpcClient,
    IpcProtocolError,
    IpcServer,
    PeerCredentials,
    ServerMessage,
    decode_message,
    encode_message,
    get_peer_credentials,
)

FIXTURES = Path(__file__).parent / "fixtures" / "ipc"
PLAN_HASH = "sha256:" + "a" * 64


def _fixture_lines(name: str) -> list[dict[str, Any]]:
    lines = (FIXTURES / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_client_golden_fixtures_decode_and_reencode() -> None:
    fixtures = _fixture_lines("client_messages.jsonl")
    assert [item["type"] for item in fixtures] == [
        "hello",
        "subscribe",
        "submit_text",
        "confirm",
        "cancel",
        "panic",
        "get_state",
    ]
    for expected in fixtures:
        raw = json.dumps(expected, separators=(",", ":"), ensure_ascii=False)
        message = decode_message(raw, direction="client")
        assert isinstance(message, ClientMessage)
        assert message.to_dict() == expected
        encoded = encode_message(message)
        assert encoded.endswith(b"\n")
        assert json.loads(encoded) == expected
        # Exact canonical bytes are stable across encode/decode.
        again = decode_message(encode_message(message), direction="client")
        assert encode_message(again) == encoded


def test_server_golden_fixtures_decode_and_reencode() -> None:
    fixtures = _fixture_lines("server_messages.jsonl")
    assert [item["type"] for item in fixtures] == [
        "hello_ok",
        "event",
        "event",
        "confirmation_request",
        "turn_result",
        "error",
    ]
    for expected in fixtures:
        message = decode_message(json.dumps(expected), direction="server")
        assert isinstance(message, ServerMessage)
        assert message.to_dict() == expected
        assert json.loads(encode_message(message)) == expected


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"   \n",
        b"not json\n",
        b"{}\n",
        b"[]\n",
        b'{"v":2,"type":"hello","payload":{"client":"x"}}\n',
        b'{"v":true,"type":"hello","payload":{"client":"x"}}\n',
        b'{"v":1,"type":"nope","payload":{}}\n',
        b'{"v":1,"type":"hello","payload":{"client":"x"},"extra":1}\n',
        b'{"v":1,"type":"hello","payload":"x"}\n',
        b'{"v":1,"type":"submit_text","payload":{}}\n',
        b'{"v":1,"type":"submit_text","payload":{"text":""}}\n',
        b'{"v":1,"type":"submit_text","payload":{"text":"x","extra":1}}\n',
        b'{"v":1,"type":"confirm","payload":{"plan_hash":"bad","approved":true,"channel":"typed"}}\n',
        b'{"v":1,"type":"confirm","payload":{"plan_hash":"' + PLAN_HASH.encode() + b'","approved":1,"channel":"typed"}}\n',
        b'{"v":1,"type":"submit_text","payload":{"text":"a","n":NaN}}\n',
        b'{"v":1,"type":"submit_text","payload":{"text":"a"}}\n{"v":1}\n',
        b"\xff\xfe\n",
    ],
)
def test_malformed_client_messages_are_rejected(raw: bytes) -> None:
    with pytest.raises(IpcProtocolError) as info:
        decode_message(raw, direction="client")
    assert info.value.code in {
        "invalid_json",
        "invalid_message",
        "unsupported_version",
        "unknown_type",
        "invalid_payload",
    }


def test_unknown_server_type_and_bad_payloads() -> None:
    with pytest.raises(IpcProtocolError) as info:
        decode_message(
            b'{"v":1,"type":"weird","payload":{}}', direction="server"
        )
    assert info.value.code == "unknown_type"
    with pytest.raises(IpcProtocolError):
        ServerMessage(type="event", payload={"kind": "nope"})
    with pytest.raises(IpcProtocolError):
        ServerMessage(
            type="event",
            payload={
                "kind": "state_changed",
                "trace_id": "t",
                "seq": True,
                "ts": 1.0,
                "from_state": "a",
                "to_state": "b",
                "trigger": "x",
            },
        )
    with pytest.raises(IpcProtocolError):
        ServerMessage(
            type="turn_result",
            payload={"trace_id": "t", "reply": "hello", "status": "weird"},
        )
    with pytest.raises(IpcProtocolError):
        ServerMessage(
            type="confirmation_request",
            payload={
                "plan_hash": "bad",
                "tier": 2,
                "preview": "x",
                "expires_at": 1.0,
            },
        )


def test_size_limit_encode_decode() -> None:
    with pytest.raises(IpcProtocolError, match="exceeds"):
        encode_message(
            ClientMessage(type="submit_text", payload={"text": "x" * 5000})
        )
    huge = b'{"v":1,"type":"submit_text","payload":{"text":"' + b"a" * (MAX_MESSAGE_BYTES + 10) + b'"}}\n'
    with pytest.raises(IpcProtocolError) as info:
        decode_message(huge, direction="client")
    assert info.value.code == "message_too_large"
    max_text = "x" * (MAX_MESSAGE_BYTES - 100)
    with pytest.raises(IpcProtocolError):
        ClientMessage(type="submit_text", payload={"text": max_text})
    assert PROTOCOL_VERSION == 1


def test_peer_credentials_on_socketpair() -> None:
    left, right = socket.socketpair()
    try:
        creds = get_peer_credentials(left)
        assert isinstance(creds, PeerCredentials)
        assert creds.uid == os.getuid()
        assert creds.pid == os.getpid()
    finally:
        left.close()
        right.close()


def test_request_id_helper_and_message_ids() -> None:
    message = ClientMessage(type="get_state", payload={}, id="req-1")
    assert message.to_dict()["id"] == "req-1"
    with pytest.raises(IpcProtocolError):
        ClientMessage(type="get_state", payload={}, id="x" * 100)
    with pytest.raises(IpcProtocolError):
        ClientMessage(type="get_state", payload={}, v=2)


def test_server_and_client_lifecycle_subscribe_confirm_broadcast(tmp_path: Path) -> None:
    path = tmp_path / "run" / "assistant.sock"
    clock = FakeClock(100.0)
    received: list[ClientMessage] = []
    server_box: list[IpcServer] = []

    async def handler(conn: ClientConnection, message: ClientMessage) -> None:
        received.append(message)
        if message.type == "submit_text":
            await conn.send(
                ServerMessage(
                    type="turn_result",
                    payload={
                        "trace_id": "t1",
                        "reply": "ok",
                        "status": "ok",
                    },
                    id=message.id,
                )
            )

    async def scenario() -> None:
        server = IpcServer(path, clock=clock, max_rate_messages=50)
        server_box.append(server)
        await server.start(handler)
        assert path.exists()
        assert stat.S_ISSOCK(path.lstat().st_mode)
        assert path.stat().st_mode & 0o777 == 0o600
        assert path.parent.stat().st_mode & 0o777 == 0o700

        client = await IpcClient.open(path)
        hello = await client.hello("tester", capabilities=["text"])
        assert hello.type == "hello"
        hello_reply = await client.receive()
        assert hello_reply is not None
        assert hello_reply.type == "hello_ok"
        assert hello_reply.id == hello.id
        assert hello_reply.payload["protocol"] == 1
        assert hello_reply.payload["uid"] == os.getuid()
        assert hello_reply.payload["pid"] == os.getpid()
        assert "text" in hello_reply.payload["capabilities"]

        # Subscribe to only state_changed events.
        await client.send(
            ClientMessage(
                type="subscribe",
                payload={"kinds": ["state_changed"]},
                id="sub-1",
            )
        )
        await asyncio.sleep(0)
        await server.broadcast(
            StateChanged(
                trace_id="t1",
                seq=1,
                ts=100.0,
                from_state="idle",
                to_state="thinking",
                trigger="x",
            )
        )
        await server.broadcast(
            StateChanged(
                trace_id="t1",
                seq=2,
                ts=100.0,
                from_state="thinking",
                to_state="idle",
                trigger="y",
            )
        )
        event = await client.receive()
        assert event is not None and event.type == "event"
        assert event.payload["kind"] == "state_changed"
        assert event.payload["seq"] == 1
        second_event = await client.receive()
        assert second_event is not None and second_event.type == "event"
        assert second_event.payload["seq"] == 2

        # A submit_text request runs the handler and returns turn_result.
        submit = ClientMessage(
            type="submit_text", payload={"text": "hello"}, id="s-1"
        )
        await client.send(submit)
        result = await client.receive()
        assert result is not None and result.type == "turn_result"
        assert result.id == "s-1"
        assert result.payload["reply"] == "ok"

        # Confirmation requests go only to the target connection.
        sent = await server.request_confirmation(
            plan_hash=PLAN_HASH,
            tier=2,
            preview="delete note",
            expires_at=160.0,
            tool="fake_delete_note",
            connection=server.connections[0],
        )
        assert sent == 1
        confirm_req = await client.receive()
        assert confirm_req is not None
        assert confirm_req.type == "confirmation_request"
        assert confirm_req.payload["plan_hash"] == PLAN_HASH
        assert confirm_req.payload["tool"] == "fake_delete_note"

        await client.send(
            ClientMessage(
                type="confirm",
                payload={
                    "plan_hash": PLAN_HASH,
                    "approved": True,
                    "channel": "typed",
                },
                id="c-1",
            )
        )
        await asyncio.sleep(0.02)
        assert any(m.type == "confirm" for m in received)
        await client.close()
        await server.stop()
        assert not path.exists()

    asyncio.run(scenario())
    assert server_box


def test_malformed_and_oversized_messages_rejected_without_crashing_server(
    tmp_path: Path,
) -> None:
    path = tmp_path / "assistant.sock"

    async def handler(conn: ClientConnection, message: ClientMessage) -> None:  # pragma: no cover
        await conn.send_error("unexpected", "should not be called")

    async def read_one(path_: Path, payload: bytes) -> ServerMessage:
        reader, writer = await asyncio.open_unix_connection(str(path_))
        writer.write(payload)
        await writer.drain()
        line = await asyncio.wait_for(reader.readline(), timeout=2.0)
        writer.close()
        try:
            await writer.wait_closed()
        except OSError:
            pass
        message = decode_message(line, direction="server")
        assert isinstance(message, ServerMessage)
        return message

    async def scenario() -> None:
        server = IpcServer(path, clock=FakeClock(0.0))
        await server.start(handler)
        malformed = await read_one(path, b"{oops\n")
        assert malformed.type == "error"
        assert malformed.payload["code"] == "invalid_json"
        oversized = await read_one(path, b"x" * (MAX_MESSAGE_BYTES + 100) + b"\n")
        assert oversized.type == "error"
        assert oversized.payload["code"] == "message_too_large"
        bad_type = await read_one(
            path, b'{"v":1,"type":"bogus","payload":{}}\n'
        )
        assert bad_type.type == "error"
        assert bad_type.payload["code"] == "unknown_type"
        # Server is still alive and accepts a valid hello.
        client = await IpcClient.open(path)
        await client.hello("after-errors")
        reply = await client.receive()
        assert reply is not None and reply.type == "hello_ok"
        await client.close()
        await server.stop()

    asyncio.run(scenario())


def test_peer_uid_mismatch_rejected(tmp_path: Path) -> None:
    path = tmp_path / "assistant.sock"

    async def handler(conn: ClientConnection, message: ClientMessage) -> None:  # pragma: no cover
        await conn.send_error("unexpected", "should not be called")

    async def scenario() -> None:
        server = IpcServer(path, expected_uid=os.getuid() + 1)
        await server.start(handler)
        reader, writer = await asyncio.open_unix_connection(str(path))
        line = await asyncio.wait_for(reader.readline(), timeout=2.0)
        message = decode_message(line, direction="server")
        assert isinstance(message, ServerMessage)
        assert message.type == "error"
        assert message.payload["code"] == "peer_uid_mismatch"
        eof = await asyncio.wait_for(reader.read(1), timeout=2.0)
        assert eof == b""
        writer.close()
        try:
            await writer.wait_closed()
        except OSError:
            pass
        await server.stop()

    asyncio.run(scenario())


def test_rate_limit_closes_connection(tmp_path: Path) -> None:
    path = tmp_path / "assistant.sock"
    clock = FakeClock(10.0)

    async def handler(conn: ClientConnection, message: ClientMessage) -> None:
        return

    async def scenario() -> None:
        server = IpcServer(
            path,
            clock=clock,
            max_rate_messages=2,
            rate_window_s=1.0,
        )
        await server.start(handler)
        client = await IpcClient.open(path)
        # Two messages fill the window; the server rate-limits the next loop.
        await client.send(ClientMessage(type="get_state", payload={}))
        await client.send(ClientMessage(type="get_state", payload={}))
        seen_limit = False
        for _ in range(5):
            message = await asyncio.wait_for(client.receive(), timeout=2.0)
            if message is None:
                break
            if (
                message.type == "error"
                and message.payload["code"] == "rate_limited"
            ):
                seen_limit = True
                break
        assert seen_limit
        await client.close()
        await server.stop()

    asyncio.run(scenario())


def test_non_socket_path_refused(tmp_path: Path) -> None:
    path = tmp_path / "file.txt"
    path.write_text("x", encoding="utf-8")

    async def scenario() -> None:
        server = IpcServer(path)
        with pytest.raises(FileExistsError):
            await server.start(lambda conn, msg: asyncio.sleep(0))

    asyncio.run(scenario())
