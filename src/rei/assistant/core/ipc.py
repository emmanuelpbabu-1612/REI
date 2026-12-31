"""Assistant IPC protocol v1 over a Unix domain socket."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import socket
import stat
import struct
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..config.paths import ensure_private_dir
from .clock import Clock, SystemClock
from .events import Event, event_payload

_LOGGER = logging.getLogger(__name__)

PROTOCOL_VERSION = 1
MAX_MESSAGE_BYTES = 1_048_576
MAX_ID_LENGTH = 64
MAX_TEXT_LENGTH = 4000
MAX_EVENT_KINDS = 64
MAX_RATE_MESSAGES = 120
RATE_WINDOW_S = 1.0

_PLAN_HASH_RE = re.compile(r"^sha256:[0-9a-f]{64}$")

EVENT_KINDS: dict[str, dict[str, Any]] = {
    "speech_start": {"pre_roll_ms": int},
    "speech_end": {"reason": str},
    "transcript_ready": {"text": str, "confidence": (int, float)},
    "llm_token": {"text": str},
    "tool_proposed": {"tool": str, "args": str},
    "policy_decided": {
        "tool": str,
        "action": str,
        "effective_tier": int,
        "reason": str,
    },
    "tool_resulted": {"result_id": str, "tool": str, "status": str},
    "state_changed": {"from_state": str, "to_state": str, "trigger": str},
    "confirmation_requested": {
        "plan_hash": str,
        "tier": int,
        "preview": str,
        "expires_at": (int, float),
    },
    "confirmation_resolved": {
        "plan_hash": str,
        "approved": bool,
        "status": str,
    },
    "cancel_requested": {"reason": str},
    "error_occurred": {"message": str, "fatal": bool},
}

_TURN_STATUSES = frozenset(
    {"ok", "cancelled", "denied", "expired", "error", "budget_exhausted"}
)


class IpcProtocolError(ValueError):
    """Protocol validation/size failure with a machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class PeerCredentials:
    pid: int
    uid: int
    gid: int


def get_peer_credentials(sock: socket.socket) -> PeerCredentials:
    """Read Linux ``SO_PEERCRED`` credentials from a connected socket."""
    if not hasattr(socket, "SO_PEERCRED"):
        raise OSError("SO_PEERCRED is not available on this platform")
    raw = sock.getsockopt(
        socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
    )
    pid, uid, gid = struct.unpack("3i", raw)
    return PeerCredentials(pid=pid, uid=uid, gid=gid)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _expect_str(
    value: Any,
    name: str,
    *,
    max_length: int,
    allow_empty: bool = False,
) -> str:
    if not isinstance(value, str):
        raise IpcProtocolError("invalid_payload", f"{name} must be a string")
    if not allow_empty and not value.strip():
        raise IpcProtocolError("invalid_payload", f"{name} must not be empty")
    if len(value) > max_length:
        raise IpcProtocolError(
            "invalid_payload", f"{name} exceeds {max_length} characters"
        )
    return value


def _check_keys(
    payload: Mapping[str, Any],
    *,
    required: set[str],
    optional: set[str],
    context: str,
) -> None:
    missing = required - set(payload)
    if missing:
        raise IpcProtocolError(
            "invalid_payload", f"{context}: missing key(s) {sorted(missing)}"
        )
    unknown = set(payload) - required - optional
    if unknown:
        raise IpcProtocolError(
            "invalid_payload", f"{context}: unknown key(s) {sorted(unknown)}"
        )


def _validate_event_payload(payload: Mapping[str, Any]) -> None:
    kind = payload.get("kind")
    if not isinstance(kind, str) or kind not in EVENT_KINDS:
        raise IpcProtocolError("invalid_payload", "event.kind is unknown")
    common = {"trace_id": str, "seq": int, "ts": (int, float)}
    expected = {**common, **EVENT_KINDS[kind]}
    required = {"kind", *expected}
    unknown = set(payload) - required
    if unknown:
        raise IpcProtocolError(
            "invalid_payload", f"event: unknown key(s) {sorted(unknown)}"
        )
    missing = required - set(payload)
    if missing:
        raise IpcProtocolError(
            "invalid_payload", f"event: missing key(s) {sorted(missing)}"
        )
    if not _is_int(payload["seq"]) or payload["seq"] < 0:
        raise IpcProtocolError("invalid_payload", "event.seq must be >= 0")
    if not _is_number(payload["ts"]):
        raise IpcProtocolError("invalid_payload", "event.ts must be a number")
    if not isinstance(payload["trace_id"], str):
        raise IpcProtocolError("invalid_payload", "event.trace_id must be a string")
    for key, expected_type in expected.items():
        value = payload[key]
        if expected_type is int:
            ok = _is_int(value)
        elif expected_type == (int, float):
            ok = _is_number(value)
        else:
            ok = isinstance(value, expected_type)
        if not ok:
            raise IpcProtocolError(
                "invalid_payload", f"event.{key} has the wrong type"
            )


def _validate_plan_hash(value: Any, name: str = "plan_hash") -> None:
    if not isinstance(value, str) or not _PLAN_HASH_RE.match(value):
        raise IpcProtocolError(
            "invalid_payload", f"{name} must be 'sha256:' plus 64 hex digits"
        )


def _validate_client_payload(msg_type: str, payload: Mapping[str, Any]) -> None:
    if msg_type == "hello":
        _check_keys(
            payload,
            required={"client"},
            optional={"protocol", "capabilities"},
            context="hello",
        )
        _expect_str(payload["client"], "client", max_length=64)
        if "protocol" in payload and (
            not _is_int(payload["protocol"]) or payload["protocol"] != 1
        ):
            raise IpcProtocolError("unsupported_version", "protocol must be 1")
        if "capabilities" in payload:
            caps = payload["capabilities"]
            if not isinstance(caps, list) or len(caps) > 64:
                raise IpcProtocolError(
                    "invalid_payload", "capabilities must be a list (max 64)"
                )
            for item in caps:
                _expect_str(item, "capability", max_length=64)
    elif msg_type == "submit_text":
        _check_keys(payload, required={"text"}, optional=set(), context="submit_text")
        _expect_str(payload["text"], "text", max_length=MAX_TEXT_LENGTH)
    elif msg_type == "confirm":
        _check_keys(
            payload,
            required={"plan_hash", "approved", "channel"},
            optional=set(),
            context="confirm",
        )
        _validate_plan_hash(payload["plan_hash"])
        if not isinstance(payload["approved"], bool):
            raise IpcProtocolError("invalid_payload", "approved must be boolean")
        _expect_str(payload["channel"], "channel", max_length=32)
    elif msg_type in {"cancel", "panic"}:
        _check_keys(payload, required=set(), optional={"reason"}, context=msg_type)
        if "reason" in payload:
            _expect_str(
                payload["reason"], "reason", max_length=200, allow_empty=True
            )
    elif msg_type == "subscribe":
        _check_keys(
            payload, required=set(), optional={"kinds"}, context="subscribe"
        )
        if "kinds" in payload:
            kinds = payload["kinds"]
            if not isinstance(kinds, list) or len(kinds) > MAX_EVENT_KINDS:
                raise IpcProtocolError(
                    "invalid_payload", "kinds must be a list (max 64)"
                )
            for kind in kinds:
                if not isinstance(kind, str) or kind not in EVENT_KINDS:
                    raise IpcProtocolError(
                        "invalid_payload", f"unknown event kind {kind!r}"
                    )
    elif msg_type == "get_state":
        _check_keys(payload, required=set(), optional=set(), context="get_state")
    elif msg_type == "ptt":
        _check_keys(payload, required=set(), optional={"action"}, context="ptt")
        if "action" in payload:
            _expect_str(payload["action"], "action", max_length=32)
    else:
        raise IpcProtocolError("unknown_type", f"unknown client type {msg_type!r}")


def _validate_server_payload(msg_type: str, payload: Mapping[str, Any]) -> None:
    if msg_type == "hello_ok":
        _check_keys(
            payload,
            required={"protocol", "server", "uid", "pid"},
            optional={"capabilities"},
            context="hello_ok",
        )
        if not _is_int(payload["protocol"]) or payload["protocol"] != 1:
            raise IpcProtocolError("unsupported_version", "protocol must be 1")
        _expect_str(payload["server"], "server", max_length=64)
        if not _is_int(payload["uid"]) or not _is_int(payload["pid"]):
            raise IpcProtocolError("invalid_payload", "uid and pid must be integers")
        if "capabilities" in payload:
            caps = payload["capabilities"]
            if not isinstance(caps, list):
                raise IpcProtocolError(
                    "invalid_payload", "capabilities must be a list"
                )
            for item in caps:
                _expect_str(item, "capability", max_length=64)
    elif msg_type == "event":
        _validate_event_payload(payload)
    elif msg_type == "turn_result":
        _check_keys(
            payload,
            required={"trace_id", "reply", "status"},
            optional={"rewritten", "evidence_ids", "tool_results", "notes"},
            context="turn_result",
        )
        _expect_str(payload["trace_id"], "trace_id", max_length=128)
        _expect_str(
            payload["reply"], "reply", max_length=MAX_MESSAGE_BYTES, allow_empty=True
        )
        if payload["status"] not in _TURN_STATUSES:
            raise IpcProtocolError("invalid_payload", "invalid turn status")
        if "rewritten" in payload and not isinstance(payload["rewritten"], bool):
            raise IpcProtocolError("invalid_payload", "rewritten must be boolean")
        if "evidence_ids" in payload:
            ids = payload["evidence_ids"]
            if not isinstance(ids, list) or not all(
                isinstance(item, str) for item in ids
            ):
                raise IpcProtocolError(
                    "invalid_payload", "evidence_ids must be a list of strings"
                )
        if "notes" in payload:
            notes = payload["notes"]
            if not isinstance(notes, list) or not all(
                isinstance(item, str) for item in notes
            ):
                raise IpcProtocolError(
                    "invalid_payload", "notes must be a list of strings"
                )
        if "tool_results" in payload:
            results = payload["tool_results"]
            if not isinstance(results, list) or not all(
                isinstance(item, dict) for item in results
            ):
                raise IpcProtocolError(
                    "invalid_payload", "tool_results must be a list of objects"
                )
    elif msg_type == "confirmation_request":
        _check_keys(
            payload,
            required={"plan_hash", "tier", "preview", "expires_at"},
            optional={"tool"},
            context="confirmation_request",
        )
        _validate_plan_hash(payload["plan_hash"])
        if not _is_int(payload["tier"]) or payload["tier"] not in (0, 1, 2, 3):
            raise IpcProtocolError("invalid_payload", "tier must be 0..3")
        _expect_str(payload["preview"], "preview", max_length=4000)
        if not _is_number(payload["expires_at"]):
            raise IpcProtocolError("invalid_payload", "expires_at must be a number")
        if "tool" in payload:
            _expect_str(payload["tool"], "tool", max_length=64, allow_empty=True)
    elif msg_type == "error":
        _check_keys(
            payload, required={"code", "message"}, optional=set(), context="error"
        )
        _expect_str(payload["code"], "code", max_length=64)
        _expect_str(payload["message"], "message", max_length=1000, allow_empty=True)
    else:
        raise IpcProtocolError("unknown_type", f"unknown server type {msg_type!r}")


_CLIENT_TYPES = frozenset(
    {"hello", "submit_text", "confirm", "cancel", "panic", "subscribe", "get_state", "ptt"}
)
_SERVER_TYPES = frozenset(
    {"hello_ok", "event", "turn_result", "confirmation_request", "error"}
)


@dataclass(frozen=True)
class ClientMessage:
    type: str
    payload: dict[str, Any] = field(default_factory=dict)
    id: str = ""
    v: int = PROTOCOL_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.type, str) or self.type not in _CLIENT_TYPES:
            raise IpcProtocolError("unknown_type", f"unknown client type {self.type!r}")
        if self.v != PROTOCOL_VERSION or not _is_int(self.v):
            raise IpcProtocolError("unsupported_version", "protocol version must be 1")
        if not isinstance(self.payload, Mapping):
            raise IpcProtocolError("invalid_payload", "payload must be an object")
        if self.id:
            _expect_str(self.id, "id", max_length=MAX_ID_LENGTH)
        _validate_client_payload(self.type, self.payload)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"v": PROTOCOL_VERSION}
        if self.id:
            data["id"] = self.id
        data["type"] = self.type
        data["payload"] = dict(self.payload)
        return data


@dataclass(frozen=True)
class ServerMessage:
    type: str
    payload: dict[str, Any] = field(default_factory=dict)
    id: str = ""
    v: int = PROTOCOL_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.type, str) or self.type not in _SERVER_TYPES:
            raise IpcProtocolError("unknown_type", f"unknown server type {self.type!r}")
        if self.v != PROTOCOL_VERSION or not _is_int(self.v):
            raise IpcProtocolError("unsupported_version", "protocol version must be 1")
        if not isinstance(self.payload, Mapping):
            raise IpcProtocolError("invalid_payload", "payload must be an object")
        if self.id:
            _expect_str(self.id, "id", max_length=MAX_ID_LENGTH)
        _validate_server_payload(self.type, self.payload)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"v": PROTOCOL_VERSION}
        if self.id:
            data["id"] = self.id
        data["type"] = self.type
        data["payload"] = dict(self.payload)
        return data


def _reject_constant(value: str) -> Any:
    raise IpcProtocolError("invalid_json", f"invalid JSON constant {value}")


def encode_message(message: ClientMessage | ServerMessage) -> bytes:
    try:
        text = json.dumps(
            message.to_dict(),
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise IpcProtocolError("invalid_payload", str(exc)) from exc
    raw = (text + "\n").encode("utf-8")
    if len(raw) - 1 > MAX_MESSAGE_BYTES:
        raise IpcProtocolError("message_too_large", "encoded message exceeds limit")
    return raw


def decode_message(
    raw: bytes | str,
    *,
    direction: Literal["client", "server"],
) -> ClientMessage | ServerMessage:
    if isinstance(raw, str):
        raw_bytes = raw.encode("utf-8")
    else:
        raw_bytes = raw
    if len(raw_bytes) > MAX_MESSAGE_BYTES + 1:
        raise IpcProtocolError("message_too_large", "message exceeds 1 MiB limit")
    if raw_bytes.endswith(b"\n"):
        raw_bytes = raw_bytes[:-1]
    if b"\n" in raw_bytes or b"\r" in raw_bytes:
        raise IpcProtocolError("invalid_json", "message must be a single JSON line")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise IpcProtocolError("invalid_json", "message is not valid UTF-8") from exc
    if not text.strip():
        raise IpcProtocolError("invalid_json", "empty message")
    try:
        data = json.loads(text, parse_constant=_reject_constant)
    except IpcProtocolError:
        raise
    except (json.JSONDecodeError, RecursionError) as exc:
        raise IpcProtocolError("invalid_json", f"malformed JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise IpcProtocolError("invalid_message", "envelope must be an object")
    unknown = set(data) - {"v", "id", "type", "payload"}
    if unknown:
        raise IpcProtocolError(
            "invalid_message", f"unknown envelope key(s) {sorted(unknown)}"
        )
    v = data.get("v")
    if not _is_int(v) or v != PROTOCOL_VERSION:
        raise IpcProtocolError(
            "unsupported_version", f"unsupported protocol version {v!r}"
        )
    msg_type = data.get("type")
    if not isinstance(msg_type, str):
        raise IpcProtocolError("invalid_message", "type must be a string")
    payload = data.get("payload")
    if not isinstance(payload, dict):
        raise IpcProtocolError("invalid_payload", "payload must be an object")
    msg_id = data.get("id", "")
    if not isinstance(msg_id, str):
        raise IpcProtocolError("invalid_message", "id must be a string")
    if direction == "client":
        if msg_type not in _CLIENT_TYPES:
            raise IpcProtocolError("unknown_type", f"unknown client type {msg_type!r}")
        return ClientMessage(type=msg_type, payload=payload, id=msg_id)
    if msg_type not in _SERVER_TYPES:
        raise IpcProtocolError("unknown_type", f"unknown server type {msg_type!r}")
    return ServerMessage(type=msg_type, payload=payload, id=msg_id)


async def _read_line(reader: asyncio.StreamReader) -> bytes | None:
    try:
        line = await reader.readuntil(b"\n")
    except asyncio.IncompleteReadError as exc:
        if exc.partial:
            raise IpcProtocolError(
                "invalid_json", "unterminated message"
            ) from exc
        return None
    except asyncio.LimitOverrunError as exc:
        raise IpcProtocolError(
            "message_too_large", "message exceeds 1 MiB limit"
        ) from exc
    if len(line) > MAX_MESSAGE_BYTES + 1:
        raise IpcProtocolError("message_too_large", "message exceeds 1 MiB limit")
    return line


class ClientConnection:
    """Server-side view of one authenticated client connection."""

    def __init__(
        self,
        server: IpcServer,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        peer: PeerCredentials,
    ) -> None:
        self.server = server
        self._reader = reader
        self._writer = writer
        self.peer = peer
        self.client_name = ""
        self.hello = False
        self.subscription_kinds: frozenset[str] | None = None
        self.closed = False
        self._send_lock = asyncio.Lock()
        self.messages_received = 0
        self.window_start = server.clock.monotonic()

    def set_subscription(self, kinds: list[str] | None) -> None:
        if kinds is None or len(kinds) == 0:
            self.subscription_kinds = None
        else:
            self.subscription_kinds = frozenset(kinds)

    def accepts_event(self, kind: str) -> bool:
        return self.subscription_kinds is None or kind in self.subscription_kinds

    async def send(self, message: ServerMessage) -> None:
        if self.closed:
            return
        data = encode_message(message)
        async with self._send_lock:
            if self.closed:
                return
            self._writer.write(data)
            await self._writer.drain()

    async def send_event(self, event: Event) -> None:
        await self.send(
            ServerMessage(type="event", payload=event_payload(event))
        )

    async def send_error(
        self, code: str, message: str, *, request_id: str = ""
    ) -> None:
        await self.send(
            ServerMessage(
                type="error",
                payload={"code": code, "message": message},
                id=request_id,
            )
        )

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self._writer.close()
            await self._writer.wait_closed()
        except (ConnectionError, OSError):
            pass


ClientHandler = Callable[[ClientConnection, ClientMessage], Awaitable[None]]


class IpcServer:
    """Protocol v1 Unix-socket server with peer-credential checks."""

    def __init__(
        self,
        path: Path | str,
        *,
        expected_uid: int | None = None,
        server_name: str = "rei-assistant",
        clock: Clock | None = None,
        max_message_bytes: int = MAX_MESSAGE_BYTES,
        max_rate_messages: int = MAX_RATE_MESSAGES,
        rate_window_s: float = RATE_WINDOW_S,
    ) -> None:
        self.path = Path(path)
        self.expected_uid = os.getuid() if expected_uid is None else expected_uid
        self.server_name = server_name
        self.clock = clock or SystemClock()
        self.max_message_bytes = max_message_bytes
        self.max_rate_messages = max_rate_messages
        self.rate_window_s = rate_window_s
        self._server: asyncio.AbstractServer | None = None
        self._handler: ClientHandler | None = None
        self._connections: set[ClientConnection] = set()
        self._tasks: set[asyncio.Task[Any]] = set()
        self._stopping = False

    @property
    def connections(self) -> list[ClientConnection]:
        return list(self._connections)

    async def start(self, handler: ClientHandler) -> None:
        self._handler = handler
        ensure_private_dir(self.path.parent)
        if self.path.exists() or self.path.is_symlink():
            mode = self.path.lstat().st_mode
            if not stat.S_ISSOCK(mode):
                raise FileExistsError(f"refusing to replace non-socket {self.path}")
            self.path.unlink()
        self._server = await asyncio.start_unix_server(
            self._on_client,
            path=str(self.path),
            limit=self.max_message_bytes + 2,
        )
        os.chmod(self.path, 0o600)
        self._stopping = False

    @classmethod
    async def serve_unix(
        cls, path: Path | str, handler: ClientHandler, **kwargs: Any
    ) -> IpcServer:
        server = cls(path, **kwargs)
        await server.start(handler)
        return server

    def _spawn(
        self,
        coro: Awaitable[Any],
        *,
        conn: ClientConnection | None = None,
    ) -> None:
        async def runner() -> None:
            try:
                await coro
            except Exception as exc:  # noqa: BLE001 - connection isolation
                if conn is not None and not conn.closed:
                    try:
                        await conn.send_error("internal_error", str(exc)[:500])
                    except Exception as send_exc:  # noqa: BLE001
                        _LOGGER.debug("failed to send error: %s", send_exc)
            finally:
                task = asyncio.current_task()
                if task is not None:
                    self._tasks.discard(task)

        task = asyncio.create_task(runner())
        self._tasks.add(task)

    async def _on_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        sock = writer.get_extra_info("socket")
        try:
            peer = get_peer_credentials(sock)
        except (OSError, ValueError):
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass
            return
        if peer.uid != self.expected_uid:
            message = ServerMessage(
                type="error",
                payload={
                    "code": "peer_uid_mismatch",
                    "message": (
                        f"peer uid {peer.uid} does not match daemon uid "
                        f"{self.expected_uid}"
                    ),
                },
            )
            try:
                writer.write(encode_message(message))
                await writer.drain()
            except (ConnectionError, OSError):
                pass
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass
            return
        conn = ClientConnection(self, reader, writer, peer)
        self._connections.add(conn)
        try:
            while not conn.closed and not self._stopping:
                now = self.clock.monotonic()
                if now - conn.window_start > self.rate_window_s:
                    conn.window_start = now
                    conn.messages_received = 0
                conn.messages_received += 1
                if conn.messages_received > self.max_rate_messages:
                    await conn.send_error(
                        "rate_limited", "too many messages; closing connection"
                    )
                    break
                try:
                    raw = await _read_line(reader)
                except IpcProtocolError as exc:
                    await conn.send_error(exc.code, exc.message)
                    break
                if raw is None:
                    break
                try:
                    message = decode_message(raw, direction="client")
                except IpcProtocolError as exc:
                    await conn.send_error(exc.code, exc.message)
                    break
                assert isinstance(message, ClientMessage)
                await self._handle_connection_message(conn, message)
        except (ConnectionError, OSError, asyncio.CancelledError):
            pass
        finally:
            self._connections.discard(conn)
            await conn.close()

    async def _handle_connection_message(
        self, conn: ClientConnection, message: ClientMessage
    ) -> None:
        if message.type == "hello":
            if conn.hello:
                await conn.send_error(
                    "invalid_message", "hello already received", request_id=message.id
                )
                return
            conn.hello = True
            conn.client_name = str(message.payload["client"])
            try:
                await conn.send(
                    ServerMessage(
                        type="hello_ok",
                        payload={
                            "protocol": PROTOCOL_VERSION,
                            "server": self.server_name,
                            "uid": os.getuid(),
                            "pid": os.getpid(),
                            "capabilities": ["text", "tools", "confirmations"],
                        },
                        id=message.id,
                    )
                )
            except (ConnectionError, OSError) as exc:
                # The peer may send commands (e.g. panic) and close before
                # reading the handshake reply; keep processing queued input.
                _LOGGER.debug("hello_ok delivery failed: %s", exc)
            return
        if message.type == "subscribe":
            conn.set_subscription(message.payload.get("kinds"))
            return
        if self._handler is None:
            await conn.send_error(
                "not_ready", "no handler registered", request_id=message.id
            )
            return
        self._spawn(self._handler(conn, message), conn=conn)

    async def broadcast(self, event: Event | Mapping[str, Any]) -> int:
        payload = event_payload(event) if isinstance(event, Event) else dict(event)
        message = ServerMessage(type="event", payload=payload)
        kind = payload.get("kind")
        sent = 0
        for conn in list(self._connections):
            if not isinstance(kind, str) or not conn.accepts_event(kind):
                continue
            if conn.closed:
                continue
            try:
                await conn.send(message)
                sent += 1
            except (ConnectionError, OSError, IpcProtocolError):
                continue
        return sent

    async def request_confirmation(
        self,
        *,
        plan_hash: str,
        tier: int,
        preview: str,
        expires_at: float,
        tool: str = "",
        connection: ClientConnection | None = None,
    ) -> int:
        payload = {
            "plan_hash": plan_hash,
            "tier": tier,
            "preview": preview,
            "expires_at": expires_at,
        }
        if tool:
            payload["tool"] = tool
        message = ServerMessage(type="confirmation_request", payload=payload)
        targets = (
            [connection] if connection is not None else list(self._connections)
        )
        sent = 0
        for conn in targets:
            if conn.closed:
                continue
            try:
                await conn.send(message)
                sent += 1
            except (ConnectionError, OSError, IpcProtocolError):
                continue
        return sent

    async def stop(self) -> None:
        self._stopping = True
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        for conn in list(self._connections):
            await conn.close()
        self._connections.clear()
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()
        try:
            if self.path.exists() and stat.S_ISSOCK(self.path.lstat().st_mode):
                self.path.unlink()
        except OSError:
            pass


class IpcClient:
    """Protocol v1 Unix-socket client."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._id_counter = 0

    async def connect(self) -> IpcClient:
        self._reader, self._writer = await asyncio.open_unix_connection(
            str(self.path), limit=MAX_MESSAGE_BYTES + 2
        )
        return self

    @classmethod
    async def open(cls, path: Path | str) -> IpcClient:
        return await cls(path).connect()

    @property
    def connected(self) -> bool:
        return self._writer is not None and not self._writer.is_closing()

    def next_id(self, prefix: str = "c") -> str:
        self._id_counter += 1
        return f"{prefix}-{self._id_counter}"

    async def send(self, message: ClientMessage) -> None:
        if self._writer is None:
            raise RuntimeError("client is not connected")
        self._writer.write(encode_message(message))
        await self._writer.drain()

    async def hello(
        self, client: str = "client", *, capabilities: list[str] | None = None
    ) -> ClientMessage:
        payload: dict[str, Any] = {"client": client, "protocol": PROTOCOL_VERSION}
        if capabilities is not None:
            payload["capabilities"] = capabilities
        message = ClientMessage(type="hello", payload=payload, id=self.next_id())
        await self.send(message)
        return message

    async def receive(self) -> ServerMessage | None:
        if self._reader is None:
            raise RuntimeError("client is not connected")
        try:
            raw = await _read_line(self._reader)
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            return None
        if raw is None:
            return None
        message = decode_message(raw, direction="server")
        assert isinstance(message, ServerMessage)
        return message

    async def messages(self) -> AsyncIterator[ServerMessage]:
        while True:
            message = await self.receive()
            if message is None:
                return
            yield message

    async def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            try:
                await self._writer.wait_closed()
            except (ConnectionError, OSError):
                pass
            self._writer = None
            self._reader = None


def new_request_id() -> str:
    return uuid.uuid4().hex
