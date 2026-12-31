"""Line-oriented text REPL client speaking protocol v1."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TextIO

from ..core.ipc import ClientMessage, IpcClient, IpcProtocolError, ServerMessage


def format_event(payload: dict[str, object]) -> str:
    kind = str(payload.get("kind", ""))
    if kind == "state_changed":
        return (
            f"[state] {payload.get('from_state')} -> {payload.get('to_state')} "
            f"({payload.get('trigger')})"
        )
    if kind == "tool_proposed":
        return f"[tool] proposed {payload.get('tool')} {payload.get('args')}"
    if kind == "policy_decided":
        return (
            f"[policy] {payload.get('tool')}: {payload.get('action')} "
            f"(tier {payload.get('effective_tier')}; {payload.get('reason')})"
        )
    if kind == "tool_resulted":
        return f"[tool] {payload.get('tool')} -> {payload.get('status')}"
    if kind == "confirmation_requested":
        return f"[confirmation] requested {payload.get('plan_hash')}"
    if kind == "confirmation_resolved":
        return (
            f"[confirmation] {payload.get('plan_hash')} -> "
            f"{payload.get('status')}"
        )
    if kind == "cancel_requested":
        return f"[cancel] {payload.get('reason')}"
    if kind == "error_occurred":
        return f"[error] {payload.get('message')}"
    if kind in {"speech_start", "speech_end", "transcript_ready", "llm_token"}:
        return ""
    return f"[event] {kind}"


class ReplClient:
    def __init__(
        self,
        socket_path: Path | str,
        *,
        input_stream: TextIO | None = None,
        output=print,
    ) -> None:
        self.socket_path = Path(socket_path)
        self.input_stream = input_stream or sys.stdin
        self.output = output
        self.client = IpcClient(self.socket_path)

    def _emit(self, line: str) -> None:
        if line:
            self.output(line)

    async def _connect(self) -> ServerMessage:
        await self.client.connect()
        await self.client.hello("repl", capabilities=["text"])
        await self.client.send(
            ClientMessage(
                type="subscribe", payload={}, id=self.client.next_id()
            )
        )
        response = await self.client.receive()
        if response is None:
            raise IpcProtocolError("connection_closed", "daemon closed connection")
        if response.type == "error":
            raise IpcProtocolError(
                str(response.payload.get("code", "error")),
                str(response.payload.get("message", "handshake failed")),
            )
        return response

    def _readline(self) -> str | None:
        line = self.input_stream.readline()
        if line == "":
            return None
        return line.rstrip("\n")

    async def _handle_confirmation(self, message: ServerMessage) -> None:
        payload = message.payload
        self.output(
            f"Confirmation required (tier {payload['tier']}):\n"
            f"  plan: {payload['plan_hash']}\n"
            f"  preview: {payload['preview']}\n"
            f"  expires_at: {payload['expires_at']}\n"
            "Approve? [y/N]"
        )
        answer = self._readline()
        approved = bool(
            answer is not None and answer.strip().lower() in {"y", "yes", "approve"}
        )
        await self.client.send(
            ClientMessage(
                type="confirm",
                payload={
                    "plan_hash": str(payload["plan_hash"]),
                    "approved": approved,
                    "channel": "typed",
                },
                id=self.client.next_id(),
            )
        )

    async def _print_until_turn_result(self) -> bool:
        while True:
            message = await self.client.receive()
            if message is None:
                self.output("Connection closed by daemon.")
                return False
            if message.type == "event":
                self._emit(format_event(message.payload))
            elif message.type == "confirmation_request":
                await self._handle_confirmation(message)
            elif message.type == "error":
                self.output(
                    f"[error] {message.payload.get('code')}: "
                    f"{message.payload.get('message')}"
                )
            elif message.type == "turn_result":
                self.output(f"assistant: {message.payload['reply']}")
                if message.payload.get("rewritten"):
                    self.output(
                        "[honesty] reply rewritten: no successful tool evidence"
                    )
                self.output(f"[turn] status={message.payload['status']}")
                return True

    async def _get_state(self) -> None:
        await self.client.send(
            ClientMessage(type="get_state", payload={}, id=self.client.next_id())
        )
        while True:
            message = await self.client.receive()
            if message is None:
                return
            if message.type == "event" and message.payload.get("trigger") == "snapshot":
                self.output(f"state: {message.payload.get('to_state')}")
                return
            if message.type == "event":
                self._emit(format_event(message.payload))

    async def run(self) -> int:
        try:
            response = await self._connect()
        except (OSError, IpcProtocolError) as exc:
            self.output(f"Cannot connect to daemon at {self.socket_path}: {exc}")
            return 1
        if response.type != "hello_ok":
            self.output(f"Unexpected handshake reply: {response.type}")
            await self.client.close()
            return 1
        try:
            while True:
                line = self._readline()
                if line is None:
                    break
                text = line.strip()
                if not text:
                    continue
                if text in {":quit", ":exit"}:
                    break
                if text == ":help":
                    self.output(
                        "Commands: :state, :cancel <reason>, :panic, :quit"
                    )
                    continue
                if text == ":state":
                    await self._get_state()
                    continue
                if text.startswith(":cancel"):
                    reason = text[len(":cancel") :].strip() or "user cancel"
                    await self.client.send(
                        ClientMessage(
                            type="cancel",
                            payload={"reason": reason},
                            id=self.client.next_id(),
                        )
                    )
                    self.output("cancel sent")
                    continue
                if text == ":panic":
                    await self.client.send(
                        ClientMessage(
                            type="panic",
                            payload={"reason": "repl panic"},
                            id=self.client.next_id(),
                        )
                    )
                    self.output("panic sent")
                    continue
                if text.startswith(":"):
                    self.output(f"Unknown command: {text}")
                    continue
                await self.client.send(
                    ClientMessage(
                        type="submit_text",
                        payload={"text": text},
                        id=self.client.next_id(),
                    )
                )
                if not await self._print_until_turn_result():
                    return 1
            return 0
        finally:
            await self.client.close()
