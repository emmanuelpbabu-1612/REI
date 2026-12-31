"""Typed in-process events and a bounded per-subscriber event bus."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, fields
from typing import Any, ClassVar


@dataclass(frozen=True, slots=True)
class Event:
    trace_id: str = ""
    seq: int = 0
    ts: float = 0.0
    kind: ClassVar[str] = "event"


@dataclass(frozen=True, slots=True)
class SpeechStart(Event):
    kind: ClassVar[str] = "speech_start"
    pre_roll_ms: int = 300


@dataclass(frozen=True, slots=True)
class SpeechEnd(Event):
    kind: ClassVar[str] = "speech_end"
    reason: str = "silence"


@dataclass(frozen=True, slots=True)
class TranscriptReady(Event):
    kind: ClassVar[str] = "transcript_ready"
    text: str = ""
    confidence: float = 1.0


@dataclass(frozen=True, slots=True)
class LlmToken(Event):
    kind: ClassVar[str] = "llm_token"
    text: str = ""


@dataclass(frozen=True, slots=True)
class ToolProposed(Event):
    kind: ClassVar[str] = "tool_proposed"
    tool: str = ""
    args: str = ""


@dataclass(frozen=True, slots=True)
class PolicyDecided(Event):
    kind: ClassVar[str] = "policy_decided"
    tool: str = ""
    action: str = ""
    effective_tier: int = 0
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ToolResulted(Event):
    kind: ClassVar[str] = "tool_resulted"
    result_id: str = ""
    tool: str = ""
    status: str = ""


@dataclass(frozen=True, slots=True)
class StateChanged(Event):
    kind: ClassVar[str] = "state_changed"
    from_state: str = ""
    to_state: str = ""
    trigger: str = ""


@dataclass(frozen=True, slots=True)
class ConfirmationRequested(Event):
    kind: ClassVar[str] = "confirmation_requested"
    plan_hash: str = ""
    tier: int = 0
    preview: str = ""
    expires_at: float = 0.0


@dataclass(frozen=True, slots=True)
class ConfirmationResolved(Event):
    kind: ClassVar[str] = "confirmation_resolved"
    plan_hash: str = ""
    approved: bool = False
    status: str = ""


@dataclass(frozen=True, slots=True)
class CancelRequested(Event):
    kind: ClassVar[str] = "cancel_requested"
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ErrorOccurred(Event):
    kind: ClassVar[str] = "error_occurred"
    message: str = ""
    fatal: bool = False


def event_payload(event: Event) -> dict[str, Any]:
    """Serialize an event into the field mapping used by IPC v1."""
    payload: dict[str, Any] = {
        "kind": event.kind,
        "trace_id": event.trace_id,
        "seq": event.seq,
        "ts": event.ts,
    }
    common = {"trace_id", "seq", "ts"}
    for field in fields(event):
        if field.name not in common:
            payload[field.name] = getattr(event, field.name)
    return payload


class _Closed:
    """Sentinel waking a consumer waiting on an empty queue."""


_CLOSED = _Closed()


class Subscription:
    """A single subscriber's bounded queue."""

    def __init__(
        self,
        bus: EventBus,
        kinds: frozenset[str] | None,
        maxsize: int,
    ) -> None:
        self._bus = bus
        self._kinds = kinds
        self._queue: asyncio.Queue[Event | _Closed] = asyncio.Queue(maxsize=maxsize)
        self.overflow_count = 0
        self._closed = False
        self._waiting = 0

    def accepts(self, event: Event) -> bool:
        return self._kinds is None or event.kind in self._kinds

    def offer(self, event: Event) -> None:
        if self._closed or not self.accepts(event):
            return
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:  # pragma: no cover - defensive
                pass
            self.overflow_count += 1
        try:
            self._queue.put_nowait(event)
        except asyncio.QueueFull:  # pragma: no cover - defensive
            self.overflow_count += 1

    async def get(self) -> Event:
        return await self._queue.get()

    def get_nowait(self) -> Event:
        item = self._queue.get_nowait()
        assert not isinstance(item, _Closed)
        return item

    def empty(self) -> bool:
        return self._queue.empty()

    def unsubscribe(self) -> None:
        if not self._closed:
            self._closed = True
            self._bus.unsubscribe(self)
            if self._waiting > 0:
                try:
                    if self._queue.full():
                        self._queue.get_nowait()
                    self._queue.put_nowait(_CLOSED)
                except (asyncio.QueueEmpty, asyncio.QueueFull):  # pragma: no cover
                    pass

    def __aiter__(self) -> AsyncIterator[Event]:
        return self

    async def __anext__(self) -> Event:
        while True:
            if not self._queue.empty():
                item = self._queue.get_nowait()
                if isinstance(item, _Closed):
                    raise StopAsyncIteration
                return item
            if self._closed:
                raise StopAsyncIteration
            self._waiting += 1
            try:
                item = await self._queue.get()
            finally:
                self._waiting -= 1
            if isinstance(item, _Closed):
                raise StopAsyncIteration
            return item


class EventBus:
    """Synchronous publish, asynchronous per-subscriber consumption."""

    def __init__(self) -> None:
        self._subscriptions: list[Subscription] = []
        self._seq = 0

    def subscribe(
        self,
        kind: str | None = None,
        *,
        kinds: list[str] | tuple[str, ...] | None = None,
        maxsize: int = 256,
    ) -> Subscription:
        if maxsize <= 0:
            raise ValueError("maxsize must be positive")
        selected: set[str] = set()
        if kind is not None:
            selected.add(kind)
        if kinds:
            selected.update(kinds)
        filter_kinds = frozenset(selected) if selected else None
        sub = Subscription(self, filter_kinds, maxsize)
        self._subscriptions.append(sub)
        return sub

    def unsubscribe(self, sub: Subscription) -> None:
        if sub in self._subscriptions:
            self._subscriptions.remove(sub)

    def publish(self, event: Event) -> None:
        self._seq += 1
        for sub in list(self._subscriptions):
            sub.offer(event)

    @property
    def subscribers(self) -> int:
        return len(self._subscriptions)
