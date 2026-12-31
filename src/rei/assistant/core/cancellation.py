"""Cooperative cancellation tokens that work with asyncio and threads."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable

_logger = logging.getLogger(__name__)


class CancelledError(RuntimeError):
    """Raised when an operation observes a cancelled token."""

    def __init__(self, reason: str = "cancelled") -> None:
        super().__init__(reason)
        self.reason = reason


class CancellationToken:
    """A thread-safe cancellation flag with optional child tokens."""

    def __init__(self, parent: CancellationToken | None = None) -> None:
        self._lock = threading.RLock()
        self._cancelled = False
        self._reason: str | None = None
        self._callbacks: list[Callable[[str], None]] = []
        self._children: list[CancellationToken] = []
        self._event = threading.Event()
        if parent is not None:
            parent._add_child(self)

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    @property
    def reason(self) -> str | None:
        with self._lock:
            return self._reason

    def _add_child(self, child: CancellationToken) -> None:
        cancel_now: str | None = None
        with self._lock:
            if self._cancelled:
                cancel_now = self._reason or "cancelled"
            else:
                self._children.append(child)
        if cancel_now is not None:
            child.cancel(cancel_now)

    def child(self) -> CancellationToken:
        return CancellationToken(parent=self)

    def add_callback(self, callback: Callable[[str], None]) -> None:
        reason: str | None = None
        with self._lock:
            if self._cancelled:
                reason = self._reason or "cancelled"
            else:
                self._callbacks.append(callback)
        if reason is not None:
            callback(reason)

    def cancel(self, reason: str = "cancelled") -> None:
        with self._lock:
            if self._cancelled:
                return
            self._cancelled = True
            self._reason = reason
            callbacks = list(self._callbacks)
            children = list(self._children)
            self._callbacks.clear()
            self._children.clear()
        self._event.set()
        for child in children:
            child.cancel(reason)
        for callback in callbacks:
            try:
                callback(reason)
            except Exception as exc:  # noqa: BLE001 - callbacks are isolated
                _logger.debug("cancellation callback failed: %s", exc)

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise CancelledError(self.reason or "cancelled")

    async def wait(self) -> None:
        while not self._event.is_set():
            await asyncio.sleep(0.005)

    def wait_sync(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout)


class CancellationSource:
    """Owns a cancellation token and can reset it for a new operation."""

    def __init__(self, parent: CancellationToken | None = None) -> None:
        self._lock = threading.RLock()
        self._token = CancellationToken(parent=parent)

    @property
    def token(self) -> CancellationToken:
        with self._lock:
            return self._token

    def cancel(self, reason: str = "cancelled") -> None:
        self.token.cancel(reason)

    def reset(self) -> CancellationToken:
        with self._lock:
            self._token = CancellationToken()
            return self._token
