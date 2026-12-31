"""Single network-policy choke point and offline socket guard."""

from __future__ import annotations

import asyncio
import contextlib
import socket
from collections.abc import Iterator
from enum import StrEnum
from typing import Any


class NetworkMode(StrEnum):
    OFFLINE = "offline"
    ALLOW_LISTED_PROVIDERS = "allow_listed_providers"
    OPEN = "open"


class SocketBlocked(PermissionError):
    """Raised when network policy forbids an outbound connection."""


class NetworkGateway:
    """Policy gateway every future adapter must use."""

    def __init__(
        self,
        mode: NetworkMode = NetworkMode.OFFLINE,
        allowed_providers: tuple[str, ...] | list[str] = (),
        local_providers: tuple[str, ...] | list[str] = (),
    ) -> None:
        self.mode = NetworkMode(mode)
        self.allowed_providers = frozenset(
            p.strip().lower() for p in allowed_providers if p.strip()
        )
        self.local_providers = frozenset(
            p.strip().lower() for p in local_providers if p.strip()
        )

    @staticmethod
    def _is_loopback(host: str) -> bool:
        return host in {"localhost", "127.0.0.1", "::1"}

    def check_host(self, host: str, port: int | None = None) -> None:
        host_l = host.strip().lower()
        if self.mode is NetworkMode.OFFLINE:
            raise SocketBlocked(f"offline network mode blocks host {host!r}")
        if self.mode is NetworkMode.ALLOW_LISTED_PROVIDERS:
            if host_l in self.allowed_providers:
                return
            if self._is_loopback(host_l) and host_l in self.local_providers:
                return
            raise SocketBlocked(
                f"host {host!r} is not in allow_listed_providers"
            )
        # OPEN requires explicit configuration; policy/confirmation still applies.
        return

    def check_url(self, url: str) -> None:
        from urllib.parse import urlparse

        parsed = urlparse(url)
        host = parsed.hostname or ""
        if not host:
            raise SocketBlocked(f"invalid URL host in {url!r}")
        self.check_host(host, parsed.port)

    async def open_connection(
        self, host: str, port: int, **kwargs: Any
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        self.check_host(host, port)
        return await asyncio.open_connection(host, port, **kwargs)

    async def request(self, method: str, url: str, **kwargs: Any) -> Any:
        """Reserved for A2/A3 adapters; refuses offline before any socket."""
        self.check_url(url)
        raise NotImplementedError(
            "network requests are not implemented in A1 (fake adapters only)"
        )


@contextlib.contextmanager
def blocked_sockets() -> Iterator[None]:
    """Patch outbound socket entry points and fail loudly if called."""
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_create_connection = socket.create_connection

    def _blocked(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("outbound socket attempt while blocked")

    socket.socket.connect = _blocked  # type: ignore[method-assign]
    socket.socket.connect_ex = _blocked  # type: ignore[method-assign]
    socket.create_connection = _blocked  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.socket.connect = orig_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = orig_connect_ex  # type: ignore[method-assign]
        socket.create_connection = orig_create_connection
