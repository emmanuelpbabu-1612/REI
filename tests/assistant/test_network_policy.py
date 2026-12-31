"""Acceptance 8 (network part): offline policy blocks sockets."""

from __future__ import annotations

import asyncio
import socket

import pytest

from rei.assistant.core.network import (
    NetworkGateway,
    NetworkMode,
    SocketBlocked,
    blocked_sockets,
)


def test_offline_gateway_refuses_hosts_and_async_paths() -> None:
    gateway = NetworkGateway(NetworkMode.OFFLINE)
    with pytest.raises(SocketBlocked):
        gateway.check_host("example.com", 443)
    with pytest.raises(SocketBlocked):
        gateway.check_url("https://example.com/path")
    async def attempt_connect():
        return await gateway.open_connection("example.com", 443)

    with pytest.raises(SocketBlocked):
        asyncio.run(attempt_connect())
    with pytest.raises(SocketBlocked):
        asyncio.run(gateway.request("GET", "https://example.com"))
    with pytest.raises(SocketBlocked):
        gateway.check_url("not-a-url")


def test_allow_listed_gateway_exact_and_local_loopback() -> None:
    gateway = NetworkGateway(
        NetworkMode.ALLOW_LISTED_PROVIDERS,
        allowed_providers=("api.example.com",),
        local_providers=("127.0.0.1",),
    )
    gateway.check_host("api.example.com", 443)
    gateway.check_host("API.EXAMPLE.COM")
    gateway.check_host("127.0.0.1", 11434)
    with pytest.raises(SocketBlocked):
        gateway.check_host("evil.example.com")
    with pytest.raises(SocketBlocked):
        gateway.check_host("localhost", 11434)
    gateway.check_url("https://api.example.com/v1")
    with pytest.raises(NotImplementedError):
        asyncio.run(gateway.request("GET", "https://api.example.com/v1"))


def test_open_mode_allows_host_check_but_has_no_http_impl() -> None:
    gateway = NetworkGateway(NetworkMode.OPEN)
    gateway.check_host("anything.example")
    with pytest.raises(NotImplementedError):
        asyncio.run(gateway.request("GET", "https://anything.example"))


def test_blocked_sockets_context_blocks_and_restores() -> None:
    original_connect = socket.socket.connect
    original_create = socket.create_connection
    with blocked_sockets():
        with pytest.raises(AssertionError):
            socket.create_connection(("127.0.0.1", 9), timeout=0.01)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(AssertionError):
                sock.connect(("127.0.0.1", 9))
        finally:
            sock.close()
    assert socket.socket.connect is original_connect
    assert socket.create_connection is original_create


def test_network_mode_values() -> None:
    assert NetworkMode.OFFLINE.value == "offline"
    assert NetworkMode.ALLOW_LISTED_PROVIDERS.value == "allow_listed_providers"
    assert NetworkMode.OPEN.value == "open"
