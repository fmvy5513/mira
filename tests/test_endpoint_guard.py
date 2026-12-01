"""The LLM client refuses link-local / metadata addresses at connect time."""

from __future__ import annotations

import socket

import httpcore
import httpx
import pytest

from mira.llm import endpoint_guard
from mira.llm.endpoint_guard import (
    BlockedDestinationError,
    GuardedNetworkBackend,
    blocked_host,
    guarded,
)


class _Inner(httpcore.AsyncNetworkBackend):
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        self.calls.append(host)
        raise httpcore.ConnectError("stub")

    async def connect_unix_socket(self, path, timeout=None, socket_options=None):
        raise httpcore.ConnectError("stub")

    async def sleep(self, seconds):
        return None


def _resolve_to(monkeypatch, *addresses: str) -> None:
    async def fake(host, port, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port)) for a in addresses]

    monkeypatch.setattr(endpoint_guard.anyio, "getaddrinfo", fake)


@pytest.mark.parametrize(
    "host",
    [
        "169.254.169.254",
        "metadata.google.internal",
        "[fe80::1]",
        "0.0.0.0",
        "::ffff:169.254.169.254",
    ],
)
def test_blocked_host_literals(host):
    assert blocked_host(host)


@pytest.mark.parametrize("host", ["api.anthropic.com", "10.0.0.5", "127.0.0.1", "gateway.internal"])
def test_allowed_host_literals(host):
    assert not blocked_host(host)


@pytest.mark.asyncio
async def test_name_resolving_to_metadata_never_connects(monkeypatch):
    _resolve_to(monkeypatch, "169.254.169.254")
    inner = _Inner()
    with pytest.raises(BlockedDestinationError):
        await GuardedNetworkBackend(inner).connect_tcp("evil.example.com", 443)
    assert inner.calls == []


@pytest.mark.asyncio
async def test_one_bad_record_refuses_the_host(monkeypatch):
    _resolve_to(monkeypatch, "93.184.216.34", "169.254.169.254")
    inner = _Inner()
    with pytest.raises(BlockedDestinationError):
        await GuardedNetworkBackend(inner).connect_tcp("mixed.example.com", 443)
    assert inner.calls == []


@pytest.mark.asyncio
async def test_connects_to_the_vetted_address(monkeypatch):
    _resolve_to(monkeypatch, "10.1.2.3")
    inner = _Inner()
    with pytest.raises(httpcore.ConnectError):
        await GuardedNetworkBackend(inner).connect_tcp("gateway.internal", 443)
    assert inner.calls == ["10.1.2.3"]


@pytest.mark.asyncio
async def test_real_client_refuses_metadata_url():
    async with guarded(httpx.AsyncClient(timeout=2)) as client:
        with pytest.raises(httpx.ConnectError):
            await client.get("http://169.254.169.254/latest/meta-data/")


def test_guard_is_idempotent_and_skips_mock_transports():
    client = guarded(guarded(httpx.AsyncClient()))
    backend = client._transport._pool._network_backend
    assert isinstance(backend, GuardedNetworkBackend)
    assert not isinstance(backend._inner, GuardedNetworkBackend)
    mock = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    assert guarded(mock) is mock
