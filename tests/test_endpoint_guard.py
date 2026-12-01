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


@pytest.mark.parametrize("host", ["fd00:ec2::254", "100.100.100.200", "::ffff:100.100.100.200"])
def test_metadata_ips_outside_link_local_are_blocked(host):
    assert blocked_host(host)


@pytest.mark.parametrize("host", ["fd12:3456::1", "100.64.0.10", "192.168.1.20"])
def test_private_gateways_stay_allowed(host):
    assert not blocked_host(host)


@pytest.mark.asyncio
async def test_proxy_route_refuses_blocked_destination_before_the_proxy(monkeypatch):
    seen: list[str] = []

    class _Proxy(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            seen.append(str(request.url))
            return httpx.Response(200)

    client = httpx.AsyncClient(mounts={"all://": _Proxy()})
    async with guarded(client):
        with pytest.raises(httpx.ConnectError):
            await client.get("http://169.254.169.254/latest/meta-data/")
        _resolve_to(monkeypatch, "169.254.169.254")
        with pytest.raises(httpx.ConnectError):
            await client.get("https://rebind.example.com/v1")
        _resolve_to(monkeypatch, "10.0.0.5")
        assert (await client.get("https://gateway.internal/v1")).status_code == 200
    assert seen == ["https://gateway.internal/v1"]


@pytest.mark.asyncio
async def test_env_proxy_mounts_are_guarded(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    client = guarded(httpx.AsyncClient())
    assert client._mounts
    assert all(
        isinstance(t, endpoint_guard.GuardedProxyTransport)
        for t in client._mounts.values()
        if t is not None
    )
    await client.aclose()


@pytest.mark.asyncio
async def test_one_deadline_covers_lookup_and_dialing(monkeypatch):
    import anyio

    async def slow(host, port, **kwargs):
        await anyio.sleep(5)
        return []

    monkeypatch.setattr(endpoint_guard.anyio, "getaddrinfo", slow)
    with pytest.raises(httpcore.ConnectTimeout):
        await GuardedNetworkBackend(_Inner()).connect_tcp("slow.example.com", 443, timeout=0.1)

    timeouts: list[float | None] = []

    class _Slow(_Inner):
        async def connect_tcp(self, host, port, timeout=None, **kwargs):
            timeouts.append(timeout)
            await anyio.sleep(0.15)
            raise httpcore.ConnectTimeout("stub")

    _resolve_to(monkeypatch, "10.0.0.1", "10.0.0.2", "10.0.0.3")
    with pytest.raises(httpcore.ConnectTimeout):
        await GuardedNetworkBackend(_Slow()).connect_tcp("multi.example.com", 443, timeout=0.2)
    assert timeouts[0] <= 0.2
    assert len(timeouts) <= 2


@pytest.mark.asyncio
async def test_direct_clients_refuse_proxied_destinations(monkeypatch):
    from mira.llm.endpoint_guard import ProxyRefusedTransport

    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("NO_PROXY", "exempt.example")
    client = guarded(httpx.AsyncClient(), direct=True)
    routes = list(client._mounts.values())
    assert any(isinstance(t, ProxyRefusedTransport) for t in routes)
    assert all(t is None or isinstance(t, ProxyRefusedTransport) for t in routes)
    assert any(t is None for t in routes)  # NO_PROXY host stays direct
    assert isinstance(client._transport._pool._network_backend, GuardedNetworkBackend)
    with pytest.raises(httpx.ConnectError, match="mira.yaml"):
        await client.get("https://api.example.com/v1/models")
    await client.aclose()


async def test_direct_clients_without_proxy_are_unchanged(monkeypatch):
    for name in (
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "ALL_PROXY",
        "https_proxy",
        "http_proxy",
        "all_proxy",
        "NO_PROXY",
        "no_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    client = guarded(httpx.AsyncClient(), direct=True)
    assert not client._mounts
    await client.aclose()
