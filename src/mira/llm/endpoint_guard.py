"""Refuse LLM connections to link-local and cloud metadata addresses.

A backup model set on the dashboard may point at any host an admin chooses,
internal gateways included, but never at a cloud metadata service: that
service hands out the server's own cloud credentials. Checking the URL text is
not enough, because a host name can resolve (or later re-resolve) to such an
address. So the check runs inside the HTTP client, on the address the socket
actually connects to. For deployment-configured endpoints a proxied request
is checked on the destination host before it reaches the proxy. A backup set
on the dashboard never uses a proxy: where the environment would proxy it, it
is refused.
"""

from __future__ import annotations

import ipaddress
import socket
import time
from collections.abc import Iterable
from typing import Any

import anyio
import httpcore
import httpx

# Host names of cloud metadata services, refused before any DNS lookup.
METADATA_HOSTS = frozenset({"metadata.google.internal", "metadata", "metadata.azure.com"})

# Metadata addresses outside the link-local ranges (169.254.0.0/16 and
# fe80::/10 are refused as ranges): AWS's IPv6 instance metadata service and
# Alibaba Cloud's metadata service.
METADATA_IPS = frozenset(
    {ipaddress.ip_address("fd00:ec2::254"), ipaddress.ip_address("100.100.100.200")}
)


def blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Link-local, unspecified, multicast or a known metadata address."""
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    return ip.is_link_local or ip.is_unspecified or ip.is_multicast or ip in METADATA_IPS


def blocked_host(host: str) -> bool:
    """Whether ``host`` (a name or an IP literal) is refused as written."""
    host = host.strip().lower().strip("[]").rstrip(".")
    if host in METADATA_HOSTS:
        return True
    try:
        return blocked_ip(ipaddress.ip_address(host.split("%", 1)[0]))
    except ValueError:
        return False


class BlockedDestinationError(httpcore.ConnectError):
    """The resolved address is one Mira may never connect to."""


async def vetted_addresses(host: str, port: int) -> list[str]:
    """The addresses ``host`` resolves to; refuse it if any one is blocked."""
    if blocked_host(host):
        raise BlockedDestinationError(f"Mira does not connect to {host}.")
    try:
        return [str(ipaddress.ip_address(host.strip("[]")))]
    except ValueError:
        pass
    try:
        infos = await anyio.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except OSError as exc:
        raise httpcore.ConnectError(str(exc)) from exc
    addresses: list[str] = []
    for info in infos:
        address = str(info[4][0])
        if blocked_ip(ipaddress.ip_address(address.split("%", 1)[0])):
            # One bad record refuses the host: never pick around it.
            raise BlockedDestinationError(f"{host} resolves to an address Mira does not use.")
        if address not in addresses:
            addresses.append(address)
    if not addresses:
        raise httpcore.ConnectError(f"{host} did not resolve.")
    return addresses


class GuardedNetworkBackend(httpcore.AsyncNetworkBackend):
    """Resolve the host itself, refuse a blocked address, connect to the rest.

    The connection is opened to the vetted IP address, so the HTTP client
    never resolves the name a second time. TLS still uses the original host
    name (httpcore passes it to ``start_tls`` separately). One connect
    timeout covers the lookup and every address tried.
    """

    def __init__(self, inner: httpcore.AsyncNetworkBackend) -> None:
        self._inner = inner

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        deadline = None if timeout is None else time.monotonic() + timeout

        def remaining() -> float | None:
            if deadline is None:
                return None
            left = deadline - time.monotonic()
            if left <= 0:
                raise httpcore.ConnectTimeout(f"Connecting to {host} timed out.")
            return left

        try:
            with anyio.fail_after(timeout):
                addresses = await vetted_addresses(host, port)
        except TimeoutError as exc:
            raise httpcore.ConnectTimeout(f"Looking up {host} timed out.") from exc
        last: Exception | None = None
        for address in addresses:
            try:
                return await self._inner.connect_tcp(
                    address,
                    port,
                    timeout=remaining(),
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                last = exc
        assert last is not None
        raise last

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        return await self._inner.connect_unix_socket(
            path, timeout=timeout, socket_options=socket_options
        )

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


class ProxyRefusedError(httpx.ConnectError):
    """A dashboard-set backup asked to go through the server's proxy."""


class ProxyRefusedTransport(httpx.AsyncBaseTransport):
    """A proxy route a dashboard-set backup may not use.

    The proxy resolves the host itself, so Mira cannot check the address it
    dials; going direct instead would skip the operator's egress policy. So
    the request is refused: such an endpoint belongs in mira.yaml.
    """

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        raise ProxyRefusedError(
            "This server sends LLM traffic through a proxy. A backup set on the "
            "dashboard does not use the proxy; set this backup in mira.yaml.",
            request=request,
        )


class GuardedProxyTransport(httpx.AsyncBaseTransport):
    """A proxy route that refuses a blocked destination before sending.

    The proxy resolves the destination itself, so this resolves the
    destination host the same way and refuses it before the proxy sees it.
    """

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner = inner

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        port = request.url.port or (443 if request.url.scheme == "https" else 80)
        try:
            await vetted_addresses(request.url.host, port)
        except httpcore.ConnectError as exc:
            raise httpx.ConnectError(str(exc), request=request) from exc
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


def guard_transport(transport: object) -> None:
    """Route a real httpx transport's connections through the guard, in place.

    Anything else (a test's mock transport) is left alone.
    """
    if not isinstance(transport, httpx.AsyncHTTPTransport):
        return
    pool = transport._pool
    if not isinstance(pool._network_backend, GuardedNetworkBackend):
        pool._network_backend = GuardedNetworkBackend(pool._network_backend)


def guarded(client: httpx.AsyncClient, *, direct: bool = False) -> httpx.AsyncClient:
    """Return ``client`` with every route passing the guard.

    Every LLM call wraps its client in this. Direct connections are checked
    on the address they connect to. Proxied requests to endpoints the
    deployment configured are checked on the destination host before the
    proxy is contacted.

    With ``direct`` (a backup an admin set on the dashboard) a request the
    environment would send through a proxy is refused, never sent through the
    proxy (Mira cannot check the address the proxy dials) and never sent
    direct (that would skip the operator's egress policy). Hosts the
    environment exempts from the proxy (``NO_PROXY``) connect directly,
    checked on the address dialed.
    """
    guard_transport(getattr(client, "_transport", None))
    mounts = getattr(client, "_mounts", None)
    if direct and isinstance(mounts, dict):
        for pattern, transport in list(mounts.items()):
            if transport is not None:
                mounts[pattern] = ProxyRefusedTransport()
    elif isinstance(mounts, dict):
        for pattern, transport in list(mounts.items()):
            if transport is not None and not isinstance(transport, GuardedProxyTransport):
                mounts[pattern] = GuardedProxyTransport(transport)
    return client
