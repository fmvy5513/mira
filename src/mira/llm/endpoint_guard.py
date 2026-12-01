"""Refuse LLM connections to link-local and cloud metadata addresses.

A backup model set on the dashboard may point at any host an admin chooses,
internal gateways included, but never at a cloud metadata service: that
service hands out the server's own cloud credentials. Checking the URL text is
not enough, because a host name can resolve (or later re-resolve) to such an
address. So the check runs inside the HTTP client, on the address the socket
actually connects to.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Iterable
from typing import Any

import anyio
import httpcore
import httpx

# Host names of cloud metadata services, refused before any DNS lookup.
METADATA_HOSTS = frozenset({"metadata.google.internal", "metadata", "metadata.azure.com"})


def blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Link-local (cloud metadata), unspecified or multicast, also IPv4-mapped."""
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    return ip.is_link_local or ip.is_unspecified or ip.is_multicast


def blocked_host(host: str) -> bool:
    """Whether ``host`` (a name or an IP literal) is refused as written."""
    host = host.strip().lower().strip("[]").rstrip(".")
    if host in METADATA_HOSTS:
        return True
    try:
        return blocked_ip(ipaddress.ip_address(host))
    except ValueError:
        return False


class BlockedDestinationError(httpcore.ConnectError):
    """The resolved address is one Mira may never connect to."""


class GuardedNetworkBackend(httpcore.AsyncNetworkBackend):
    """Resolve the host itself, refuse a blocked address, connect to the rest.

    The connection is opened to the vetted IP address, so the HTTP client
    never resolves the name a second time. TLS still uses the original host
    name (httpcore passes it to ``start_tls`` separately).
    """

    def __init__(self, inner: httpcore.AsyncNetworkBackend) -> None:
        self._inner = inner

    async def _addresses(self, host: str, port: int) -> list[str]:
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

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        last: Exception | None = None
        for address in await self._addresses(host, port):
            try:
                return await self._inner.connect_tcp(
                    address,
                    port,
                    timeout=timeout,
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


def guard_transport(transport: object) -> None:
    """Route a real httpx transport's connections through the guard, in place.

    Anything else (a test's mock transport) is left alone.
    """
    if not isinstance(transport, httpx.AsyncHTTPTransport):
        return
    pool = transport._pool
    if not isinstance(pool._network_backend, GuardedNetworkBackend):
        pool._network_backend = GuardedNetworkBackend(pool._network_backend)


def guarded(client: httpx.AsyncClient) -> httpx.AsyncClient:
    """Return ``client`` with its direct connections passing the guard.

    Every LLM call wraps its client in this. Proxied requests
    (``HTTPS_PROXY``) go to the proxy, which makes its own connection; the
    guard applies to direct connections.
    """
    guard_transport(getattr(client, "_transport", None))
    return client
