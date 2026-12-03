"""Shared httpx timeouts: a short connect phase, the caller's own total.

A TLS handshake that hangs (seen via Cloudflare) used to wait the whole
request timeout (30-120 s) before failing. A short connect timeout fails
fast so the existing retry logic can open a fresh connection.
"""

from __future__ import annotations

import os

import httpx

DEFAULT_CONNECT_TIMEOUT = 10.0
CONNECT_TIMEOUT_ENV = "MIRA_HTTP_CONNECT_TIMEOUT"


def connect_timeout() -> float:
    """Connect timeout in seconds; ``MIRA_HTTP_CONNECT_TIMEOUT`` overrides it."""
    raw = os.environ.get(CONNECT_TIMEOUT_ENV, "").strip()
    if raw:
        try:
            value = float(raw)
        except ValueError:
            return DEFAULT_CONNECT_TIMEOUT
        if value > 0:
            return value
    return DEFAULT_CONNECT_TIMEOUT


def http_timeout(total: float) -> httpx.Timeout:
    """``total`` for read/write/pool, with a (shorter) connect timeout."""
    return httpx.Timeout(total, connect=min(connect_timeout(), float(total)))
