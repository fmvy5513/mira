"""Test one saved backup model: send a tiny prompt the way a review would.

The probe builds the backup exactly as the review chain does
(``create_backup`` over the saved list and keys), with one attempt and a
short timeout, so a working result means a review can reach that backup.
What comes back to the browser is a result code, a sentence and an HTTP
status at most: never the provider's error text, which can echo the key or
the prompt.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from dataclasses import dataclass

import httpx

from mira.config import FallbackModelConfig, LLMConfig

# One attempt, short timeout: the person is waiting on the button.
PROBE_TIMEOUT_SECONDS = 30
PROBE_DEADLINE_SECONDS = 45
PROBE_PROMPT = "Reply with the single word OK."
# Small, but room for a reasoning model's hidden tokens. An explicit budget
# also keeps the provider from re-sending with a larger one.
PROBE_MAX_TOKENS = 1024

MESSAGES: dict[str, str] = {
    "ok": "The backup model answered.",
    "refused": "The backup model is reachable, but it refused the test prompt.",
    "key_missing": "No API key: the server variable named for this backup is not set.",
    "auth": "The endpoint refused the API key.",
    "not_found": "The endpoint does not know this model or this path.",
    "rate_limited": "The endpoint is rate-limiting this key or its quota is used up.",
    "rejected": "The endpoint rejected the request.",
    "server_error": "The endpoint answered with a server error.",
    "timeout": "The endpoint did not answer in time.",
    "blocked": "Mira does not connect to this address.",
    "proxied": "This server sends LLM traffic through a proxy, which a backup set here does not use. Set this backup in mira.yaml.",
    "unreachable": "Mira could not connect to the endpoint.",
    "setup_failed": "Mira could not set up this backup.",
    "empty": "The endpoint answered with no text. The model may need a larger output budget.",
    "failed": "The test failed.",
}


@dataclass
class ProbeResult:
    ok: bool
    result: str
    message: str
    latency_ms: int
    http_status: int | None = None
    # The field the endpoint named in its error (``param: temperature``).
    detail: str | None = None


def _chain(exc: BaseException) -> list[BaseException]:
    seen: list[BaseException] = []
    current: BaseException | None = exc
    while current is not None and current not in seen and len(seen) < 10:
        seen.append(current)
        current = current.__cause__ or current.__context__
    return seen


def classify(exc: BaseException) -> tuple[str, int | None]:
    """A result code (a key of ``MESSAGES``) and the HTTP status, if any."""
    from mira.llm.endpoint_guard import BlockedDestinationError, ProxyRefusedError

    chain = _chain(exc)
    codes = {getattr(e, "code", None) for e in chain}
    if "fallback_key_missing" in codes:
        return "key_missing", None
    if "completion_blocked" in codes:
        return "refused", None
    if "empty_response" in codes:
        return "empty", None
    for e in chain:
        status = getattr(e, "status", None)
        if isinstance(status, int):
            if status in (401, 403):
                return "auth", status
            if status == 404:
                return "not_found", status
            if status == 429:
                return "rate_limited", status
            if status >= 500:
                return "server_error", status
            return "rejected", status
    if any(isinstance(e, BlockedDestinationError) for e in chain):
        return "blocked", None
    if any(isinstance(e, ProxyRefusedError) for e in chain):
        return "proxied", None
    if any(isinstance(e, (httpx.TimeoutException, TimeoutError)) for e in chain):
        return "timeout", None
    if any(isinstance(e, httpx.NetworkError) for e in chain):
        return "unreachable", None
    return "failed", None


def api_detail(exc: BaseException) -> str | None:
    """The safe field name an API error carried, if any (never its text)."""
    for e in _chain(exc):
        detail = getattr(e, "api_detail", None)
        if isinstance(detail, str) and detail:
            return detail
    return None


def probe_token(source: str, fallbacks: list[FallbackModelConfig], rev: str) -> str:
    """Names the backup list in effect: its source, order, endpoints and the
    database save revision. Never key material."""
    rows = [
        [b.api_style, b.base_url, b.model, b.api_key_env, bool(b.direct_connect)] for b in fallbacks
    ]
    raw = json.dumps([source, rev, rows], separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def probe_config(base: LLMConfig) -> LLMConfig:
    return base.model_copy(
        update={
            "max_retries": 1,
            "request_timeout": PROBE_TIMEOUT_SECONDS,
            "reasoning_effort": None,
        }
    )


async def probe_backup(base: LLMConfig, backup: FallbackModelConfig) -> ProbeResult:
    from mira.llm.fallback_chain import UnavailableProvider, create_backup

    started = time.monotonic()

    def done(result: str, status: int | None = None, detail: str | None = None) -> ProbeResult:
        return ProbeResult(
            ok=result == "ok",
            result=result,
            message=MESSAGES[result],
            latency_ms=int((time.monotonic() - started) * 1000),
            http_status=status,
            detail=detail,
        )

    # The same rule as the review chain: a backup named by a server variable
    # never falls back to another key variable.
    if backup.api_key is None and backup.api_key_env and not os.environ.get(backup.api_key_env):
        return done("key_missing")
    provider = create_backup(probe_config(base), backup)
    if isinstance(provider, UnavailableProvider):
        return done("setup_failed")
    try:
        await asyncio.wait_for(
            provider.complete(
                [{"role": "user", "content": PROBE_PROMPT}],
                json_mode=False,
                max_tokens=PROBE_MAX_TOKENS,
            ),
            timeout=PROBE_DEADLINE_SECONDS,
        )
    except Exception as exc:
        return done(*classify(exc), detail=_without_key(api_detail(exc), backup))
    return done("ok")


def _without_key(detail: str | None, backup: FallbackModelConfig) -> str | None:
    """Drop a detail that repeats any part of the key the probe sent."""
    key = (
        backup.api_key.get_secret_value()
        if backup.api_key is not None
        else (os.environ.get(backup.api_key_env) if backup.api_key_env else None)
    )
    if not detail or not key:
        return detail
    value = detail.split(": ", 1)[-1]
    if key in detail or (len(value) >= 8 and value in key):
        return None
    return detail
