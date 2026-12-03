"""What went wrong with a model endpoint, and what each endpoint last did.

Two jobs, kept together because they share one vocabulary:

* ``describe_failure`` / ``failure_summary`` turn an exception into an HTTP
  status and a coarse category (``quota``, ``rate_limit``, ``auth``,
  ``bad_request``, ``server_error``, ``timeout``, ``network``, ``unknown``).
  Logs say *that*, never the provider's error text: that text carries response
  bodies and model output, which belong to the reviewed code.
* ``registry`` keeps, per configured endpoint, the outcome of its last real
  call and of its last scheduled probe. It lives in memory: a probe refills it
  within a minute of a restart, it needs no migration on either database
  backend, and nothing in it is worth keeping across a deploy.

Nothing here stores a key, a credential in a URL or an error body.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)

CATEGORIES = (
    "quota",
    "rate_limit",
    "auth",
    "bad_request",
    "server_error",
    "timeout",
    "network",
    "refused",
    "bad_output",
    "unknown",
)


# Provider error identifiers (``error.code`` / ``error.type``) that are public,
# documented names. Anything else a gateway sends is dropped: a value can pass
# the identifier-shape check and still be an internal name or a credential.
_PUBLIC_DETAIL_VALUES = frozenset(
    {
        "insufficient_quota",
        "rate_limit_exceeded",
        "rate_limit_error",
        "invalid_api_key",
        "invalid_request_error",
        "authentication_error",
        "permission_error",
        "not_found_error",
        "model_not_found",
        "server_error",
        "api_error",
        "overloaded_error",
        "context_length_exceeded",
        "billing_not_active",
        "unsupported_value",
        "unsupported_parameter",
    }
)


def _public_detail(idents: object) -> str | None:
    """``code: x`` or ``type: x`` for the first field whose value is a known public name."""
    if not isinstance(idents, dict):
        return None
    for key in ("code", "type"):
        value = idents.get(key)
        if isinstance(value, str) and value in _PUBLIC_DETAIL_VALUES:
            return f"{key}: {value}"
    return None


def _chain(exc: BaseException) -> list[BaseException]:
    seen: list[BaseException] = []
    current: BaseException | None = exc
    while current is not None and current not in seen and len(seen) < 10:
        seen.append(current)
        # Explicit causes only (``raise X from Y``). The implicit context of a
        # legacy fallback's error is the primary's failure, a different attempt.
        current = current.__cause__
    return seen


def _category_for_status(status: int, hint: str | None) -> str:
    if hint in ("quota", "rate_limit", "auth"):
        # The body is more specific than the code: gateways answer an
        # exhausted quota with 402, 403, 429 or even 500.
        return hint
    if status == 402:
        return "quota"
    if status in (401, 403):
        return "auth"
    if status == 429:
        return "rate_limit"
    if status in (408, 504):
        return "timeout"
    if status >= 500:
        return "server_error"
    return "bad_request"


def _client_error_status(exc: BaseException) -> int | None:
    """HTTP status of a botocore ``ClientError`` (``response.ResponseMetadata``).

    Read structurally so providers other than Bedrock need no botocore.
    """
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return None
    meta = response.get("ResponseMetadata")
    status = meta.get("HTTPStatusCode") if isinstance(meta, dict) else None
    if isinstance(status, int) and not isinstance(status, bool):
        return status
    return None


def describe_failure(exc: BaseException) -> tuple[int | None, str, str | None]:
    """``(http_status, category, detail)`` for an error, read through its causes.

    ``detail`` is the bounded ``param: x`` / ``code: x`` / ``type: x``
    identifier the error already vetted (``LLMError.api_detail``), or None.
    """
    chain = _chain(exc)
    codes = {getattr(e, "code", None) for e in chain}
    detail = next(
        (d for d in (_public_detail(getattr(e, "api_idents", None)) for e in chain) if d),
        None,
    )
    if "completion_blocked" in codes:
        return None, "refused", detail
    from mira.exceptions import StructuredOutputError

    # The error itself, not its implicit context: an error raised while
    # handling a prose answer is not prose.
    if isinstance(exc, StructuredOutputError):
        return None, "bad_output", detail
    if "fallback_key_missing" in codes or "no_api_key" in codes:
        return None, "auth", detail
    for e in chain:
        status = getattr(e, "status", None)
        if not isinstance(status, int) or isinstance(status, bool):
            status = _client_error_status(e)
        if isinstance(status, int) and not isinstance(status, bool):
            return status, _category_for_status(status, getattr(e, "body_hint", None)), detail
    if any(
        isinstance(e, (httpx.TimeoutException, TimeoutError, asyncio.TimeoutError)) for e in chain
    ):
        return None, "timeout", detail
    if any(
        isinstance(e, (httpx.NetworkError, httpx.TransportError, ConnectionError)) for e in chain
    ):
        return None, "network", detail
    return None, "unknown", detail


def failure_summary(exc: BaseException) -> str:
    """What a failover log line may say about an error.

    The error type and code, the HTTP status and a category. Never the error
    text itself: provider errors carry response bodies and model output.
    """
    code = getattr(exc, "code", None)
    name = f"{type(exc).__name__}({code})" if code else type(exc).__name__
    status, category, detail = describe_failure(exc)
    parts = [name]
    if status is not None:
        parts.append(f"status={status}")
    parts.append(f"category={category}")
    if detail:
        parts.append(detail)
    return " ".join(parts)


@dataclass
class Outcome:
    ok: bool
    at: str
    status: int | None = None
    category: str | None = None
    detail: str | None = None
    latency_ms: int | None = None


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def outcome_from_exception(exc: BaseException, latency_ms: int | None = None) -> Outcome:
    status, category, detail = describe_failure(exc)
    return Outcome(
        ok=False, at=_now(), status=status, category=category, detail=detail, latency_ms=latency_ms
    )


def ok_outcome(latency_ms: int | None = None) -> Outcome:
    return Outcome(ok=True, at=_now(), latency_ms=latency_ms)


def _host(base_url: str | None) -> str | None:
    """The host of an endpoint URL: no scheme, path, query or credentials."""
    if not base_url:
        return None
    try:
        return urlsplit(base_url).hostname
    except ValueError:
        return None


def endpoint_key(role: str, api_style: str, model: str, base_url: str | None) -> str:
    """The private identity outcomes are filed under.

    Role, protocol, model and the normalized destination (host, port and path,
    never credentials or query). Two backups of one gateway on different paths
    stay apart, and a changed primary model or URL starts a fresh row. It is
    never shown: the API exposes only the host name.
    """
    dest = ""
    if base_url:
        try:
            parts = urlsplit(base_url)
            dest = (
                f"{parts.scheme.lower()}://{(parts.hostname or '').lower()}"
                f":{parts.port or ''}{parts.path.rstrip('/')}"
            )
        except ValueError:
            dest = "?"
    # A gateway may carry a tenant token in the path: keep only a digest of it.
    digest = hashlib.sha256(dest.encode("utf-8")).hexdigest()[:16] if dest else ""
    return f"{role}|{api_style}|{model}|{digest}"


class HealthRegistry:
    """Per-endpoint last real call and last probe. Safe from any thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rows: dict[str, dict[str, Any]] = {}

    def _row(self, key: str, role: str, model: str, api_style: str, base_url: str | None) -> dict:
        row = self._rows.setdefault(key, {"last_call": None, "last_probe": None})
        row.update(role=role, model=model, api_style=api_style, host=_host(base_url))
        row["touched"] = datetime.now(UTC)
        return row

    def record(
        self,
        kind: str,
        key: str,
        *,
        role: str,
        model: str,
        api_style: str,
        base_url: str | None,
        outcome: Outcome,
    ) -> None:
        """Store ``outcome`` as the endpoint's last ``call`` or ``probe``.

        Never raises: bookkeeping must not break a review.
        """
        try:
            with self._lock:
                self._row(key, role, model, api_style, base_url)[f"last_{kind}"] = outcome
        except Exception:
            logger.debug("Could not record LLM health", exc_info=True)

    def prune(self, active: set[str], older_than: timedelta) -> None:
        """Forget endpoints that are not configured now AND have been silent a while.

        Other purposes (indexing, security) use endpoints the review probe does
        not list, so "not in the probe's list" alone must not erase them.
        """
        cutoff = datetime.now(UTC) - older_than
        with self._lock:
            for key in [
                k for k, v in self._rows.items() if k not in active and v["touched"] < cutoff
            ]:
                del self._rows[key]

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = [(k, dict(v)) for k, v in self._rows.items()]
        out: list[dict[str, Any]] = []
        for _key, row in rows:
            out.append(
                {
                    "role": row["role"],
                    "model": row["model"],
                    "api_style": row["api_style"],
                    "host": row["host"],
                    "last_call": asdict(row["last_call"]) if row["last_call"] else None,
                    "last_probe": asdict(row["last_probe"]) if row["last_probe"] else None,
                }
            )
        # The primary first, then backups in the order they were first seen.
        out.sort(key=lambda r: 0 if r["role"] == "primary" else 1)
        return out

    def clear(self) -> None:
        with self._lock:
            self._rows.clear()


registry = HealthRegistry()


class FailoverLedger:
    """What one provider call learned about its legacy ``fallback_model``.

    Holds finished outcomes only (status, category), never an exception, so
    nothing keeps a traceback or a provider response alive.
    """

    def __init__(self) -> None:
        self.primary: Outcome | None = None
        self.fallback: Outcome | None = None


_ledger: ContextVar[FailoverLedger | None] = ContextVar("_failover_ledger", default=None)


@contextmanager
def track_call() -> Iterator[FailoverLedger]:
    """Open a ledger for one provider call; restored on exit.

    A provider that fails over to its ``fallback_model`` writes into it. With
    no recorder active the notes below do nothing, so unwrapped providers
    leave no state behind.
    """
    ledger = FailoverLedger()
    token = _ledger.set(ledger)
    try:
        yield ledger
    finally:
        _ledger.reset(token)


def note_failover(primary_error: BaseException) -> None:
    """Called by a provider the moment it turns to its ``fallback_model``."""
    ledger = _ledger.get()
    if ledger is not None:
        ledger.primary = outcome_from_exception(primary_error)


def note_fallback_failure(fallback_error: BaseException) -> None:
    """Called when the ``fallback_model`` attempt itself failed."""
    # The caller wraps this error before anything outside sees it, so say what
    # it was here: the status and category, never the provider's text.
    logger.warning("Fallback model failed (%s)", failure_summary(fallback_error))
    ledger = _ledger.get()
    if ledger is not None:
        ledger.fallback = outcome_from_exception(fallback_error)


def record_provider_call(
    *,
    role: str,
    model: str,
    api_style: str,
    base_url: str | None,
    fallback_model: str | None,
    ledger: FailoverLedger,
    exc: BaseException | None,
) -> None:
    """File one finished call: the primary's outcome and, after a failover, the
    legacy fallback model's own."""
    own = ok_outcome() if exc is None else outcome_from_exception(exc)

    def put(r: str, m: str, outcome: Outcome) -> None:
        registry.record(
            "call",
            endpoint_key(r, api_style, m, base_url),
            role=r,
            model=m,
            api_style=api_style,
            base_url=base_url,
            outcome=outcome,
        )

    if ledger.primary is not None and fallback_model:
        put(role, model, ledger.primary)
        put("backup", fallback_model, ledger.fallback or own)
    else:
        put(role, model, own)


class RecordingProvider:
    """Wraps the single provider of a deployment with no backups.

    It forwards every call unchanged and files the outcome of each one as the
    primary endpoint's last real call, so ``/api/llm-health`` also works
    without ``llm.fallbacks``. Errors are re-raised as they came.

    It reports the wrapped provider's class (``__class__``), so
    ``isinstance`` checks against the real provider type still hold.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    @property
    def __class__(self) -> type:  # type: ignore[override]
        return self._inner.__class__

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _record(self, ledger: FailoverLedger, exc: BaseException | None) -> None:
        config = getattr(self._inner, "config", None)
        record_provider_call(
            role="primary",
            model=str(getattr(config, "model", "primary")),
            api_style=str(getattr(config, "api_style", "") or ""),
            base_url=getattr(config, "base_url", None),
            fallback_model=getattr(config, "fallback_model", None),
            ledger=ledger,
            exc=exc,
        )

    async def _run(self, name: str, *args: Any, **kwargs: Any) -> Any:
        with track_call() as ledger:
            try:
                result = await getattr(self._inner, name)(*args, **kwargs)
            except Exception as exc:
                self._record(ledger, exc)
                raise
            self._record(ledger, None)
            return result

    async def complete(self, *args: Any, **kwargs: Any) -> Any:
        return await self._run("complete", *args, **kwargs)

    async def complete_with_tools(self, *args: Any, **kwargs: Any) -> Any:
        return await self._run("complete_with_tools", *args, **kwargs)

    async def complete_agentic(self, *args: Any, **kwargs: Any) -> Any:
        return await self._run("complete_agentic", *args, **kwargs)

    async def review(self, *args: Any, **kwargs: Any) -> Any:
        return await self._run("review", *args, **kwargs)

    async def walkthrough(self, *args: Any, **kwargs: Any) -> Any:
        return await self._run("walkthrough", *args, **kwargs)
