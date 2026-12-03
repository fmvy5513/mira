"""Automatic retry of a review that failed for a transient reason.

Most "Mira did not review my PR" reports are an upstream model timeout, a 5xx
or a rate limit. Retrying those a couple of times with backoff recovers the
review without anyone commenting ``review-rest``.

This module is deliberately small and self-contained (no engine import) so the
retry loop, the transient/permanent classification and the resume rule live in
one place. ``run_with_retry`` wraps one review attempt; a caller that needs
durability (restart resume) can wrap or replace it.

Resume rule (no double posting):

* An attempt that *raised* never reached the posting/progress step, so the
  next attempt is a plain re-run of the same review.
* An attempt that *returned* with failed chunks already posted its findings and
  recorded the head SHA as reviewed, so the next attempt resumes exactly like
  ``review-rest``: only the failed paths are reviewed.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mira.exceptions import LLMError, MiraError, NonRetriableLLMError, ProviderError

if TYPE_CHECKING:
    from mira.config import ReviewConfig
    from mira.models import ChunkFailure, ReviewResult

logger = logging.getLogger(__name__)

# LLM error codes that retrying cannot fix: auth/config problems and a
# content-policy refusal (the answer to this very request).
_PERMANENT_LLM_CODES = frozenset(
    {
        "completion_blocked",
        "no_api_key",
        "fallback_key_missing",
        "no_tools",
        "bedrock_no_boto3",
        "bedrock_access_denied",
        "bedrock_model_not_found",
        "bedrock_validation_error",
        "codex_auth_file_missing",
        "codex_command_not_found",
    }
)

# Chunk failures that are about the size of the input, not about an outage.
_PERMANENT_CHUNK_REASON_PREFIXES = ("Review chunk budget exceeded", "Input budget exceeded")
# Security-pass failures a retry cannot fix: an over-budget hunk, a refusal.
_PERMANENT_SECURITY_REASON_PREFIXES = (
    "Security diff hunk exceeds the review token budget",
    "security pass blocked",
)

_STATUS_RE = re.compile(r"(?:→|->)\s*(\d{3})\b")
_TRANSIENT_HTTP = frozenset({408, 425, 429})


@dataclass(frozen=True)
class RetryPolicy:
    """How many times to try a review and how long to wait between tries."""

    max_attempts: int = 3
    delays: tuple[float, ...] = (60.0, 300.0)

    @classmethod
    def from_config(cls, review: ReviewConfig) -> RetryPolicy:
        try:
            return cls(
                max_attempts=max(1, int(review.retry_max_attempts)),
                delays=tuple(max(0.0, float(d)) for d in review.retry_delays_seconds),
            )
        except (TypeError, ValueError):
            return cls()

    def delay_after(self, attempt: int) -> float:
        """Seconds to wait after ``attempt`` (1-based) fails."""
        if not self.delays:
            return 0.0
        return self.delays[min(attempt - 1, len(self.delays) - 1)]


@dataclass
class RetryState:
    """Mutable state shared by every attempt of one retry loop."""

    # The check run kept in progress across attempts (reused, not recreated).
    check_run_id: int | None = None
    # Failures a retry cannot fix (e.g. chunk budget): carried forward so the
    # final outcome still reports them as incomplete.
    carried_failures: list[ChunkFailure] = field(default_factory=list)
    # The same for the security pass (an over-budget hunk, a refusal).
    carried_security_failures: list[ChunkFailure] = field(default_factory=list)


@dataclass(frozen=True)
class RetryAttempt:
    """What one review attempt needs to know about the retry loop."""

    number: int = 1
    max_attempts: int = 1
    # Paths to resume (review-rest style); ``None`` means a normal full run.
    resume_paths: frozenset[str] | None = None
    # Seconds the loop will wait if this attempt fails transiently; ``None``
    # when no attempt remains.
    next_delay: float | None = None
    state: RetryState = field(default_factory=RetryState)

    @property
    def will_retry(self) -> bool:
        return self.next_delay is not None


def is_terminal_error(exc: BaseException) -> bool:
    """True when a failed review would fail the same way again: one of Mira's
    own errors that retrying cannot fix (a refusal, a bad credential). Anything
    unclassified (a database or network hiccup) is not terminal.

    A platform (provider) error is terminal only when the platform gave a
    definite 4xx refusal (permission denied, not found): retrying gets the
    same answer. Without a status it reflects the PR's state at that moment
    (a diff not verified or collected yet), which can change; the deferral's
    own expiry bounds how long it is kept. A rate-limit 403 is a throttle,
    not a refusal. Other Mira errors (a settings read that failed, say) are
    not terminal either: only a model refusal or a bad model credential is."""
    if isinstance(exc, ProviderError):
        status = _http_status(exc)
        if status is None or _is_rate_limited(exc):
            return False
        return 400 <= status < 500 and status not in _TRANSIENT_HTTP
    return isinstance(exc, LLMError) and not is_transient_error(exc)


def _is_rate_limited(exc: BaseException) -> bool:
    """Whether a provider error (or what it wraps) is a rate limit."""
    seen: set[int] = set()
    cause: BaseException | None = exc
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if "RateLimit" in type(cause).__name__ or "rate limit" in str(cause).lower():
            return True
        cause = cause.__cause__ or cause.__context__
    return False


def _http_status(exc: BaseException) -> int | None:
    """The HTTP status behind a provider error, if one is known.

    Read from the message (``... -> 403``) or from the wrapped exception: a
    PyGithub ``GithubException`` carries ``status``, an ``httpx`` error its
    ``response``.
    """
    match = _STATUS_RE.search(str(exc))
    if match:
        return int(match.group(1))
    seen: set[int] = set()
    cause: BaseException | None = exc
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        status = getattr(cause, "status", None)
        if isinstance(status, int) and not isinstance(status, bool):
            return status
        response = getattr(cause, "response", None)
        code = getattr(response, "status_code", None)
        if isinstance(code, int) and not isinstance(code, bool):
            return code
        cause = cause.__cause__ or cause.__context__
    return None


def is_transient_error(exc: BaseException) -> bool:
    """True when a failed review attempt is worth retrying."""
    if isinstance(exc, NonRetriableLLMError):
        return False
    if isinstance(exc, LLMError):
        return exc.code not in _PERMANENT_LLM_CODES
    if isinstance(exc, ProviderError):
        match = _STATUS_RE.search(str(exc))
        if match:
            status = int(match.group(1))
            return status >= 500 or status in _TRANSIENT_HTTP
        # No HTTP status: a transport-level failure ("... failed: ...").
        return "failed" in str(exc).lower()
    if isinstance(exc, MiraError):
        return False
    try:
        import httpx

        if isinstance(exc, httpx.TransportError):
            return True
    except ImportError:  # pragma: no cover
        pass
    return isinstance(exc, TimeoutError | ConnectionError)


def retryable_paths(result: object) -> frozenset[str]:
    """Paths a returned-but-incomplete review can resume (empty = not retryable)."""
    from mira.models import ReviewResult

    if not isinstance(result, ReviewResult):
        return frozenset()

    def transient(failures: list[ChunkFailure], permanent: tuple[str, ...]) -> set[str]:
        return {
            p for f in failures if not (f.reason or "").startswith(permanent) for p in f.paths if p
        }

    paths = transient(result.failed_chunks, _PERMANENT_CHUNK_REASON_PREFIXES)
    if result.failed_paths:
        paths &= set(result.failed_paths)
    # A transiently failed security pass is retried on its paths too: a
    # review that only lost its security pass is not complete.
    paths |= transient(result.security_failures, _PERMANENT_SECURITY_REASON_PREFIXES)
    return frozenset(paths)


def non_retryable_failures(result: object) -> list[ChunkFailure]:
    """Failed chunks a retry cannot fix (their paths are not resumable)."""
    from mira.models import ReviewResult

    if not isinstance(result, ReviewResult):
        return []
    return [
        f
        for f in result.failed_chunks
        if (f.reason or "").startswith(_PERMANENT_CHUNK_REASON_PREFIXES)
    ]


def non_retryable_security_failures(result: object) -> list[ChunkFailure]:
    """Security-pass failures a retry cannot fix."""
    from mira.models import ReviewResult

    if not isinstance(result, ReviewResult):
        return []
    return [
        f
        for f in result.security_failures
        if (f.reason or "").startswith(_PERMANENT_SECURITY_REASON_PREFIXES)
    ]


def merge_carried_failures(
    result: ReviewResult,
    carried: list[ChunkFailure],
    security: list[ChunkFailure] | None = None,
) -> None:
    """Add failures from earlier attempts to ``result`` (no duplicates)."""
    known = {(tuple(f.paths), f.reason) for f in result.security_failures}
    for f in security or []:
        if (tuple(f.paths), f.reason) not in known:
            known.add((tuple(f.paths), f.reason))
            result.security_failures.append(f)
    seen = {(tuple(f.paths), f.reason) for f in result.failed_chunks}
    for f in carried:
        key = (tuple(f.paths), f.reason)
        if key in seen:
            continue
        seen.add(key)
        result.failed_chunks.append(f)
        result.total_chunks += 1
        for p in f.paths:
            if p and p not in result.failed_paths:
                result.failed_paths.append(p)


def result_needs_retry(result: object) -> bool:
    return bool(retryable_paths(result))


def safe_failure_reason(exc: BaseException) -> str:
    """A short reason that is safe to show on the PR.

    Never the exception text: provider errors can echo response bodies, code
    or credentials. Only the error catalog's safe wording or a fixed phrase.
    """
    if isinstance(exc, LLMError):
        return exc.safe_message
    if isinstance(exc, ProviderError):
        return "A request to the code host failed."
    if isinstance(exc, TimeoutError):
        return "A request timed out."
    if isinstance(exc, ConnectionError):
        return "A network connection failed."
    return "An unexpected internal error occurred."


def format_delay(seconds: float) -> str:
    if seconds < 60:
        n = max(1, round(seconds))
        return f"{n} second{'s' if n != 1 else ''}"
    minutes = round(seconds / 60)
    return f"{minutes} minute{'s' if minutes != 1 else ''}"


async def run_with_retry(
    attempt_fn: Callable[[RetryAttempt], Awaitable[ReviewResult | None]],
    *,
    policy: RetryPolicy,
    still_current: Callable[[], Awaitable[bool]],
    label: str = "",
    sleep: Callable[[float], Awaitable[None]] | None = None,
    on_abandon: Callable[[RetryState], Awaitable[None]] | None = None,
) -> ReviewResult | None:
    """Run a review attempt, retrying transient failures with backoff.

    ``attempt_fn`` receives a :class:`RetryAttempt` and performs one review.
    ``still_current`` is checked after each wait: it must return False when the
    PR was closed/merged or got a newer push (which triggers its own review),
    and the retry is then dropped. A non-transient failure, or one on the last
    attempt, propagates unchanged. ``on_abandon`` runs when a pending retry is
    dropped, so a check run kept in progress can be closed.
    """
    state = RetryState()
    resume: frozenset[str] | None = None
    number = 1
    while True:
        last = number >= policy.max_attempts
        info = RetryAttempt(
            number=number,
            max_attempts=policy.max_attempts,
            resume_paths=resume,
            next_delay=None if last else policy.delay_after(number),
            state=state,
        )
        try:
            result = await attempt_fn(info)
        except Exception as exc:
            if last or not is_transient_error(exc):
                raise
            reason = type(exc).__name__
        else:
            state.carried_failures = non_retryable_failures(result)
            state.carried_security_failures = non_retryable_security_failures(result)
            paths = retryable_paths(result)
            if last or not paths:
                return result
            resume = paths
            reason = "incomplete review"

        delay = policy.delay_after(number)
        logger.warning(
            "Review of %s failed transiently (%s, attempt %d of %d); retrying in %.0fs",
            label,
            reason,
            number,
            policy.max_attempts,
            delay,
        )
        await (sleep or asyncio.sleep)(delay)
        if not await still_current():
            logger.info("Dropping review retry for %s: PR no longer eligible", label)
            if on_abandon is not None:
                try:
                    await on_abandon(state)
                except Exception as exc:
                    logger.warning("Retry cleanup failed for %s: %s", label, type(exc).__name__)
            return None
        number += 1
