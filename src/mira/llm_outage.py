"""Model-service outages: park abandoned reviews, retry them, tell the admins.

When every configured model endpoint fails, a review is abandoned after the
retry ladder (a few minutes). Without this module nobody learns of it until a
person comments ``review-rest``. Here an abandoned review is *parked* in the
``review_deferrals`` table; a background worker probes the model service with
a tiny request every few minutes and, once it answers, runs the parked reviews
again (at most once each). A parked review is dropped when its head SHA moved
(the push triggers its own review), the PR is no longer open, or it waited
longer than ``outage.max_wait_hours`` (then the PR is told).

The same events feed an alert: after ``outage.alert_after_failures``
consecutive failures the outbound webhooks get ``llm.outage`` once, and
``llm.recovered`` once when the service answers again. The payloads hold only
times, endpoint (model) names, an error class and a count: never PR content,
code, prompts or error bodies.

Everything here is best-effort bookkeeping: nothing raises into the review
path, and logs carry error classes only.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

from mira.config import OutageConfig, load_config
from mira.exceptions import LLMError
from mira.llm_outage_store import (  # noqa: F401 - re-exported
    _COLS,
    _PG_DDL,
    _SQLITE_DDL,
    CLAIM_TTL_SECONDS,
    SUPPORTED_PLATFORMS,
    Deferral,
    _ensure,
    _exec,
    _read_state,
    _run,
    _swap_state,
    _transition,
    claim_deferral,
    clear_for_pr,
    count_deferrals,
    defer_review,
    expire_deferral,
    has_deferral,
    list_deferrals,
    load_state,
    note_failure,
    note_success,
    release_deferral,
    remove_deferral,
    renew_claim,
)

logger = logging.getLogger(__name__)

# LLM error codes that mean "every model endpoint failed".
OUTAGE_CODES = frozenset({"all_models_failed"})

# A running replay renews its claim this often, so a long review (or a long
# wait for the PR's slot) does not let another worker take the row.
CLAIM_RENEW_SECONDS = CLAIM_TTL_SECONDS / 3


# ── classification ──────────────────────────────────────────────────────


# Codes a single provider (no ``llm.fallbacks``) raises once its own retries
# are spent. They say "the call failed", not why, so the cause chain decides.
_EXHAUSTED_CODES = frozenset(
    {
        "completion_failed",
        "both_models_failed",
        "agentic_failed",
        "tool_call_failed",
        "bedrock_call_failed",
        "api_error",
        "bedrock_api_error",
        "codex_timeout",
    }
)
# ``health.describe_failure`` categories that mean the service or the route to
# it failed (so a later retry can succeed), as opposed to a refusal, a bad
# request, a bad credential or a malformed answer.
_OUTAGE_CATEGORIES = frozenset({"quota", "rate_limit", "server_error", "timeout", "network"})


# Provider-SDK errors that carry no HTTP status: timeouts and failed
# connections (botocore) and Bedrock's own throttling wrapper. Matched by class
# name so the SDK need not be installed.
_SDK_OUTAGE_ERROR_NAMES = frozenset(
    {
        "ReadTimeoutError",
        "ConnectTimeoutError",
        "EndpointConnectionError",
        "ConnectionClosedError",
        "ProxyConnectionError",
        "_BedrockThrottlingError",
        "ThrottlingException",
        "ServiceUnavailableException",
    }
)


def _has_sdk_outage_cause(exc: BaseException) -> bool:
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if type(cur).__name__ in _SDK_OUTAGE_ERROR_NAMES:
            return True
        cur = cur.__cause__
    return False


def exception_outage_class(exc: BaseException) -> str:
    """The outage code of an exception, or ``""`` when it is not an outage.

    The backup chain raises ``all_models_failed`` itself. A single provider
    (the default: no ``llm.fallbacks``) raises its own code once its retries are
    spent, so a service or transport failure at the root of that error counts
    as the same outage; a policy refusal or a malformed answer never does.
    """
    if not isinstance(exc, LLMError):
        return ""
    if exc.code in OUTAGE_CODES:
        return exc.code
    if exc.code in _EXHAUSTED_CODES:
        from mira.llm.health import describe_failure

        if describe_failure(exc)[1] in _OUTAGE_CATEGORIES or _has_sdk_outage_cause(exc):
            return "all_models_failed"
    return ""


def mark_parked(exc: BaseException) -> None:
    """Note on ``exc`` that its review was stored for a later retry."""
    with contextlib.suppress(Exception):
        exc.outage_parked = True  # type: ignore[attr-defined]


def is_parked(exc: BaseException) -> bool:
    """True when the review that failed with ``exc`` waits for a retry, so the
    failure is not final."""
    return getattr(exc, "outage_parked", False) is True


def result_outage_class(result: object) -> str:
    """The outage code of a returned review in which every chunk failed.

    Only a review that produced nothing counts: some chunks failing is a
    partial review (the retry loop and ``review-rest`` handle it).
    """
    failures = list(getattr(result, "failed_chunks", None) or [])
    if not failures or getattr(result, "comments", None):
        return ""
    total = int(getattr(result, "total_chunks", 0) or 0)
    if total <= 0 or len(failures) < total:
        return ""
    codes = {getattr(f, "code", "") for f in failures}
    if codes and codes <= OUTAGE_CODES:
        return next(iter(codes))
    return ""


def result_proves_model_up(result: object) -> bool:
    """True when a returned review got an answer from the model for some chunk."""
    total = int(getattr(result, "total_chunks", 0) or 0)
    failed = len(getattr(result, "failed_chunks", None) or [])
    return total > 0 and failed < total


# ── storage (mira.llm_outage_store) ───────────────────────────────────────


async def _keep_claim(db: Any, entry: Deferral, token: str) -> None:
    """Heartbeat: renew the claim until cancelled."""
    while True:
        await asyncio.sleep(CLAIM_RENEW_SECONDS)
        try:
            renew_claim(db, entry, token)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Renewing a review claim failed: %s", type(exc).__name__)


def configured_endpoints() -> list[str]:
    """Model names of the review endpoint and its backups (never URLs or keys)."""
    try:
        from mira.dashboard.models_config import llm_config_for

        llm = llm_config_for("review", load_config().llm)
        return [str(llm.model), *[str(f.model) for f in llm.fallbacks]]
    except Exception:  # noqa: BLE001
        return []


async def _dispatch(event: str, payload: dict[str, Any]) -> None:
    from mira.outbound_webhooks import dispatch_event

    await dispatch_event(event, payload)


def _app_db() -> Any:
    from mira.platforms.index_handlers import _get_app_db

    return _get_app_db()


# ── hooks called from the review path ───────────────────────────────────


async def on_review_outage(
    provider: Any,
    *,
    platform: str,
    owner: str,
    repo: str,
    number: int,
    pr_url: str,
    pr_title: str = "",
    head_sha: str = "",
    installation_id: int = 0,
    error_class: str,
    full_diff: bool = False,
    sender: str = "",
    push_triggered: bool = False,
    cfg: OutageConfig | None = None,
    db: Any = None,
) -> bool:
    """A review was abandoned because every model failed: park it, count it,
    and alert the administrators when the streak is long enough. Returns
    whether the review was stored for a retry."""
    stored = False
    try:
        cfg = cfg or load_config().outage
        if not cfg.enabled:
            return False
        db = db or _app_db()
        if not head_sha:
            try:
                head_sha = (await provider.get_pr_info(pr_url)).head_sha
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not read head of %s: %s", pr_url, type(exc).__name__)
        stored = defer_review(
            db,
            platform=platform,
            owner=owner,
            repo=repo,
            pr_number=number,
            head_sha=head_sha,
            installation_id=installation_id,
            pr_title=pr_title,
            pr_url=pr_url,
            error_class=error_class,
            full_diff=full_diff,
            sender=sender,
            push_triggered=push_triggered,
            max_wait_seconds=cfg.max_wait_hours * 3600,
        )
        payload = note_failure(
            db,
            error_class=error_class,
            endpoints=configured_endpoints(),
            threshold=cfg.alert_after_failures,
        )
        if payload:
            from mira.outbound_webhooks import LLM_OUTAGE

            await _dispatch(LLM_OUTAGE, payload)
    except Exception as exc:  # noqa: BLE001 - never into the review path
        logger.warning("Outage tracking failed: %s", type(exc).__name__)
    return stored


async def on_review_ok(
    platform: str,
    owner: str,
    repo: str,
    number: int,
    *,
    complete: bool = True,
    db: Any = None,
) -> None:
    """A review got an answer from the model: end any outage.

    The PR's parked review is forgotten only when this review was complete; a
    partial one (some chunks failed) leaves it for the recovery worker.
    """
    try:
        if not load_config().outage.enabled:
            return
        db = db or _app_db()
        if complete:
            clear_for_pr(db, platform, owner, repo, number)
        payload = note_success(db)
        if payload:
            from mira.outbound_webhooks import LLM_RECOVERED

            await _dispatch(LLM_RECOVERED, payload)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Outage tracking failed: %s", type(exc).__name__)


# ── background worker ───────────────────────────────────────────────────

Probe = Callable[[], Awaitable[tuple[bool, str]]]
Redispatch = Callable[[Deferral], Awaitable[bool]]
Expire = Callable[[Deferral], Awaitable[None]]


@dataclass
class PlatformHooks:
    """How the worker acts on one platform's parked reviews."""

    redispatch: Redispatch  # True = a review was started, False = dropped
    expire: Expire  # tell the PR the review will not be retried


async def _probe_one(llm: Any, timeout: float) -> None:
    # The health probe's own request: room for a reasoning model's hidden
    # tokens, and an empty reply still counts as an answer.
    from mira.llm.health_probe import _ping

    await asyncio.wait_for(_ping(llm), timeout)


async def probe_model_service(timeout: float = 45.0) -> tuple[bool, str]:
    """One tiny completion against each configured review endpoint in turn.

    The service is up when any endpoint answers (a review would reach it
    through the backup chain). Each endpoint gets its own time limit, so a
    hung primary cannot hide a healthy backup. Returns ``(ok, error_class)``;
    the error class is a code or class name, never the error text.
    """
    last = ""
    try:
        from mira.dashboard.models_config import llm_config_for
        from mira.llm import _create_single
        from mira.llm.fallback_chain import (
            backup_key_missing,
            build_or_unavailable,
            create_backup,
        )
        from mira.llm.health_probe import _NO_FALLBACK_MODEL_PROVIDERS, _probe_config

        # Built without ``create_llm``: its recording wrapper would file the
        # probe as the endpoint's most recent real call.
        configured = llm_config_for("review", load_config().llm)
        base = _probe_config(configured)

        def _guarded(b: Any) -> Callable[[], Any]:
            def build() -> Any:
                # The chain never contacts a backup whose named key is unset
                # (another key would be sent to its host): neither may a probe.
                if backup_key_missing(b):
                    raise LLMError("fallback_key_missing", model=b.model, api_key_env=b.api_key_env)
                return create_backup(base, b)

            return build

        endpoints: list[Callable[[], Any]] = [
            lambda: build_or_unavailable(base, lambda: _create_single(base))
        ]
        if (
            configured.fallback_model
            and configured.fallback_model != configured.model
            and configured.provider not in _NO_FALLBACK_MODEL_PROVIDERS
        ):
            # The same-endpoint legacy fallback model a real review still uses.
            legacy = base.model_copy(update={"model": configured.fallback_model})
            endpoints.append(lambda: build_or_unavailable(legacy, lambda: _create_single(legacy)))
        endpoints += [_guarded(b) for b in configured.fallbacks]
    except Exception as exc:  # noqa: BLE001
        return False, str(getattr(exc, "code", "") or type(exc).__name__)[:64]
    for build in endpoints:
        try:
            await _probe_one(build(), timeout)
            return True, ""
        except Exception as exc:  # noqa: BLE001
            last = str(getattr(exc, "code", "") or type(exc).__name__)[:64]
    return False, last or "all_models_failed"


def _parked_again(db: Any, entry: Deferral) -> bool:
    """True when the review of ``entry`` parked itself again (its epoch moved)."""
    try:
        return any(e.id == entry.id and e.epoch != entry.epoch for e in list_deferrals(db))
    except Exception:  # noqa: BLE001
        return False


async def tick(
    db: Any,
    hooks: dict[str, PlatformHooks],
    *,
    cfg: OutageConfig | None = None,
    probe: Probe | None = None,
    now: float | None = None,
    pause: float = 0.0,
) -> dict[str, int]:
    """One worker pass. Returns counters (for logs and tests)."""
    cfg = cfg or load_config().outage
    probe = probe or probe_model_service
    t = time.time() if now is None else now
    stats = {"expired": 0, "retried": 0, "dropped": 0, "waiting": 0, "probe_failed": 0}

    mono0 = time.monotonic()

    def _now() -> float:
        # Injected ``now`` plus the time this pass has spent since.
        return t + (time.monotonic() - mono0)

    async def _expire(entry: Deferral) -> None:
        # Only the worker whose conditional delete removed the row says so.
        try:
            if not expire_deferral(db, entry, _now()):
                return
            stats["expired"] += 1
            await hooks[entry.platform].expire(entry)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Expiring deferred review failed: %s", type(exc).__name__)

    # Only the platforms this worker can act on: another worker (with the
    # credentials) owns the rest, and neither expires nor drops them here.
    parked = list_deferrals(db)
    entries = [e for e in parked if e.platform in hooks]
    live: list[Deferral] = []
    for entry in entries:
        if entry.expires_at > t:
            live.append(entry)
            continue
        await _expire(entry)

    state = load_state(db)
    # Health probing is global: any parked review, whoever services it, counts.
    if not live and not state and not parked:
        return stats

    ok, error_class = await probe()
    if not ok:
        stats["probe_failed"] = 1
        stats["waiting"] = len(live)
        payload = note_failure(
            db,
            error_class=error_class,
            endpoints=configured_endpoints(),
            threshold=cfg.alert_after_failures,
            # Every server on the database probes on its own timer: one failed
            # round counts once, however many servers saw it.
            probe_window=cfg.probe_interval_minutes * 30,
            now=_now(),
        )
        if payload:
            from mira.outbound_webhooks import LLM_OUTAGE

            await _dispatch(LLM_OUTAGE, payload)
        return stats

    recovered = note_success(db)
    if recovered:
        from mira.outbound_webhooks import LLM_RECOVERED

        await _dispatch(LLM_RECOVERED, recovered)

    token = uuid.uuid4().hex
    for entry in live:
        # The pass may have run long: a review that crossed its deadline while
        # earlier ones replayed expires instead of starting.
        if entry.expires_at <= _now():
            await _expire(entry)
            continue
        # Claim first: a second worker on the same database must not start the
        # same review.
        if not claim_deferral(db, entry, token):
            continue
        hook = hooks[entry.platform]
        started = False
        beat = asyncio.ensure_future(_keep_claim(db, entry, token))
        try:
            started = await hook.redispatch(entry)
        except Exception as exc:  # noqa: BLE001 - one PR must not stop the rest
            # Not known to be finished with: keep the row (the platform may
            # have had a hiccup) and try again at the next tick, until it expires.
            logger.warning(
                "Deferred review of %s/%s#%s could not be started: %s",
                entry.owner,
                entry.repo,
                entry.pr_number,
                type(exc).__name__,
            )
            if _parked_again(db, entry):
                # The review failed on the model again and parked itself: the
                # service is down, so the rest would only fail too.
                stats["waiting"] += 1
                break
            release_deferral(db, entry, token)
            stats["waiting"] += 1
            continue
        finally:
            beat.cancel()
        # Each parked review runs once: the row goes now. If the review failed
        # on the model again it parked itself again (epoch changed), the row
        # stays, and the model service is down: stop here.
        remove_deferral(db, entry.id, entry.epoch, token)
        stats["retried" if started else "dropped"] += 1
        if _parked_again(db, entry) or any(e.id == entry.id for e in list_deferrals(db)):
            stats["waiting"] += 1
            break
        if pause:
            await asyncio.sleep(pause)
    return stats


async def run_forever(
    hooks: dict[str, PlatformHooks], *, db: Any = None, sleep: Callable[[float], Any] | None = None
) -> None:
    """The recovery loop. Never raises, and never stops: the setting is read
    again every round, so turning outage handling on later takes effect."""
    pause = sleep or asyncio.sleep
    while True:
        wait = 60.0
        try:
            cfg = load_config().outage
            wait = max(1.0, cfg.probe_interval_minutes * 60)
            if cfg.enabled:
                await pause(wait)
                # The setting may have changed while waiting.
                cfg = load_config().outage
                if not cfg.enabled:
                    continue
                stats = await tick(db or _app_db(), hooks, cfg=cfg, pause=1.0)
                if stats["expired"] or stats["retried"] or stats["probe_failed"]:
                    logger.info("LLM outage worker: %s", stats)
                continue
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM outage worker crashed: %s", type(exc).__name__)
        await pause(wait)


# ── platform hooks ──────────────────────────────────────────────────────


def _expired_notice(entry: Deferral, bot_name: str, hours: float) -> str:
    return (
        "Mira could not review this change: its model service was unavailable "
        f"for more than {hours:g} hours. Comment `@{bot_name} review` to run the review again."
    )


def build_hooks(
    *, app_auth: Any = None, gitlab_auth: Any = None, bot_name: str
) -> dict[str, PlatformHooks]:
    """Hooks for the platforms this server has credentials for."""
    hooks: dict[str, PlatformHooks] = {}
    if app_auth is not None:
        hooks["github"] = _github_hooks(app_auth, bot_name)
    if gitlab_auth is not None:
        hooks["gitlab"] = _gitlab_hooks(gitlab_auth, bot_name)
    return hooks


async def _ignore_marker_names(auth: Any, bot_name: str, body: str) -> list[str]:
    """The handles an ``@<handle> ignore`` marker in ``body`` may name.

    An MR can opt out under the bot's real account name, not only ``bot_name``.
    When that identity cannot be resolved and the text holds an ignore marker
    for some other handle, it may be ours: raise (the row stays and is tried
    again) rather than send the diff to the model.
    """
    import re

    from mira.platforms.mentions import mention_names

    identity = None
    with contextlib.suppress(Exception):
        identity = await auth.get_bot_identity()
    names = mention_names(bot_name, identity)
    if identity is None:
        known = {n.lower() for n in names}
        handles = re.findall(
            r"@([^\s@]+)[ \t]+ignore\b", body if isinstance(body, str) else "", re.IGNORECASE
        )
        if any(h.lower() not in known for h in handles):
            raise RuntimeError("bot identity unknown")
    return names


async def _post_notice(provider: Any, entry: Deferral, bot_name: str) -> None:
    hours = load_config().outage.max_wait_hours
    info = await provider.get_pr_info(entry.pr_url)
    if info.pr_state in {"closed", "merged"}:
        return
    # A newer push has its own review: this notice would be about a past head.
    if info.head_sha and info.head_sha != entry.head_sha:
        return
    await provider.post_comment(info, _expired_notice(entry, bot_name, hours))


def _github_hooks(app_auth: Any, bot_name: str) -> PlatformHooks:
    from mira.providers import create_provider

    def _provider(entry: Deferral) -> Any:
        return create_provider(
            "github", partial(app_auth.get_installation_token, entry.installation_id)
        )

    async def redispatch(entry: Deferral) -> bool:
        from mira.core.review_retry import is_terminal_error

        try:
            return await _redispatch(entry)
        except Exception as exc:  # noqa: BLE001
            if is_terminal_error(exc):
                # A definite refusal (the PR is gone, access was removed), also
                # in the preflight read: a retry gets the same answer.
                logger.warning(
                    "Deferred review ended with a permanent error: %s", type(exc).__name__
                )
                return True
            raise

    async def _redispatch(entry: Deferral) -> bool:
        from mira import review_job_runner as runner
        from mira.platforms.base_branch_policy import repo_policy_json_strict
        from mira.platforms.github.webhook import PR_FAILED, PR_NOT_RUN, handle_pull_request

        provider = _provider(entry)
        ref = await provider.get_open_pr(entry.owner, entry.repo, entry.pr_number)
        # A new push has its own review; a closed PR needs none.
        if ref is None or ref.head_sha != entry.head_sha:
            return False
        # Read strictly: an unreadable policy raises (the row stays) instead
        # of reading as "no filters".
        cfg = load_config(require_dashboard=True)
        repo_policy = repo_policy_json_strict(entry.owner, entry.repo, "github")
        # A parked push review is not replayed once push reviews are off.
        if entry.push_triggered and not cfg.review.review_on_synchronize:
            return False
        names = await _ignore_marker_names(app_auth, bot_name, ref.body or "")
        if runner._policy_reason(
            ref,
            entry.owner,
            entry.repo,
            cfg,
            names,
            bot_name,
            sender=entry.sender,
            repo_policy=repo_policy,
        ):
            return False
        db = _app_db()
        payload = runner.build_payload(
            ref,
            entry.owner,
            entry.repo,
            entry.installation_id,
            runner._visibility(ref, db, entry.owner, entry.repo),
            entry.sender,
        )
        # The replay payload always says "synchronize": the original trigger
        # is passed explicitly.
        if entry.full_diff:
            outcome = await handle_pull_request(
                payload, app_auth, bot_name, full_diff=True, push_triggered=entry.push_triggered
            )
        else:
            outcome = await handle_pull_request(
                payload, app_auth, bot_name, push_triggered=entry.push_triggered
            )
        if outcome == PR_FAILED and not any(
            e.id == entry.id and e.epoch != entry.epoch for e in list_deferrals(_app_db())
        ):
            # The review died before it reached the model (a hosting-API error
            # inside the handler): not parked again, so this row is still the
            # only retry.
            raise RuntimeError("review failed to start")
        if outcome == PR_NOT_RUN:
            # The slot was busy, the retry was dropped or the head moved: no
            # review of this head happened, so the parked one stays.
            raise RuntimeError("review did not run")
        return True

    async def expire(entry: Deferral) -> None:
        await _post_notice(_provider(entry), entry, bot_name)

    return PlatformHooks(redispatch=redispatch, expire=expire)


def _gitlab_hooks(auth: Any, bot_name: str) -> PlatformHooks:
    import re

    from mira.platforms.base_branch_policy import (
        base_branch_is_filtered,
        repo_policy_json_strict,
    )
    from mira.platforms.mentions import author_is_filtered
    from mira.providers import create_provider

    async def _provider() -> Any:
        return create_provider("gitlab", await auth.get_token())

    async def redispatch(entry: Deferral) -> bool:
        from mira.core.review_retry import is_terminal_error

        try:
            return await _redispatch(entry)
        except Exception as exc:  # noqa: BLE001
            if is_terminal_error(exc):
                # A retry would fail the same way (a refusal, a bad credential,
                # also in the preflight reads): the row goes.
                logger.warning(
                    "Deferred review ended with a permanent error: %s", type(exc).__name__
                )
                return True
            raise

    async def _redispatch(entry: Deferral) -> bool:
        from mira.platforms.handlers import PAUSE_LABEL, run_pr_review

        provider = await _provider()
        info = await provider.get_pr_info(entry.pr_url)
        if info.pr_state in {"closed", "merged"}:
            return False
        if not info.head_sha or info.head_sha != entry.head_sha:
            return False
        body = info.description or ""
        names = await _ignore_marker_names(auth, bot_name, body)
        if any(re.search(rf"@{re.escape(n)}[ \t]+ignore\b", body, re.IGNORECASE) for n in names):
            return False
        # A maintainer who paused the MR while it was parked meant it. Labels
        # that cannot be read keep the row (and start nothing).
        if info.labels is None:
            raise RuntimeError("merge request labels unknown")
        if PAUSE_LABEL in info.labels:
            return False
        # Read strictly: an unreadable policy raises (the row stays) instead of
        # reading as "no filters".
        cfg = load_config(require_dashboard=True)
        # A push-triggered review stays gated on push reviews being on.
        if entry.push_triggered and not cfg.review.review_on_synchronize:
            return False
        # The author filters judge the event's sender (stored with the row),
        # as the GitHub replay does; with filters on, an unknown sender is not
        # reviewed.
        filters = (cfg.filter.allowed_authors, cfg.filter.blocked_authors)
        if any(filters) and (not entry.sender or author_is_filtered(entry.sender, *filters)):
            return False
        # The replay is bound to the target that passed the policy below.
        if not info.base_branch:
            raise RuntimeError("merge request target branch unknown")
        if base_branch_is_filtered(
            f"{entry.owner}/{entry.repo}",
            info.base_branch,
            cfg,
            repo_policy_json_strict(entry.owner, entry.repo, "gitlab"),
        ):
            return False
        result = await run_pr_review(
            provider,
            entry.owner,
            entry.repo,
            entry.pr_number,
            entry.pr_url,
            None,
            bot_name,
            platform="gitlab",
            pr_title=entry.pr_title,
            expected_head_sha=entry.head_sha,
            expected_base_branch=info.base_branch,
            full_diff=entry.full_diff,
            # Kept if the replay parks itself again: the next replay re-checks
            # the same actor and push policy.
            sender=entry.sender,
            push_triggered=entry.push_triggered,
        )
        if result is None:
            # Another review holds the PR's slot: not started, try again later.
            raise RuntimeError("review slot busy")
        if getattr(result, "superseded", False) is True:
            # The head or target moved after the checks: not a review of the
            # vetted revision, so the row stays.
            raise RuntimeError("review superseded")
        return True

    async def expire(entry: Deferral) -> None:
        await _post_notice(await _provider(), entry, bot_name)

    return PlatformHooks(redispatch=redispatch, expire=expire)
