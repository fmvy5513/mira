"""Restart recovery and the periodic catch-up sweep for review jobs.

Two jobs, both for GitHub App installations:

* :func:`recover_interrupted_jobs` runs once at startup. Reviews the previous
  process left ``queued``/``running`` are resumed when they are recent, the PR
  is still open and its head SHA is unchanged. Every interrupted job's
  still-``in_progress`` Mira check run is closed first, so a review that will
  not be resumed does not leave a check spinning for ever.
* :func:`run_forever` sweeps installed repositories every few minutes for open
  PRs whose current head has no review (a missed webhook, a failed review) and
  enqueues them, applying the same filters as the webhook path.

The sweep assumes a single Mira instance; see ``JobsConfig``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from collections.abc import Awaitable, Callable
from functools import partial
from typing import Any

from mira import review_jobs
from mira.config import JobsConfig, MiraConfig, load_config
from mira.models import OpenPRRef, PRInfo
from mira.platforms.base_branch_policy import (
    base_branch_is_filtered,
    base_branch_is_filtered_for_repo,
    repo_policy_json_strict,
)
from mira.platforms.handlers import PAUSE_LABEL
from mira.platforms.mentions import author_is_filtered, mention_names
from mira.providers import create_provider
from mira.review_job_deferrals import record_failed_cleanup

logger = logging.getLogger(__name__)

INTERRUPTED_TITLE = "Review interrupted"

PayloadHandler = Callable[..., Awaitable[None]]


def _db() -> Any:
    from mira.platforms.index_handlers import _get_app_db

    return _get_app_db()


def _provider(app_auth: Any, installation_id: int) -> Any:
    provider = create_provider("github", partial(app_auth.get_installation_token, installation_id))
    provider.app_id_supplier = getattr(app_auth, "get_app_id", None)
    return provider


def build_payload(
    ref: OpenPRRef,
    owner: str,
    repo: str,
    installation_id: int,
    private: bool,
    sender: str = "",
) -> dict[str, Any]:
    """A ``pull_request``-shaped payload for :func:`handle_pull_request`.

    ``sender`` is the original event's sender, which a retry re-checks
    against the author filters. An unknown sender stays empty: substituting
    the PR author would let an allowlisted author authorize a retry.
    """
    return {
        "action": "synchronize",
        "installation": {"id": installation_id},
        "sender": {"login": sender},
        "pull_request": {
            "number": ref.number,
            "title": ref.title,
            "body": ref.body,
            "draft": ref.draft,
            "state": "open",
            "html_url": ref.url,
            # No "user": the contribution analytics need the real creation
            # date, which a recovered/swept PR payload does not carry.
            "head": {"sha": ref.head_sha, "ref": ref.head_ref},
            "base": {"ref": ref.base_ref},
            "labels": [{"name": n} for n in ref.labels],
        },
        "repository": {"owner": {"login": owner}, "name": repo, "private": private},
    }


async def _default_handler() -> PayloadHandler:
    from mira.platforms.github.webhook import handle_pull_request

    return handle_pull_request


async def close_stale_check_runs(provider: Any, job: review_jobs.ReviewJob, bot_name: str) -> int:
    """Close this commit's lingering ``in_progress`` Mira check runs as cancelled.

    ``cancelled``, not ``neutral``: a review that never finished must not read
    as a passing check.
    """
    return (await _close_checks(provider, job, bot_name, time.time()))[0]


async def _close_checks(
    provider: Any,
    job: review_jobs.ReviewJob,
    bot_name: str,
    started_before: float,
    own: frozenset[int] = frozenset(),
) -> tuple[int, bool]:
    """Cancel the job's checks started before ``started_before`` (a later one
    belongs to a live review of the same head), and the runs in ``own``
    (interrupted attempts' recorded checks) whenever they started.

    ``(closed, complete)``: ``complete`` is False when a check could not be
    listed or closed, so it may still be in progress."""
    try:
        # One read decides both sets: a check from before the cutoff's second
        # is stale; one from its own second may be a live review's, so it is
        # left alone and the cleanup stays open for a later startup.
        runs, whole = await provider.list_check_run_starts(job.owner, job.repo, job.head_sha)
        # A run an interrupted attempt recorded is its own, whenever it
        # started (the outgoing worker may open it during a deploy's grace).
        run_ids = [rid for rid, start in runs if rid in own or start + 1 <= started_before]
        # A run whose start GitHub does not give is not cancelled, but not
        # forgotten either: it may be the dead process's.
        ambiguous = any(
            rid not in own and (start <= started_before < start + 1 or start == float("inf"))
            for rid, start in runs
        )
    except Exception as exc:  # noqa: BLE001 - best effort
        logger.warning(
            "Could not list check runs for %s/%s#%s: %s",
            job.owner,
            job.repo,
            job.pr_number,
            review_jobs.error_code(exc),
        )
        return 0, False
    pr_info = PRInfo(
        title=job.pr_title,
        description="",
        base_branch="",
        head_branch="",
        url=f"https://github.com/{job.owner}/{job.repo}/pull/{job.pr_number}",
        number=job.pr_number,
        owner=job.owner,
        repo=job.repo,
        head_sha=job.head_sha,
    )
    closed = 0
    complete = whole and not ambiguous
    for run_id in run_ids:
        try:
            # Read it again just before the write: GitHub has no conditional
            # update, so this narrows (it cannot close) the window in which a
            # result that arrived meanwhile would be overwritten.
            if not await provider.check_run_in_progress(job.owner, job.repo, run_id):
                continue
            await provider.finish_check_run(
                pr_info,
                run_id,
                "cancelled",
                title=INTERRUPTED_TITLE,
                summary=(
                    "The review was interrupted by a restart. "
                    f"Comment `@{bot_name} review` to run it again."
                ),
            )
            closed += 1
        except Exception as exc:  # noqa: BLE001
            complete = False
            logger.warning("Could not close check run %s: %s", run_id, review_jobs.error_code(exc))
    return closed, complete


def _private_flag(db: Any, owner: str, repo: str) -> bool:
    try:
        rec = db.get_repo(owner, repo, platform="github")
    except Exception:  # noqa: BLE001
        return True
    # Unknown visibility is treated as private (the blast-radius filter's rule).
    return True if rec is None or rec.private is None else bool(rec.private)


def _visibility(ref: OpenPRRef, db: Any, owner: str, repo: str) -> bool:
    """The PR's own repository visibility; the stored record only when the
    PR did not say."""
    if ref.private is not None:
        return bool(ref.private)
    return _private_flag(db, owner, repo)


async def recover_interrupted_jobs(
    app_auth: Any,
    bot_name: str,
    *,
    cfg: JobsConfig | None = None,
    db: Any = None,
    handler: PayloadHandler | None = None,
    cutoff: float | None = None,
    defer_resume: bool = False,
    only_ids: dict[int, float] | None = None,
) -> dict[str, int]:
    """Resume or close the jobs a previous process left unfinished.

    ``only_ids`` (:func:`review_jobs.list_deferred`): act only on these
    deferred rows, each only while still queued, deferred and at the listed
    version; their own recorded checks are the only ones cancelled. The
    closed-check retry and owed closes are left to the regular passes.

    ``defer_resume`` (the admin's policy cannot be read): checks are cleaned
    up but no job is resumed or closed; they are counted as ``deferred`` for
    a later call with the same ``cutoff`` (the first call's start time, so
    rows a live webhook queued since are not taken for interrupted ones).

    Recovery only acts on rows nothing touched since startup: a live webhook
    that reused, claimed or took over a row owns it (``review_jobs.requeue``,
    ``review_jobs.close_if_left``). Only checks started before this process
    are cancelled: a later one belongs to a live review of the same head. A
    check that could not be cancelled is remembered on the row
    (``check_open_before``), so a later startup retries it while the sweep is
    free to retry the head.
    """
    cfg = cfg or load_config().jobs
    db = db or _db()
    stats = {"resumed": 0, "abandoned": 0, "checks_closed": 0, "deferred": 0}
    started = cutoff if cutoff is not None else time.time()
    # Targeted: no time-based cleanup (later checks may be a live claim's).
    checks_before = 0.0 if only_ids is not None else min(started, review_jobs.PROCESS_STARTED)
    if only_ids is not None:
        pass  # targeted: the regular passes retry checks and settle owed closes
    elif defer_resume:
        await _retry_open_checks(app_auth, bot_name, db, stats)
        # No job is closed during a policy outage, these included.
        if _owed_closes:
            stats["incomplete"] = 1
    else:
        await _retry_open_checks(app_auth, bot_name, db, stats)
        _settle_owed_closes(db, stats)
    try:
        # Only rows still left: one a live webhook claimed since (a later
        # pass with the same cutoff) is its handler's, check included.
        jobs = [
            j
            for j in review_jobs.list_active(db)
            if j.created_at <= started
            and review_jobs.is_left(j, started)
            and (only_ids is None or review_jobs.is_deferred_as_listed(j, only_ids))
        ]
        wait = review_jobs.PROCESS_STARTED + review_jobs.TAKEOVER_GRACE_SECONDS - time.time()
        if wait > 0 and any(j.status == review_jobs.RUNNING for j in jobs):
            # During a deploy the previous container may still be finishing
            # these reviews: wait as a redelivery would (claim_job).
            await asyncio.sleep(wait)
            jobs = [
                j
                for j in review_jobs.list_active(db)
                if j.created_at <= started
                and review_jobs.is_left(j, started)
                and (only_ids is None or review_jobs.is_deferred_as_listed(j, only_ids))
            ]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not list interrupted review jobs: %s", review_jobs.error_code(exc))
        stats["incomplete"] = 1  # not "nothing to do": a later pass retries
        return stats

    # Close every interrupted job's lingering checks first.
    providers: dict[int, Any] = {}
    check_done: dict[tuple[str, str, str], bool] = {}
    # Every left row's recorded checks, per commit (PRs may share a head).
    own_runs: dict[tuple[str, str, str], set[int]] = {}
    for job in jobs:
        ids = own_runs.setdefault((job.owner, job.repo, job.head_sha), set())
        ids |= review_jobs.open_check_ids(job)
        if job.check_run_id:
            ids.add(int(job.check_run_id))
    for job in jobs:
        key = (job.owner, job.repo, job.head_sha)
        if key in check_done:
            continue
        try:
            providers[job.id] = _provider(app_auth, job.installation_id)
            closed, complete = await _close_checks(
                providers[job.id], job, bot_name, checks_before, frozenset(own_runs[key])
            )
            stats["checks_closed"] += closed
        except Exception as exc:  # noqa: BLE001
            complete = False
            logger.warning(
                "Could not close checks of job %s: %s", job.id, review_jobs.error_code(exc)
            )
        check_done[key] = complete
        if not complete and only_ids is not None:
            # Record it now, by exact id: a redelivery may claim the row first.
            same = [j for j in jobs if (j.owner, j.repo, j.head_sha) == key]
            if not record_failed_cleanup(db, same):
                stats["incomplete"] = 1

    def pending_checks(job: review_jobs.ReviewJob) -> float:
        key = (job.owner, job.repo, job.head_sha)
        if check_done.get(key, False):
            return 0.0
        if only_ids is None:
            return checks_before
        # Targeted: kept by exact id only (never a live claim's check by time).
        return review_jobs.ID_ONLY_CLEANUP if own_runs.get(key) else 0.0

    def close(
        job: review_jobs.ReviewJob,
        status: str,
        code: str = "",
        left_before: float = started,
        seen: float | None | bool = True,
    ) -> bool:
        """Close ``job`` if still as recovery read it (``seen=True``: the
        snapshot's version; a number: that version; None: any left row).
        True if it closed the row."""
        version = job.updated_at if seen is True else seen
        try:
            done = review_jobs.close_if_left(
                db,
                job.id,
                status,
                code,
                left_before,
                check_open_before=pending_checks(job),
                seen_updated_at=version,
            )
        except Exception as exc:  # noqa: BLE001
            # The row is still active and would block the sweep: a later
            # recovery pass must try again. A row this pass requeued is newer
            # than the cutoff, so it is remembered by the version it holds.
            logger.warning("Could not close job %s: %s", job.id, review_jobs.error_code(exc))
            stats["incomplete"] = 1
            if seen is not True and seen is not None and left_before > started:
                _owed_closes[job.id] = seen
            return False
        if done and status == review_jobs.ABANDONED:
            stats["abandoned"] += 1
        return bool(done)

    if defer_resume:
        # Neither resumed nor abandoned during a policy outage: an abandoned
        # retarget review may be one the sweep cannot redo.
        stats["deferred"] = len(jobs)
        return stats

    # The resume switch and the age limit are judged per job below, on the
    # policy as it is when that job's turn comes, never on the startup copy.

    handler = handler or await _default_handler()
    try:
        names = mention_names(bot_name, await app_auth.get_bot_identity())
    except Exception:  # noqa: BLE001
        names = [bot_name]

    def retire(job: review_jobs.ReviewJob, status: str, code: str = "") -> None:
        """Close ``job`` as listed. A row changed since that is still left
        (nobody claimed it) is for a later pass, which lists it afresh."""
        if close(job, status, code):
            return
        try:
            now = review_jobs.get_job(db, job.id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not reread job %s: %s", job.id, review_jobs.error_code(exc))
            stats["incomplete"] = 1
            return
        if now is not None and review_jobs.is_left(now, started):
            stats["incomplete"] = 1

    def retired_without_lookup(job: review_jobs.ReviewJob) -> bool | None:
        """Close a job the current policy will not resume, before any GitHub
        call. True: closed or no longer ours; None: the job database or the
        policy could not be read, so the job is left for a later pass."""
        try:
            current = review_jobs.get_job(db, job.id)
            if current is None or not review_jobs.is_left(current, started):
                return True
            if only_ids is not None and not review_jobs.is_deferred_as_listed(current, only_ids):
                return True  # claimed or changed since: not this pass's
            reviewed = _already_reviewed(current, db)
            policy = load_config(require_dashboard=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Preflight read failed, job %s deferred: %s", job.id, review_jobs.error_code(exc)
            )
            return None
        # Closed against the version recovery listed (``job``): a row a
        # webhook touched while the checks were being cleaned up is left alone.
        if reviewed:
            retire(job, review_jobs.DONE)
            return True
        if not policy.jobs.resume_on_startup and only_ids is None:
            # Not resumed, but not left "active" either: that would block the
            # sweep from ever retrying this head.
            retire(job, review_jobs.ABANDONED, "RESUME_OFF")
            return True
        if time.time() - current.created_at > policy.jobs.resume_max_age_hours * 3600:
            retire(job, review_jobs.ABANDONED, "NOT_RESUMED_STALE")
            return True
        return False

    # Every decision is taken per job, on the row and the policy as they are
    # when its turn comes; a failed read defers the job, never retires it.
    for job in jobs:
        handed_over = False
        requeued_at = 0.0
        requeued_seen: float | None = None
        try:
            retired = retired_without_lookup(job)
            if retired is None:
                stats["deferred"] += 1
                continue
            if retired:
                continue
            # Read the PR and the policy now, not before the earlier resumed
            # reviews ran: a pause label, an ignore marker or a push may have
            # arrived while they did. A failed lookup defers the job: only a
            # lookup that answered may retire it.
            try:
                provider = providers.get(job.id) or _provider(app_auth, job.installation_id)
                ref = await provider.get_open_pr(job.owner, job.repo, job.pr_number)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "PR lookup failed, job %s deferred: %s", job.id, review_jobs.error_code(exc)
                )
                stats["deferred"] += 1
                continue
            deferred_row = only_ids is not None or job.error_code == review_jobs.DEFERRED_CODE
            if deferred_row and ref is not None and ref.private is None:
                # A deferred job is never rerun on cached visibility (any pass).
                stats["deferred"] += 1
                continue
            # The row and the admin's filters as they are now: a webhook may
            # have taken it over meanwhile. Unreadable: the job is left as it
            # is for a later recovery pass, neither resumed nor abandoned.
            try:
                current = review_jobs.get_job(db, job.id)
                if current is None or not review_jobs.is_left(current, started):
                    continue  # a live event's handler owns it
                if only_ids is not None and not review_jobs.is_deferred_as_listed(
                    current, only_ids
                ):
                    continue
                policy = load_config(require_dashboard=True)
                # The per-repo branch policy too: unreadable is not "none".
                repo_policy = repo_policy_json_strict(job.owner, job.repo, "github")
                reviewed = _already_reviewed(current, db)
                # With synchronize reviews off a push review is not resumed,
                # and the sweep may only review a head an event accepted (the
                # sweep's own rule, _skip_reason). A retarget is never a push.
                sync_off = False
                if not policy.review.review_on_synchronize:
                    if current.source == review_jobs.SWEEP_SOURCE:
                        sync_off = not review_jobs.has_accepted_job_for_head(
                            db, current.owner, current.repo, current.pr_number, current.head_sha
                        )
                    elif current.source != review_jobs.RETARGET_SOURCE:
                        sync_off = bool(current.push_triggered)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Read failed, job %s deferred: %s", job.id, review_jobs.error_code(exc)
                )
                stats["deferred"] += 1
                continue
            # It may have aged past the limit (the limit as it is now) while
            # earlier resumed reviews ran; a finished review still wins.
            # Retirements are bound to the row this decision read; one that
            # finds it changed but still unclaimed keeps recovery pending.
            if reviewed:
                retire(current, review_jobs.DONE)
                continue
            if not policy.jobs.resume_on_startup and only_ids is None:
                retire(current, review_jobs.ABANDONED, "RESUME_OFF")
                continue
            if sync_off:
                retire(current, review_jobs.ABANDONED, "NOT_RESUMED_SYNCHRONIZE_OFF")
                continue
            if time.time() - current.created_at > policy.jobs.resume_max_age_hours * 3600:
                retire(current, review_jobs.ABANDONED, "NOT_RESUMED_STALE")
                continue
            outcome = _resume_outcome(
                current, ref, policy, names, bot_name, repo_policy=repo_policy
            )
            seen = current.updated_at
            if outcome or ref is None:
                retire(current, review_jobs.ABANDONED, outcome or "NOT_RESUMED_PR_CHANGED")
                continue
            # Resuming closes the row through the handler, which knows nothing
            # of an old check still open: the requeue remembers it for a later
            # startup, in the same guarded write (a lost race records nothing).
            version = review_jobs.requeue(
                db,
                job.id,
                "resume",
                left_before=started,
                seen_updated_at=seen,
                check_open_before=pending_checks(current),
            )
            if not version:
                # Lost the version check: a handler that claimed the row owns
                # it; one still left (touched, not claimed) is for a later pass.
                # The old check this pass could not cancel stays recorded, by
                # the id this decision read (never the winner's).
                try:
                    review_jobs.remember_open_check(
                        db, job.id, pending_checks(current), current.check_run_id
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Could not record open check of job %s: %s",
                        job.id,
                        review_jobs.error_code(exc),
                    )
                    stats["incomplete"] = 1
                try:
                    now_row = review_jobs.get_job(db, job.id)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Could not reread job %s: %s", job.id, review_jobs.error_code(exc)
                    )
                    stats["incomplete"] = 1
                    continue
                if now_row is not None and review_jobs.is_left(now_row, started):
                    stats["incomplete"] = 1
                continue
            # The version requeue wrote, not a later read: a webhook may take
            # the row right after, and must not be closed by this handler.
            requeued_at = requeued_seen = version
            requeued = review_jobs.get_job(db, job.id) or current
            retarget = requeued.source == review_jobs.RETARGET_SOURCE
            payload = build_payload(
                ref,
                job.owner,
                job.repo,
                job.installation_id,
                _visibility(ref, db, job.owner, job.repo),
                sender=requeued.sender,
            )
            logger.info("Resuming interrupted review %s/%s#%s", job.owner, job.repo, job.pr_number)
            handed_over = True
            # The payload's action is synthetic ("synchronize"): pass the
            # trigger the row stored (a retarget is never a push; rows from
            # before the column read as a push).
            push = bool(requeued.push_triggered) and not retarget
            if retarget:
                await handler(
                    payload, app_auth, bot_name, full_diff=True, job_id=job.id, push_triggered=push
                )
            else:
                await handler(payload, app_auth, bot_name, job_id=job.id, push_triggered=push)
            stats["resumed"] += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Resume of review job %s failed: %s", job.id, review_jobs.error_code(exc)
            )
            if not handed_over:
                # Left active, the row would block the sweep for this head.
                # After the requeue the row is ours: close it as of now.
                close(
                    job,
                    review_jobs.ABANDONED,
                    "RECOVERY_ERROR",
                    left_before=requeued_at or started,
                    # Before the requeue: the snapshot recovery decided on.
                    # After it: the version requeue wrote.
                    seen=requeued_seen if requeued_at else True,
                )
    logger.info("Review job recovery: %s", stats)
    return stats


# Rows recovery requeued, then failed to close (job id -> the version the
# requeue wrote). A later pass cannot take them for interrupted ones (they are
# newer than its cutoff), so they are closed from here, by that version.
_owed_closes: dict[int, float] = {}


def _settle_owed_closes(db: Any, stats: dict[str, int]) -> None:
    for job_id, version in list(_owed_closes.items()):
        try:
            if review_jobs.close_if_left(
                db,
                job_id,
                review_jobs.ABANDONED,
                "RECOVERY_ERROR",
                version,
                seen_updated_at=version,
            ):
                stats["abandoned"] = stats.get("abandoned", 0) + 1
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not close job %s: %s", job_id, review_jobs.error_code(exc))
            stats["incomplete"] = 1
            continue
        # Closed, or changed since (a webhook took it): either way not ours.
        del _owed_closes[job_id]


# After this long, an in-progress check from a cutoff's own second is stale.
_AMBIGUOUS_CHECK_SECONDS = 6 * 3600


async def _retry_open_checks(app_auth: Any, bot_name: str, db: Any, stats: dict[str, int]) -> None:
    """Retry cancelling the checks of jobs closed while GitHub was unreachable."""
    try:
        jobs = review_jobs.list_open_checks(db)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not list open checks: %s", review_jobs.error_code(exc))
        return
    for job in jobs:
        try:
            # Only the checks the dead process left; a fresh review of the
            # same head may have its own in progress. Long after the cutoff, a
            # check from its own second can no longer be a live review's.
            cutoff = job.check_open_before
            if time.time() - cutoff > _AMBIGUOUS_CHECK_SECONDS:
                cutoff += 1
            closed, complete = await _close_checks(
                _provider(app_auth, job.installation_id),
                job,
                bot_name,
                cutoff,
                frozenset(review_jobs.open_check_ids(job)),
            )
            stats["checks_closed"] += closed
            if complete:
                review_jobs.mark_check_open(db, job.id, 0.0)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Could not close checks of job %s: %s", job.id, review_jobs.error_code(exc)
            )


def _already_reviewed(job: review_jobs.ReviewJob, db: Any) -> bool:
    # A retarget review is due although this head was already reviewed
    # against the old base.
    if job.source == review_jobs.RETARGET_SOURCE:
        return False
    return bool(db.get_last_reviewed_sha(job.owner, job.repo, job.pr_number) == job.head_sha)


# _policy_reason's marker for "look the per-repo policy up leniently".
_LENIENT = object()


def _resume_outcome(
    job: review_jobs.ReviewJob,
    ref: OpenPRRef | None,
    cfg: MiraConfig,
    names: list[str],
    bot_name: str,
    *,
    repo_policy: Any = _LENIENT,
) -> str | None:
    """``None`` to resume the job, or a ``NOT_RESUMED_*`` code. Whether the
    head was already reviewed is the caller's (guarded) read. ``repo_policy``:
    the per-repo branch policy the caller read strictly."""
    if ref is None or ref.head_sha != job.head_sha:
        return "NOT_RESUMED_PR_CHANGED"
    # The policy may have changed since the job was accepted (pause label,
    # ignore marker, filters): re-apply it to the original sender.
    policy = _policy_reason(
        ref,
        job.owner,
        job.repo,
        cfg,
        names,
        bot_name,
        sender=job.sender,
        repo_policy=repo_policy,
    )
    if policy:
        return "NOT_RESUMED_" + policy.upper().replace("-", "_")
    return None


def with_suppress(fn: Callable[..., Any], *args: Any) -> None:
    try:
        fn(*args)
    except Exception as exc:  # noqa: BLE001
        logger.debug("suppressed: %s", review_jobs.error_code(exc))


# ── periodic sweep ─────────────────────────────────────────────────────


def _policy_reason(
    ref: OpenPRRef,
    owner: str,
    repo: str,
    cfg: MiraConfig,
    names: list[str],
    bot_name: str,
    *,
    sender: str = "",
    repo_policy: Any = _LENIENT,
) -> str | None:
    """The automatic-review policy applied to an open PR, or ``None``.

    ``repo_policy``: the per-repo branch policy column, read strictly by the
    caller; left out, it is looked up leniently (the sweep's rule).

    ``sender``: the webhook filters authors on the event's *sender* (the
    pusher), not the PR author. Recovery passes the sender it stored; a
    listed PR carries none, so with author filters set an unknown sender is
    skipped rather than guessed.
    """
    if not ref.head_sha:
        return "no-head"
    if ref.author == f"{bot_name}[bot]":
        return "self-authored"
    if not ref.labels_known:
        return "labels-unknown"
    if PAUSE_LABEL in ref.labels:
        return "paused"
    if cfg.filter.allowed_authors or cfg.filter.blocked_authors:
        if not sender:
            return "sender-unknown"
        if author_is_filtered(sender, cfg.filter.allowed_authors, cfg.filter.blocked_authors):
            return "author-filtered"
    if (
        base_branch_is_filtered_for_repo(owner, repo, ref.base_ref, cfg, platform="github")
        if repo_policy is _LENIENT
        else base_branch_is_filtered(f"{owner}/{repo}", ref.base_ref, cfg, repo_policy)
    ):
        return "branch-filtered"
    if any(re.search(rf"@{re.escape(n)}[ \t]+ignore\b", ref.body or "", re.I) for n in names):
        return "ignored"
    return None


def _skip_reason(
    ref: OpenPRRef,
    owner: str,
    repo: str,
    cfg: MiraConfig,
    names: list[str],
    bot_name: str,
    db: Any,
) -> str | None:
    """Why the sweep must not review this PR now, or ``None`` to review."""
    policy = _policy_reason(ref, owner, repo, cfg, names, bot_name)
    if policy:
        return policy
    last = db.get_last_reviewed_sha(owner, repo, ref.number)
    if last == ref.head_sha or review_jobs.has_done_job(db, owner, repo, ref.number, ref.head_sha):
        return "already-reviewed"
    # With synchronize reviews off only the head the PR was opened with is
    # reviewed automatically. A missing history proves nothing (a missed
    # "opened" delivery looks like an ignored push), so the sweep needs a
    # review an event accepted for this very head.
    if not cfg.review.review_on_synchronize and not review_jobs.has_accepted_job_for_head(
        db, owner, repo, ref.number, ref.head_sha
    ):
        return "synchronize-off"
    if review_jobs.has_active_job(db, owner, repo, ref.number, ref.head_sha):
        return "job-active"
    # Parked after a model outage: the recovery worker re-runs it once the
    # model answers; sweeping it now would only fail again.
    from mira import llm_outage

    # (Only while the recovery worker runs: with outage handling off, nobody
    # would ever replay the parked row.)
    if cfg.outage.enabled and llm_outage.has_deferral(
        db, "github", owner, repo, ref.number, ref.head_sha
    ):
        return "model-outage"
    if (
        review_jobs.failed_attempts(db, owner, repo, ref.number, ref.head_sha)
        >= cfg.jobs.sweep_max_failures
    ):
        return "too-many-failures"
    return None


async def sweep_once(
    app_auth: Any,
    bot_name: str,
    *,
    cfg: MiraConfig | None = None,
    db: Any = None,
    handler: PayloadHandler | None = None,
    pause: float = 0.2,
) -> dict[str, int]:
    """One pass over the installed repos; returns counters."""
    cfg = cfg or load_config()
    jobs_cfg = cfg.jobs
    db = db or _db()
    stats = {"repos": 0, "enqueued": 0, "skipped": 0, "errors": 0}
    handler = handler or await _default_handler()
    try:
        names = mention_names(bot_name, await app_auth.get_bot_identity())
        repos = [r for r in db.list_repos() if r.platform == "github" and r.installation_id]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Sweep setup failed: %s", review_jobs.error_code(exc))
        stats["errors"] += 1
        return stats

    cutoff = time.time() - jobs_cfg.sweep_max_age_hours * 3600
    consecutive_errors = 0
    for rec in repos:
        if stats["enqueued"] >= jobs_cfg.sweep_max_prs or consecutive_errors >= 3:
            break
        stats["repos"] += 1
        try:
            provider = _provider(app_auth, rec.installation_id)
            refs = await provider.list_open_prs(
                rec.owner, rec.repo, limit=jobs_cfg.sweep_prs_per_repo
            )
            consecutive_errors = 0
        except Exception as exc:  # noqa: BLE001 - rate limit, removed repo, ...
            stats["errors"] += 1
            consecutive_errors += 1
            logger.warning(
                "Sweep could not list PRs of %s/%s: %s",
                rec.owner,
                rec.repo,
                review_jobs.error_code(exc),
            )
            continue
        for ref in refs:
            if stats["enqueued"] >= jobs_cfg.sweep_max_prs:
                break
            if ref.updated_at and ref.updated_at < cutoff:
                break  # sorted by update time, newest first: the rest are older
            reason = _skip_reason(ref, rec.owner, rec.repo, cfg, names, bot_name, db)
            if reason:
                stats["skipped"] += 1
                continue
            # A head no event accepted is reviewable only while synchronize
            # reviews are on: its retries and outage replay re-check that.
            push = not review_jobs.has_accepted_job_for_head(
                db, rec.owner, rec.repo, ref.number, ref.head_sha
            )
            job_id = review_jobs.record_job(
                db,
                owner=rec.owner,
                repo=rec.repo,
                pr_number=ref.number,
                head_sha=ref.head_sha,
                installation_id=rec.installation_id,
                pr_title=ref.title,
                source=review_jobs.SWEEP_SOURCE,
                push_triggered=push,
            )
            if job_id is None:
                continue
            stats["enqueued"] += 1
            logger.info("Sweep enqueued review of %s/%s#%s", rec.owner, rec.repo, ref.number)
            try:
                await handler(
                    build_payload(
                        ref,
                        rec.owner,
                        rec.repo,
                        rec.installation_id,
                        _visibility(ref, db, rec.owner, rec.repo),
                    ),
                    app_auth,
                    bot_name,
                    job_id=job_id,
                    push_triggered=push,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Sweep review failed: %s", review_jobs.error_code(exc))
        await asyncio.sleep(pause)
    if stats["enqueued"] or stats["errors"]:
        logger.info("Review sweep: %s", stats)
    review_jobs.purge_old(db, 30 * 86400)
    return stats


def _strict_config() -> MiraConfig | None:
    """The admin's policy as it is now, or None when it cannot be read."""
    try:
        return load_config(require_dashboard=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Policy unreadable, sweep skipped: %s", review_jobs.error_code(exc))
        return None


def _fallback_config() -> MiraConfig:
    """Some config to run on: the lenient read, the deployment's own, or defaults."""
    for read in (load_config, lambda: load_config(use_dashboard=False)):
        try:
            return read()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Config read failed: %s", review_jobs.error_code(exc))
    return MiraConfig()


async def _recover_safely(
    app_auth: Any, bot_name: str, cfg: MiraConfig, cutoff: float, defer: bool
) -> bool:
    """Run recovery; True while jobs are left for a later pass."""
    try:
        stats = await recover_interrupted_jobs(
            app_auth, bot_name, cfg=cfg.jobs, cutoff=cutoff, defer_resume=defer
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        # A crash (the job database unreachable, say) is retried, not taken
        # for "nothing left to recover".
        logger.warning("Review job recovery crashed: %s", review_jobs.error_code(exc))
        return True
    return bool(stats.get("deferred") or stats.get("incomplete"))


def _reload_config(previous: MiraConfig) -> MiraConfig:
    """The current config, or ``previous`` when it cannot be read now."""
    try:
        return load_config()
    except Exception as exc:  # noqa: BLE001 - keep running on the last good one
        logger.warning("Config reload failed: %s", review_jobs.error_code(exc))
        return previous


async def _retry_open_checks_safely(app_auth: Any, bot_name: str) -> None:
    try:
        await _retry_open_checks(app_auth, bot_name, _db(), {"checks_closed": 0})
    except Exception as exc:  # noqa: BLE001
        logger.warning("Open check retry crashed: %s", review_jobs.error_code(exc))


async def run_forever(app_auth: Any, bot_name: str) -> None:
    """Startup recovery, then the sweep loop. Never raises."""
    cutoff = time.time()
    defer = False
    try:
        cfg = load_config(require_dashboard=True)
    except Exception as exc:  # noqa: BLE001
        # Without the admin's policy no job is resumed or abandoned (checks
        # are still cleaned up); recovery finishes once it can be read.
        logger.warning("Policy unreadable, recovery deferred: %s", review_jobs.error_code(exc))
        defer = True
        cfg = _fallback_config()
    pending = await _recover_safely(app_auth, bot_name, cfg, cutoff, defer)
    retry_task: asyncio.Task[None] | None = None
    try:
        while True:
            cfg = _reload_config(cfg)
            await asyncio.sleep(cfg.jobs.sweep_interval_minutes * 60)
            # Rows whose claim and close both failed: closed once the job
            # database answers, so they stop blocking the sweep.
            review_jobs.retry_unclaimed_closes()
            review_jobs.retry_deferrals()
            # Checks a failed cleanup left open are retried while running,
            # not only at the next restart. In the background: a slow backlog
            # must not delay the sweep; one retry pass at a time.
            # While recovery is pending it runs this same cleanup itself.
            if not pending and (retry_task is None or retry_task.done()):
                retry_task = asyncio.create_task(_retry_open_checks_safely(app_auth, bot_name))
            # The sweep runs only on a policy read now, dashboard included: the
            # last good one may say "enabled" after an admin turned it off, a
            # config without the admin's review and filter settings is not the
            # policy, and one the handler cannot load only spends attempts.
            policy = _strict_config()
            if pending:
                # Every tick while work is left, so a check cleanup that failed
                # is retried even while the policy stays unreadable; jobs are
                # only resumed or closed once it can be read.
                pending = await _recover_safely(
                    app_auth, bot_name, policy or cfg, cutoff, policy is None
                )
                if policy is not None:
                    # Recovery may have run long reviews: the sweep decides on
                    # the policy as it is after them.
                    policy = _strict_config()
            if policy is None:
                continue
            cfg = policy
            if not pending:
                # Closes a targeted pass owed: startup recovery no longer
                # runs to settle them.
                with contextlib.suppress(Exception):
                    _settle_owed_closes(_db(), {})
            # Jobs a live handler put back while the policy was unreadable.
            ran_deferred = False
            try:
                deferred = review_jobs.list_deferred(_db())
                if deferred:
                    ran_deferred = True
                    await recover_interrupted_jobs(
                        app_auth,
                        bot_name,
                        cfg=cfg.jobs,
                        cutoff=time.time(),
                        only_ids=deferred,
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("Deferred job retry failed: %s", review_jobs.error_code(exc))
            if ran_deferred:
                # Those reviews may have run long: the sweep decides on the
                # policy as it is after them.
                policy = _strict_config()
                if policy is None:
                    continue
                cfg = policy
            if not cfg.jobs.sweep_enabled:
                continue
            try:
                await sweep_once(app_auth, bot_name, cfg=cfg)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("Review sweep crashed: %s", review_jobs.error_code(exc))
    finally:
        # The runner stopping stops its cleanup too.
        if retry_task is not None and not retry_task.done():
            retry_task.cancel()
            # Wait for it: nothing may touch GitHub or the job rows once the
            # runner has stopped.
            with contextlib.suppress(asyncio.CancelledError):
                await retry_task
