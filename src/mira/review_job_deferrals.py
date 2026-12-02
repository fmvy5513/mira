"""Deferring a review job: putting it back in the queue unreviewed when the
admin's policy could not be read, and retrying the writes that failed.

Reached through :mod:`mira.review_jobs` (``defer_job``, ``retry_deferrals``).
"""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

_DEFER_WHERE = {
    "owned": "status='running' AND started_at=?",
    "unclaimed": "status='queued' AND updated_at<=?",
}
# Deferrals whose write failed: (job id, guard kind, guard value). Retried
# by retry_deferrals until written or the guard proves ownership lost.
_defer_retries: set[tuple[int, str, float]] = set()


def _write_defer(db: Any, job_id: int, kind: str, guard: float) -> bool:
    from mira import review_jobs as _jobs  # imported late: it re-exports this module

    return bool(
        _jobs._update(
            db,
            "UPDATE review_jobs SET status=?, error_code=?, updated_at=? "
            f"WHERE id=? AND {_DEFER_WHERE[kind]}",
            (_jobs.QUEUED, _jobs.DEFERRED_CODE, time.time(), job_id, guard),
        )
    )


def defer_job(job_id: int | None, *, unclaimed_since: float | None = None) -> bool:
    """Put this handler's job back in the queue unreviewed, its source kept,
    for the live runner to retry. Owned: only the running attempt this
    handler claimed. ``unclaimed_since``: the claim failed; only a row still
    queued as it was then. False: not written now (ownership lost, or the
    write failed and is retried by :func:`retry_deferrals`)."""
    from mira import review_jobs as _jobs

    if job_id is None:
        return False
    if unclaimed_since is not None:
        kind, guard = "unclaimed", unclaimed_since
    else:
        claimed_at = _jobs._claim_started.get()
        if claimed_at is None:
            return False
        kind, guard = "owned", claimed_at
    try:
        from mira.platforms.index_handlers import _get_app_db

        return _write_defer(_get_app_db(), job_id, kind, guard)
    except Exception as err:  # noqa: BLE001
        logger.warning("review job defer failed: %s", _jobs.error_code(err))
        _defer_retries.add((job_id, kind, guard))
        return False


def retry_deferrals() -> None:
    """Retry the deferrals :func:`defer_job` could not write. Best-effort; a
    write that matches no row (ownership lost since) is dropped."""
    if not _defer_retries:
        return
    from mira import review_jobs as _jobs

    try:
        from mira.platforms.index_handlers import _get_app_db

        db = _get_app_db()
    except Exception as exc:  # noqa: BLE001
        logger.warning("review job defer retry failed: %s", _jobs.error_code(exc))
        return
    for item in list(_defer_retries):
        try:
            _write_defer(db, *item)
        except Exception as exc:  # noqa: BLE001
            logger.warning("review job defer retry failed: %s", _jobs.error_code(exc))
            continue
        _defer_retries.discard(item)


def record_failed_cleanup(db: Any, jobs: list[Any]) -> bool:
    """Record, by exact id only, the checks a targeted recovery pass could not
    cancel, before any guarded write a redelivery claim could win. Idempotent:
    ids already kept are not added again. False if a write failed."""
    from mira import review_jobs as _jobs

    ok = True
    for job in jobs:
        try:
            if job.check_run_id:
                _jobs.remember_open_check(db, job.id, _jobs.ID_ONLY_CLEANUP, int(job.check_run_id))
            elif _jobs.open_check_ids(job):
                # Ids already kept: make sure a cleanup marker covers them.
                _jobs.remember_open_check(db, job.id, _jobs.ID_ONLY_CLEANUP, 0)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Could not record open check of job %s: %s", job.id, _jobs.error_code(exc)
            )
            ok = False
    return ok


def list_deferred(db: Any) -> dict[int, float]:
    """Queued jobs a handler put back for want of a readable policy, with
    the version (updated_at) each was listed at."""
    from mira import review_jobs as _jobs

    rows = _jobs._run(
        db,
        "SELECT id, updated_at FROM review_jobs WHERE status='queued' AND error_code=?",
        (_jobs.DEFERRED_CODE,),
        fetch=True,
    )
    return {int(r[0]): float(r[1]) for r in rows}


def is_deferred_as_listed(job: Any, listed: dict[int, float]) -> bool:
    """Still the deferred row :func:`list_deferred` returned, unchanged."""
    from mira import review_jobs as _jobs

    return (
        job is not None
        and job.id in listed
        and job.status == _jobs.QUEUED
        and job.error_code == _jobs.DEFERRED_CODE
        and job.updated_at == listed[job.id]
    )
