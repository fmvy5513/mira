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
