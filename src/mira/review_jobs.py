"""Durable review jobs.

A row is written when a PR review is accepted and moved through
``queued -> running -> done | failed``. The table survives a restart, so
:mod:`mira.review_job_runner` can resume (or close the check run of) a review
the previous process never finished.

Everything here is best-effort bookkeeping: no ``begin``/``finish`` function
raises into the review path, and the only error detail stored is a short
*code* (an exception class name), never the exception message.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

logger = logging.getLogger(__name__)

QUEUED = "queued"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
SUPERSEDED = "superseded"
ABANDONED = "abandoned"  # interrupted by a restart and not resumed

_SQLITE_DDL = """
CREATE TABLE IF NOT EXISTS review_jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    platform TEXT NOT NULL DEFAULT 'github',
    owner TEXT NOT NULL,
    repo TEXT NOT NULL,
    pr_number INTEGER NOT NULL,
    head_sha TEXT NOT NULL,
    installation_id INTEGER NOT NULL DEFAULT 0,
    pr_title TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT 'webhook',
    status TEXT NOT NULL DEFAULT 'queued',
    attempts INTEGER NOT NULL DEFAULT 0,
    error_code TEXT NOT NULL DEFAULT '',
    created_at DOUBLE PRECISION NOT NULL DEFAULT 0,
    started_at DOUBLE PRECISION NOT NULL DEFAULT 0,
    finished_at DOUBLE PRECISION NOT NULL DEFAULT 0,
    updated_at DOUBLE PRECISION NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_review_jobs_pr ON review_jobs (platform, owner, repo, pr_number);
CREATE INDEX IF NOT EXISTS idx_review_jobs_status ON review_jobs (status);
"""

_PG_DDL = _SQLITE_DDL.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY")

_COLS = (
    "id, platform, owner, repo, pr_number, head_sha, installation_id, pr_title, "
    "source, status, attempts, error_code, created_at, started_at, finished_at"
)


def error_code(exc: BaseException | None) -> str:
    """A short, safe code for an error: the exception class name only."""
    if exc is None:
        return ""
    return re.sub(r"[^A-Za-z0-9_.]", "", type(exc).__name__)[:64]


class ReviewJob:
    """A row of ``review_jobs``."""

    __slots__ = (
        "id",
        "platform",
        "owner",
        "repo",
        "pr_number",
        "head_sha",
        "installation_id",
        "pr_title",
        "source",
        "status",
        "attempts",
        "error_code",
        "created_at",
        "started_at",
        "finished_at",
    )

    def __init__(self, row: Any) -> None:
        for name, value in zip(self.__slots__, row, strict=True):
            setattr(self, name, value)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"ReviewJob(id={self.id}, {self.owner}/{self.repo}#{self.pr_number}, "
            f"sha={self.head_sha[:7]}, status={self.status})"
        )


def _is_sqlite(db: Any) -> bool:
    return getattr(db, "_backend", "sqlite") == "sqlite"


def _ensure(db: Any) -> None:
    if getattr(db, "_review_jobs_ready", False):
        return
    if _is_sqlite(db):
        db._sqlite_conn.executescript(_SQLITE_DDL)
        db._sqlite_conn.commit()
    else:
        with db._pg_cursor() as cur:
            for stmt in _PG_DDL.split(";"):
                if stmt.strip():
                    cur.execute(stmt)
        db._pg_commit()
    db._review_jobs_ready = True


def _run(db: Any, sql: str, params: tuple[Any, ...] = (), *, fetch: bool = False) -> list[Any]:
    """Execute ``sql`` (written with ``?`` placeholders) on either backend."""
    _ensure(db)
    if _is_sqlite(db):
        cur = db._sqlite_conn.execute(sql, params)
        rows = cur.fetchall() if fetch else []
        db._sqlite_conn.commit()
        return rows
    with db._pg_cursor() as cur:
        cur.execute(sql.replace("?", "%s"), params)
        rows = list(cur.fetchall()) if fetch else []
    db._pg_commit()
    return rows


def _insert(db: Any, params: tuple[Any, ...]) -> int:
    _ensure(db)
    cols = (
        "platform, owner, repo, pr_number, head_sha, installation_id, pr_title, source, "
        "status, attempts, created_at, updated_at"
    )
    if _is_sqlite(db):
        cur = db._sqlite_conn.execute(
            f"INSERT INTO review_jobs ({cols}) VALUES (?,?,?,?,?,?,?,?,?,0,?,?)", params
        )
        db._sqlite_conn.commit()
        return int(cur.lastrowid or 0)
    with db._pg_cursor() as cur:
        cur.execute(
            f"INSERT INTO review_jobs ({cols}) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,0,%s,%s) "
            "RETURNING id",
            params,
        )
        row = cur.fetchone()
    db._pg_commit()
    return int(row[0])


def record_job(
    db: Any,
    *,
    owner: str,
    repo: str,
    pr_number: int,
    head_sha: str,
    installation_id: int = 0,
    pr_title: str = "",
    source: str = "webhook",
    platform: str = "github",
) -> int | None:
    """Record an accepted review. Returns the job id, or ``None`` on failure.

    Older queued/running jobs for the same PR with a different head SHA are
    marked ``superseded``. An already-active job for the same SHA is reused
    (a webhook redelivery or a sweep must not stack a second row).
    """
    if not head_sha:
        return None
    try:
        now = time.time()
        existing = _run(
            db,
            f"SELECT {_COLS} FROM review_jobs WHERE platform=? AND owner=? AND repo=? "
            "AND pr_number=? AND status IN ('queued','running') ORDER BY id",
            (platform, owner, repo, pr_number),
            fetch=True,
        )
        reuse: int | None = None
        for row in existing:
            job = ReviewJob(row)
            if job.head_sha == head_sha:
                reuse = job.id
            else:
                _run(
                    db,
                    "UPDATE review_jobs SET status=?, finished_at=?, updated_at=? WHERE id=?",
                    (SUPERSEDED, now, now, job.id),
                )
        if reuse is not None:
            return reuse
        return _insert(
            db,
            (
                platform,
                owner,
                repo,
                pr_number,
                head_sha,
                int(installation_id or 0),
                (pr_title or "")[:300],
                source,
                QUEUED,
                now,
                now,
            ),
        )
    except Exception as exc:  # noqa: BLE001 - bookkeeping must never break a review
        logger.warning("review job record failed: %s", error_code(exc))
        return None


def mark_running(db: Any, job_id: int | None) -> None:
    if job_id is None:
        return
    try:
        now = time.time()
        _run(
            db,
            "UPDATE review_jobs SET status=?, attempts=attempts+1, started_at=?, updated_at=? "
            "WHERE id=? AND status IN ('queued','running')",
            (RUNNING, now, now, job_id),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("review job mark_running failed: %s", error_code(exc))


def finish_job(db: Any, job_id: int | None, exc: BaseException | None = None) -> None:
    """Close a job as ``done`` (``exc`` None) or ``failed``. A job another
    event already superseded keeps that status."""
    if job_id is None:
        return
    try:
        now = time.time()
        _run(
            db,
            "UPDATE review_jobs SET status=?, error_code=?, finished_at=?, updated_at=? "
            "WHERE id=? AND status IN ('queued','running')",
            (FAILED if exc is not None else DONE, error_code(exc), now, now, job_id),
        )
    except Exception as err:  # noqa: BLE001
        logger.warning("review job finish failed: %s", error_code(err))


def set_status(db: Any, job_id: int, status: str, code: str = "") -> None:
    now = time.time()
    _run(
        db,
        "UPDATE review_jobs SET status=?, error_code=?, finished_at=?, updated_at=? WHERE id=?",
        (status, code[:64], now, now, job_id),
    )


def requeue(db: Any, job_id: int, source: str) -> bool:
    """Put a still-active job back in the queue. False when another event
    closed or superseded it in the meantime (the caller must not run it)."""
    now = time.time()
    _run(
        db,
        "UPDATE review_jobs SET status=?, source=?, updated_at=? "
        "WHERE id=? AND status IN ('queued','running')",
        (QUEUED, source, now, job_id),
    )
    job = get_job(db, job_id)
    return job is not None and job.status == QUEUED and job.source == source


def abandon_active_before(db: Any, before: float, code: str) -> int:
    """Mark every queued/running job created before ``before`` abandoned.

    Used when startup recovery is switched off: rows a dead process left
    active would otherwise block the sweep from ever retrying their head.
    """
    jobs = [j for j in list_active(db) if j.created_at <= before]
    for job in jobs:
        set_status(db, job.id, ABANDONED, code)
    return len(jobs)


def list_active(db: Any, platform: str = "github") -> list[ReviewJob]:
    rows = _run(
        db,
        f"SELECT {_COLS} FROM review_jobs WHERE platform=? AND status IN ('queued','running') "
        "ORDER BY id",
        (platform,),
        fetch=True,
    )
    return [ReviewJob(r) for r in rows]


def get_job(db: Any, job_id: int) -> ReviewJob | None:
    rows = _run(db, f"SELECT {_COLS} FROM review_jobs WHERE id=?", (job_id,), fetch=True)
    return ReviewJob(rows[0]) if rows else None


def has_active_job(db: Any, owner: str, repo: str, pr_number: int, head_sha: str) -> bool:
    rows = _run(
        db,
        "SELECT 1 FROM review_jobs WHERE owner=? AND repo=? AND pr_number=? AND head_sha=? "
        "AND status IN ('queued','running') LIMIT 1",
        (owner, repo, pr_number, head_sha),
        fetch=True,
    )
    return bool(rows)


def has_done_job(db: Any, owner: str, repo: str, pr_number: int, head_sha: str) -> bool:
    rows = _run(
        db,
        "SELECT 1 FROM review_jobs WHERE owner=? AND repo=? AND pr_number=? AND head_sha=? "
        "AND status='done' LIMIT 1",
        (owner, repo, pr_number, head_sha),
        fetch=True,
    )
    return bool(rows)


def has_job_for_other_head(db: Any, owner: str, repo: str, pr_number: int, head_sha: str) -> bool:
    """True when this PR already had a review job for a different head."""
    rows = _run(
        db,
        "SELECT 1 FROM review_jobs WHERE owner=? AND repo=? AND pr_number=? AND head_sha<>? "
        "LIMIT 1",
        (owner, repo, pr_number, head_sha),
        fetch=True,
    )
    return bool(rows)


def failed_attempts(db: Any, owner: str, repo: str, pr_number: int, head_sha: str) -> int:
    rows = _run(
        db,
        "SELECT COUNT(*) FROM review_jobs WHERE owner=? AND repo=? AND pr_number=? "
        "AND head_sha=? AND status IN ('failed','abandoned')",
        (owner, repo, pr_number, head_sha),
        fetch=True,
    )
    return int(rows[0][0]) if rows else 0


def purge_old(db: Any, max_age_seconds: float) -> None:
    """Drop finished rows older than ``max_age_seconds`` (housekeeping)."""
    try:
        _run(
            db,
            "DELETE FROM review_jobs WHERE status NOT IN ('queued','running') AND updated_at < ?",
            (time.time() - max_age_seconds,),
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("review job purge failed: %s", error_code(exc))


# ── webhook-payload helpers (the only calls handle_pull_request makes) ──


# A job for a PR whose base branch changed: its review covers the whole diff
# against the new base, even though the head may already be reviewed.
RETARGET_SOURCE = "retarget"


def _record_from_payload(payload: dict[str, Any], full_diff: bool) -> tuple[Any, int | None]:
    pr = payload.get("pull_request") or {}
    head_sha = (pr.get("head") or {}).get("sha") or ""
    if not head_sha:
        return None, None
    from mira.platforms.index_handlers import _get_app_db

    db = _get_app_db()
    repo = payload.get("repository") or {}
    job_id = record_job(
        db,
        owner=(repo.get("owner") or {}).get("login", ""),
        repo=repo.get("name", ""),
        pr_number=int(pr.get("number") or 0),
        head_sha=head_sha,
        installation_id=int((payload.get("installation") or {}).get("id") or 0),
        pr_title=pr.get("title") or "",
        source=RETARGET_SOURCE if full_diff else "webhook",
    )
    if full_diff and job_id is not None:
        # An active job reused for this head keeps its old source: mark it.
        _run(
            db,
            "UPDATE review_jobs SET source=? WHERE id=?",
            (RETARGET_SOURCE, job_id),
        )
    return db, job_id


def queue_from_payload(payload: dict[str, Any], *, full_diff: bool = False) -> int | None:
    """Record a queued job for an accepted webhook, before it is acknowledged.

    The background handler's :func:`begin_from_payload` then reuses the row.
    """
    try:
        return _record_from_payload(payload, full_diff)[1]
    except Exception as exc:  # noqa: BLE001
        logger.warning("review job queue failed: %s", error_code(exc))
        return None


def begin_from_payload(payload: dict[str, Any], *, full_diff: bool = False) -> int | None:
    """Record (or reuse the queued row) + mark running the job for a
    ``pull_request`` webhook payload.

    ``full_diff`` marks the job as a retarget review, so a restart resumes it
    as a full review instead of treating the unchanged head as reviewed.
    """
    try:
        db, job_id = _record_from_payload(payload, full_diff)
        if job_id is None:
            return None
        mark_running(db, job_id)
        return job_id
    except Exception as exc:  # noqa: BLE001
        logger.warning("review job begin failed: %s", error_code(exc))
        return None


def not_run_code(result: Any) -> str:
    """Why a review attempt produced no review of its head, or ``""``.

    ``None`` means another review held the PR's slot or the pending retry was
    dropped; a ``superseded`` result means the head moved while it ran.
    """
    if result is None:
        return "NOT_RUN"
    if getattr(result, "superseded", False):
        return "HEAD_MOVED"
    return ""


def complete_job(
    job_id: int | None, exc: BaseException | None = None, *, not_run: str = ""
) -> None:
    """Close the job opened by :func:`begin_from_payload`.

    ``not_run`` (a code from :func:`not_run_code`) closes it ``superseded``
    instead of ``done``: the head was not reviewed, so the sweep may retry it.
    """
    if job_id is None:
        return
    try:
        from mira.platforms.index_handlers import _get_app_db

        db = _get_app_db()
        if not_run and exc is None:
            now = time.time()
            _run(
                db,
                "UPDATE review_jobs SET status=?, error_code=?, finished_at=?, updated_at=? "
                "WHERE id=? AND status IN ('queued','running')",
                (SUPERSEDED, not_run[:64], now, now, job_id),
            )
            return
        finish_job(db, job_id, exc)
    except Exception as err:  # noqa: BLE001
        logger.warning("review job complete failed: %s", error_code(err))
