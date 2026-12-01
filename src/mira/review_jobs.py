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
    sender TEXT NOT NULL DEFAULT '',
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
_ADD_SENDER = "ALTER TABLE review_jobs ADD COLUMN sender TEXT NOT NULL DEFAULT ''"


class JobPersistError(Exception):
    """An accepted review could not be written (raised only on request)."""


_COLS = (
    "id, platform, owner, repo, pr_number, head_sha, installation_id, pr_title, "
    "source, status, attempts, error_code, created_at, started_at, finished_at, sender"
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
        "sender",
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
        cols = {r[1] for r in db._sqlite_conn.execute("PRAGMA table_info(review_jobs)")}
        if "sender" not in cols:
            # Tables created before the column existed.
            db._sqlite_conn.execute(_ADD_SENDER)
        db._sqlite_conn.commit()
    else:
        with db._pg_cursor() as cur:
            for stmt in _PG_DDL.split(";"):
                if stmt.strip():
                    cur.execute(stmt)
            cur.execute(_ADD_SENDER.replace("ADD COLUMN", "ADD COLUMN IF NOT EXISTS"))
        db._pg_commit()
    db._review_jobs_ready = True


def _update(db: Any, sql: str, params: tuple[Any, ...]) -> int:
    """Execute an UPDATE (``?`` placeholders) and return the affected row count."""
    _ensure(db)
    if _is_sqlite(db):
        cur = db._sqlite_conn.execute(sql, params)
        count = int(cur.rowcount or 0)
        db._sqlite_conn.commit()
        return count
    with db._pg_cursor() as cur:
        cur.execute(sql.replace("?", "%s"), params)
        count = int(cur.rowcount or 0)
    db._pg_commit()
    return count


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
        "status, attempts, created_at, updated_at, sender"
    )
    if _is_sqlite(db):
        cur = db._sqlite_conn.execute(
            f"INSERT INTO review_jobs ({cols}) VALUES (?,?,?,?,?,?,?,?,?,0,?,?,?)", params
        )
        db._sqlite_conn.commit()
        return int(cur.lastrowid or 0)
    with db._pg_cursor() as cur:
        cur.execute(
            f"INSERT INTO review_jobs ({cols}) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,0,%s,%s,%s) "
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
    sender: str = "",
    strict: bool = False,
) -> int | None:
    """Record an accepted review. Returns the job id, or ``None`` on failure.

    ``sender`` is the login of the event's sender, which the author filters
    apply to. ``strict`` raises :class:`JobPersistError` instead of returning
    ``None`` when the database write fails.

    An already-active job for the same SHA is reused (a webhook redelivery or
    a sweep must not stack a second row), with two exceptions:

    * a retarget never reuses a plain review's row. That row's handler may
      already have fetched the old-base diff and could finish the row before
      the retarget handler claims it, so the retarget gets its own row and
      the plain one is marked ``superseded``;
    * an event reusing a sweep row takes it over (source and sender), so the
      row records that an event accepted this head.

    Jobs for other head SHAs are left alone: deliveries can arrive out of
    order, and a delayed delivery for an older head must not close the
    current head's job. Each handler checks the PR's head itself.
    """
    if not head_sha:
        return None
    try:
        now = time.time()
        existing = [
            ReviewJob(row)
            for row in _run(
                db,
                f"SELECT {_COLS} FROM review_jobs WHERE platform=? AND owner=? AND repo=? "
                "AND pr_number=? AND head_sha=? AND status IN ('queued','running') ORDER BY id",
                (platform, owner, repo, pr_number, head_sha),
                fetch=True,
            )
        ]
        sender = (sender or "")[:100]
        retarget = source == RETARGET_SOURCE
        replaced: list[int] = []
        for job in existing:
            if retarget and job.source != RETARGET_SOURCE:
                replaced.append(job.id)
                continue
            if job.source == SWEEP_SOURCE and source != SWEEP_SOURCE:
                _run(
                    db,
                    "UPDATE review_jobs SET source=?, sender=?, updated_at=? WHERE id=?",
                    (source, sender, now, job.id),
                )
            return job.id
        # Insert first: if the write fails, nothing has been superseded.
        job_id = _insert(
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
                sender,
            ),
        )
        for old in replaced:
            _run(
                db,
                "UPDATE review_jobs SET status=?, finished_at=?, updated_at=? "
                "WHERE id=? AND status IN ('queued','running')",
                (SUPERSEDED, now, now, old),
            )
        return job_id
    except Exception as exc:  # noqa: BLE001 - bookkeeping must never break a review
        logger.warning("review job record failed: %s", error_code(exc))
        if strict:
            raise JobPersistError(error_code(exc)) from exc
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


def requeue(db: Any, job_id: int, source: str, started_before: float | None = None) -> bool:
    """Put a still-active job back in the queue. False when another event
    closed or superseded it in the meantime (the caller must not run it).

    ``started_before``: a ``running`` row is reset only when it was claimed
    before that time (by the process that died). A row a live handler
    claimed since is left to that handler.
    """
    now = time.time()
    if started_before is None:
        count = _update(
            db,
            "UPDATE review_jobs SET status=?, source=?, updated_at=? "
            "WHERE id=? AND status IN ('queued','running')",
            (QUEUED, source, now, job_id),
        )
    else:
        count = _update(
            db,
            "UPDATE review_jobs SET status=?, source=?, updated_at=? "
            "WHERE id=? AND (status='queued' OR (status='running' AND started_at<=?))",
            (QUEUED, source, now, job_id, started_before),
        )
    return bool(count)


def abandon_if_active(db: Any, job_id: int, code: str) -> None:
    """Mark a job abandoned unless a handler already closed it."""
    now = time.time()
    _run(
        db,
        "UPDATE review_jobs SET status=?, error_code=?, finished_at=?, updated_at=? "
        "WHERE id=? AND status IN ('queued','running')",
        (ABANDONED, code[:64], now, now, job_id),
    )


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


def has_accepted_job_for_head(
    db: Any, owner: str, repo: str, pr_number: int, head_sha: str
) -> bool:
    """True when an event (not the sweep) accepted a review of this head."""
    rows = _run(
        db,
        "SELECT 1 FROM review_jobs WHERE owner=? AND repo=? AND pr_number=? AND head_sha=? "
        "AND source<>'sweep' LIMIT 1",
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
# A job the periodic sweep enqueued: it is not evidence that an event
# accepted the head (see has_accepted_job_for_head).
SWEEP_SOURCE = "sweep"


def _record_from_payload(
    payload: dict[str, Any], full_diff: bool, *, strict: bool = False
) -> tuple[Any, int | None]:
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
        sender=(payload.get("sender") or {}).get("login", "") or "",
        strict=strict,
    )
    return db, job_id


def queue_from_payload(payload: dict[str, Any], *, full_diff: bool = False) -> int | None:
    """Record a queued job for an accepted webhook, before it is acknowledged.

    The background handler claims the row with :func:`start_from_payload`.
    Returns ``None`` only for a payload with no head SHA (not tracked); a
    failed write raises :class:`JobPersistError`, so the webhook is not
    acknowledged for a job that does not exist.
    """
    try:
        return _record_from_payload(payload, full_diff, strict=True)[1]
    except JobPersistError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("review job queue failed: %s", error_code(exc))
        raise JobPersistError(error_code(exc)) from exc


# Outcomes of claim_job.
CLAIMED = "claimed"  # this handler owns the job and closes it
SHARED = "shared"  # another handler is running it: review, do not close it
CLOSED = "closed"  # superseded or finished before this handler started


def claim_job(db: Any, job_id: int) -> str:
    """Atomically move a queued job to running for this handler."""
    now = time.time()
    claimed = _update(
        db,
        "UPDATE review_jobs SET status=?, attempts=attempts+1, started_at=?, updated_at=? "
        "WHERE id=? AND status='queued'",
        (RUNNING, now, now, job_id),
    )
    if claimed:
        return CLAIMED
    job = get_job(db, job_id)
    return SHARED if job is not None and job.status == RUNNING else CLOSED


def start_from_payload(
    payload: dict[str, Any], *, job_id: int | None = None, full_diff: bool = False
) -> tuple[int | None, str]:
    """Claim the job queued before the webhook was acknowledged.

    Without a ``job_id`` (a caller that queued nothing) the job is recorded
    here, as :func:`begin_from_payload` does. Returns ``(job_id, outcome)``.
    """
    if job_id is None:
        return begin_from_payload(payload, full_diff=full_diff), CLAIMED
    try:
        from mira.platforms.index_handlers import _get_app_db

        return job_id, claim_job(_get_app_db(), job_id)
    except Exception as exc:  # noqa: BLE001
        # Ownership unknown: review, but leave the row to whoever owns it.
        logger.warning("review job claim failed: %s", error_code(exc))
        return job_id, SHARED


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
