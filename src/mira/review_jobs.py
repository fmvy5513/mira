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

import contextvars
import logging
import re
import time
from typing import Any

logger = logging.getLogger(__name__)

QUEUED = "queued"

# A cleanup marker (check_open_before) that cancels by recorded id only: no
# check starts before this second, so nothing is cancelled by start time.
ID_ONLY_CLEANUP = 1.0
# A job put back because the admin's policy could not be read: the live
# runner retries it each tick (list_deferred), source kept.
DEFERRED_CODE = "DEFERRED_POLICY"
# SET clauses: any write closing a deferred row keeps its attempt's check, by id only.
_DEFERRED_ROW = f"status='queued' AND error_code='{DEFERRED_CODE}' AND check_run_id>0"
_KEEP_DEFERRED_CHECK = (
    f"check_open_before=CASE WHEN {_DEFERRED_ROW} AND check_open_before<{ID_ONLY_CLEANUP} "
    f"THEN {ID_ONLY_CLEANUP} ELSE check_open_before END, "
    f"open_check_runs=CASE WHEN {_DEFERRED_ROW} AND (',' || open_check_runs || ',') "
    "NOT LIKE ('%,' || CAST(check_run_id AS TEXT) || ',%') "
    "THEN open_check_runs || ',' || CAST(check_run_id AS TEXT) ELSE open_check_runs END, "
)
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
    updated_at DOUBLE PRECISION NOT NULL DEFAULT 0,
    check_open_before DOUBLE PRECISION NOT NULL DEFAULT 0,
    check_run_id BIGINT NOT NULL DEFAULT 0,
    open_check_runs TEXT NOT NULL DEFAULT '',
    push_triggered INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_review_jobs_pr ON review_jobs (platform, owner, repo, pr_number);
CREATE INDEX IF NOT EXISTS idx_review_jobs_status ON review_jobs (status);
"""

_PG_DDL = _SQLITE_DDL.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY")
_ADD_SENDER = "ALTER TABLE review_jobs ADD COLUMN sender TEXT NOT NULL DEFAULT ''"
# > 0: this job's Mira checks started before that time could not be
# cancelled; startup recovery tries again (see list_open_checks). Checks
# started later belong to a live review and are never touched.
_ADD_CHECK_OPEN = (
    "ALTER TABLE review_jobs ADD COLUMN check_open_before DOUBLE PRECISION NOT NULL DEFAULT 0"
)
# The check run the job's current attempt started (0: none known). Recovery
# cancels it whenever it was created, so a check the outgoing worker opened
# during a deploy's grace period is not left in progress.
_ADD_CHECK_RUN = "ALTER TABLE review_jobs ADD COLUMN check_run_id BIGINT NOT NULL DEFAULT 0"
# Comma-separated ids of interrupted attempts' checks not yet cancelled. Kept
# apart from check_run_id, which a resumed attempt overwrites; cleared only
# once a cleanup completes.
_ADD_OPEN_RUNS = "ALTER TABLE review_jobs ADD COLUMN open_check_runs TEXT NOT NULL DEFAULT ''"
# 1: the review stands for a push (gated on review_on_synchronize), so recovery
# and outage replay re-check that setting. Rows from before the column read as
# a push: the conservative reading.
_ADD_PUSH = "ALTER TABLE review_jobs ADD COLUMN push_triggered INTEGER NOT NULL DEFAULT 1"
# Not backfilled from check_run_id: that may be a resumed attempt's live check,
# and both columns ship in the same release, so no stored cleanup predates it.
# Moves an earlier build's 0/1 marker into the cutoff column, once: the old
# marker is cleared so a later cleanup is not undone on the next startup.
_COPY_OLD_CHECK_OPEN = (
    "UPDATE review_jobs SET check_open=0, check_open_before=CASE "
    "WHEN check_open_before=0 THEN updated_at ELSE check_open_before END "
    "WHERE check_open=1"
)
# When this process started: a ``running`` row claimed before it was left by
# a dead process, and a live redelivery may take it over (claim_job).
PROCESS_STARTED = time.time()
# Seconds after startup before such a takeover: during a deploy the previous
# container may still be finishing its review for a short while.
TAKEOVER_GRACE_SECONDS = 600.0


class JobPersistError(Exception):
    """An accepted review could not be written (raised only on request)."""


_COLS = (
    "id, platform, owner, repo, pr_number, head_sha, installation_id, pr_title, "
    "source, status, attempts, error_code, created_at, started_at, finished_at, sender, "
    "updated_at, check_open_before, check_run_id, open_check_runs, push_triggered"
)


# SQL: append the row's current check_run_id to open_check_runs when the
# parameter is true (an interrupted attempt whose check is not cancelled yet).
_KEEP_OPEN_RUN = (
    "open_check_runs=CASE WHEN ? AND check_run_id>0 "
    "THEN open_check_runs || ',' || CAST(check_run_id AS TEXT) ELSE open_check_runs END"
)


# SQL: true when open_check_runs does not yet hold the id given as a parameter.
_RUN_ABSENT = "(',' || open_check_runs || ',') NOT LIKE ('%,' || CAST(? AS TEXT) || ',%')"


def open_check_ids(job: Any) -> set[int]:
    """The interrupted attempts' check ids still to cancel."""
    raw = str(getattr(job, "open_check_runs", "") or "")
    return {int(p) for p in raw.split(",") if p.strip().isdigit()}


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
        "updated_at",
        "check_open_before",
        "check_run_id",
        "open_check_runs",
        "push_triggered",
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
        if "check_open_before" not in cols:
            db._sqlite_conn.execute(_ADD_CHECK_OPEN)
        if "check_run_id" not in cols:
            db._sqlite_conn.execute(_ADD_CHECK_RUN)
        if "open_check_runs" not in cols:
            db._sqlite_conn.execute(_ADD_OPEN_RUNS)
        if "push_triggered" not in cols:
            db._sqlite_conn.execute(_ADD_PUSH)
        if "check_open" in cols:
            db._sqlite_conn.execute(_COPY_OLD_CHECK_OPEN)
        db._sqlite_conn.commit()
    else:
        with db._pg_cursor() as cur:
            for stmt in _PG_DDL.split(";"):
                if stmt.strip():
                    cur.execute(stmt)
            cur.execute(_ADD_SENDER.replace("ADD COLUMN", "ADD COLUMN IF NOT EXISTS"))
            cur.execute(_ADD_CHECK_OPEN.replace("ADD COLUMN", "ADD COLUMN IF NOT EXISTS"))
            cur.execute(_ADD_CHECK_RUN.replace("ADD COLUMN", "ADD COLUMN IF NOT EXISTS"))
            cur.execute(_ADD_OPEN_RUNS.replace("ADD COLUMN", "ADD COLUMN IF NOT EXISTS"))
            cur.execute(_ADD_PUSH.replace("ADD COLUMN", "ADD COLUMN IF NOT EXISTS"))
            # The table the unqualified name resolves to, not any schema's.
            cur.execute(
                "SELECT 1 FROM pg_attribute WHERE attrelid=to_regclass('review_jobs') "
                "AND attname='check_open' AND NOT attisdropped"
            )
            if cur.fetchone():
                cur.execute(_COPY_OLD_CHECK_OPEN)
        db._pg_commit()
    db._review_jobs_ready = True


def _pg_sql(sql: str) -> str:
    """``?`` placeholders to psycopg's ``%s``; a literal ``%`` (LIKE) escaped."""
    return sql.replace("%", "%%").replace("?", "%s")


def _update(db: Any, sql: str, params: tuple[Any, ...]) -> int:
    """Execute an UPDATE (``?`` placeholders) and return the affected row count."""
    _ensure(db)
    if _is_sqlite(db):
        cur = db._sqlite_conn.execute(sql, params)
        count = int(cur.rowcount or 0)
        db._sqlite_conn.commit()
        return count
    with db._pg_cursor() as cur:
        cur.execute(_pg_sql(sql), params)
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
        cur.execute(_pg_sql(sql), params)
        rows = list(cur.fetchall()) if fetch else []
    db._pg_commit()
    return rows


_SUPERSEDE_SQL = (
    f"UPDATE review_jobs SET {_KEEP_DEFERRED_CHECK}status=?, finished_at=?, updated_at=? "
    "WHERE id=? AND status IN ('queued','running')"
)


def _insert(db: Any, params: tuple[Any, ...], supersede: list[int] | None = None) -> int:
    """Insert a job and mark ``supersede`` rows superseded, in one commit."""
    _ensure(db)
    cols = (
        "platform, owner, repo, pr_number, head_sha, installation_id, pr_title, source, "
        "status, attempts, created_at, updated_at, sender, push_triggered"
    )
    now = params[9]
    if _is_sqlite(db):
        conn = db._sqlite_conn
        try:
            cur = conn.execute(
                f"INSERT INTO review_jobs ({cols}) VALUES (?,?,?,?,?,?,?,?,?,0,?,?,?,?)", params
            )
            for old in supersede or ():
                conn.execute(_SUPERSEDE_SQL, (SUPERSEDED, now, now, old))
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        return int(cur.lastrowid or 0)
    # The connections are autocommit: one statement keeps the insert and the
    # supersession atomic.
    with db._pg_cursor() as cur:
        cur.execute(
            "WITH sup AS (UPDATE review_jobs SET "
            + _KEEP_DEFERRED_CHECK.replace("%", "%%")
            + "status=%s, finished_at=%s, updated_at=%s "
            "WHERE id = ANY(%s) AND status IN ('queued','running')) "
            f"INSERT INTO review_jobs ({cols}) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,0,%s,%s,%s,%s) RETURNING id",
            (SUPERSEDED, now, now, list(supersede or [])) + params,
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
    push_triggered: bool = True,
) -> int | None:
    """Record an accepted review. Returns the job id, or ``None`` on failure.

    ``sender`` is the login of the event's sender, which the author filters
    apply to. ``strict`` raises :class:`JobPersistError` instead of returning
    ``None`` when the database write fails. ``push_triggered`` records whether
    the review stands for a push, so recovery can re-check the push policy.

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
            # Touch updated_at: startup recovery leaves a row a live event
            # reused since startup to that event's handler.
            if job.source == SWEEP_SOURCE and source != SWEEP_SOURCE:
                _run(
                    db,
                    "UPDATE review_jobs SET source=?, sender=?, push_triggered=?, "
                    "updated_at=? WHERE id=?",
                    (source, sender, int(push_triggered), now, job.id),
                )
            else:
                _run(db, "UPDATE review_jobs SET updated_at=? WHERE id=?", (now, job.id))
            return job.id
        # One transaction: the new row and the rows it replaces commit together.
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
                sender,
                int(push_triggered),
            ),
            supersede=replaced,
        )
    except Exception as exc:  # noqa: BLE001 - bookkeeping must never break a review
        logger.warning("review job record failed: %s", error_code(exc))
        if strict:
            raise JobPersistError(error_code(exc)) from exc
        return None


def mark_running(db: Any, job_id: int | None) -> float | None:
    """Mark the job running; returns the ``started_at`` it wrote (None: not)."""
    if job_id is None:
        return None
    try:
        now = time.time()
        changed = _update(
            db,
            "UPDATE review_jobs SET status=?, attempts=attempts+1, started_at=?, updated_at=? "
            "WHERE id=? AND status IN ('queued','running')",
            (RUNNING, now, now, job_id),
        )
        return now if changed else None
    except Exception as exc:  # noqa: BLE001
        logger.warning("review job mark_running failed: %s", error_code(exc))
        return None


def finish_job(db: Any, job_id: int | None, exc: BaseException | None = None) -> None:
    """Close a job as ``done`` (``exc`` None) or ``failed``. A job another
    event already superseded keeps that status."""
    if job_id is None:
        return
    try:
        now = time.time()
        _run(
            db,
            f"UPDATE review_jobs SET {_KEEP_DEFERRED_CHECK}status=?, error_code=?, "
            "finished_at=?, updated_at=? WHERE id=? AND status IN ('queued','running')",
            (FAILED if exc is not None else DONE, error_code(exc), now, now, job_id),
        )
    except Exception as err:  # noqa: BLE001
        logger.warning("review job finish failed: %s", error_code(err))


def set_status(db: Any, job_id: int, status: str, code: str = "") -> None:
    now = time.time()
    _run(
        db,
        f"UPDATE review_jobs SET {_KEEP_DEFERRED_CHECK}status=?, error_code=?, "
        "finished_at=?, updated_at=? WHERE id=?",
        (status, code[:64], now, now, job_id),
    )


# A row the dead process left: active, and not touched (reused, claimed,
# re-sourced) by a live event since startup. Recovery only acts on these.
# A ``running`` row claimed before this process started is left too, even
# if a redelivery touched it since: that delivery could not take it over.
_LEFT_BEFORE = (
    "status IN ('queued','running') AND (updated_at<=? OR (status='running' AND started_at<?))"
)


def is_left(job: ReviewJob, left_before: float) -> bool:
    """Python form of the rule :func:`requeue` and :func:`close_if_left` apply."""
    if job.status not in (QUEUED, RUNNING):
        return False
    return job.updated_at <= left_before or (
        job.status == RUNNING and job.started_at < PROCESS_STARTED
    )


def requeue(
    db: Any,
    job_id: int,
    source: str,
    left_before: float | None = None,
    *,
    seen_updated_at: float | None = None,
    check_open_before: float = 0.0,
) -> float:
    """Put a still-active job back in the queue. Returns the ``updated_at`` it
    wrote, or 0.0 when another event closed, superseded or took it in the
    meantime (the caller must not run it).

    ``left_before`` (startup time): only a row nothing touched since then is
    requeued; a live event's handler owns any other. A retarget or sweep
    source is kept as it is now in the row, not as the caller last read it.
    ``seen_updated_at``: the row version the caller decided on; any later
    change (a webhook re-sourcing it, say) invalidates that decision.
    ``check_open_before`` > 0: checks the interrupted attempt left could not
    be cancelled; recorded (with its check id) in the same guarded write, so
    a lost race records nothing.
    """
    now = time.time()
    where = (
        f"id=? AND {_LEFT_BEFORE}"
        if left_before is not None
        else ("id=? AND status IN ('queued','running')")
    )
    pending = check_open_before > 0
    params: tuple[Any, ...] = (
        QUEUED,
        source,
        now,
        pending,
        check_open_before,
        check_open_before,
        pending,
        job_id,
    )
    if left_before is not None:
        params += (left_before, PROCESS_STARTED)
    if seen_updated_at is not None:
        where += " AND updated_at=?"
        params += (seen_updated_at,)
    count = _update(
        db,
        "UPDATE review_jobs SET status=?, error_code='', "
        "source=CASE WHEN source IN ('retarget','sweep') THEN source ELSE ? END, "
        "updated_at=?, "
        # An older (larger) cutoff already owed is kept, as close_if_left does.
        "check_open_before=CASE WHEN ? AND check_open_before<? THEN ? "
        "ELSE check_open_before END, "
        f"{_KEEP_OPEN_RUN} WHERE {where}",
        params,
    )
    return now if count else 0.0


def close_if_left(
    db: Any,
    job_id: int,
    status: str,
    code: str,
    left_before: float,
    *,
    check_open_before: float = 0.0,
    seen_updated_at: float | None = None,
) -> bool:
    """Close a row the dead process left (see :func:`requeue`). True if it did.

    ``check_open_before``: its checks started before that time could not be
    cancelled; startup recovery retries them (:func:`list_open_checks`)
    without the row blocking the sweep. ``seen_updated_at``: as for
    :func:`requeue`.
    """
    now = time.time()
    params: tuple[Any, ...] = (
        status,
        code[:64],
        now,
        now,
        check_open_before,
        check_open_before,
        check_open_before > 0,
        job_id,
        left_before,
        PROCESS_STARTED,
    )
    where = f"id=? AND {_LEFT_BEFORE}"
    if seen_updated_at is not None:
        where += " AND updated_at=?"
        params += (seen_updated_at,)
    return bool(
        _update(
            db,
            "UPDATE review_jobs SET status=?, error_code=?, finished_at=?, updated_at=?, "
            "check_open_before=CASE WHEN check_open_before>? THEN check_open_before ELSE ? END, "
            f"{_KEEP_OPEN_RUN} WHERE {where}",
            params,
        )
    )


def mark_check_open(db: Any, job_id: int, before: float) -> None:
    """Remember (``before`` > 0) or forget (0) checks still to cancel.

    Remembering also keeps the current attempt's check id (a resumed attempt
    will overwrite check_run_id); forgetting clears the kept ids."""
    if before > 0:
        _run(
            db,
            f"UPDATE review_jobs SET check_open_before=?, {_KEEP_OPEN_RUN} WHERE id=?",
            (before, True, job_id),
        )
    else:
        _run(
            db,
            "UPDATE review_jobs SET check_open_before=0, open_check_runs='' WHERE id=?",
            (job_id,),
        )


def remember_open_check(db: Any, job_id: int, before: float, run_id: int) -> None:
    """Keep a check an interrupted attempt left open (cutoff ``before``, id
    ``run_id`` when known) for a later cleanup. Unlike :func:`mark_check_open`
    it never copies the row's current check_run_id, which may now belong to a
    live attempt that took the row."""
    if before <= 0:
        return
    rid = str(int(run_id))
    _run(
        db,
        "UPDATE review_jobs SET "
        "check_open_before=CASE WHEN check_open_before>=? THEN check_open_before ELSE ? END, "
        f"open_check_runs=CASE WHEN ? AND {_RUN_ABSENT} THEN open_check_runs || ',' || ? "
        "ELSE open_check_runs END WHERE id=?",
        (before, before, run_id > 0, rid, rid, job_id),
    )


# The started_at this handler's claim wrote (per task): a deferral may only
# return the attempt it claimed, never a later takeover's.
_claim_started: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "review_claim_started", default=None
)


def list_open_checks(db: Any, platform: str = "github") -> list[ReviewJob]:
    """Closed jobs whose Mira check may still be in progress."""
    rows = _run(
        db,
        f"SELECT {_COLS} FROM review_jobs WHERE platform=? AND check_open_before>0 "
        "AND status NOT IN ('queued','running') ORDER BY id",
        (platform,),
        fetch=True,
    )
    return [ReviewJob(r) for r in rows]


def job_source(job_id: int | None) -> str:
    """The stored source of a job, or ``""`` when unknown."""
    if job_id is None:
        return ""
    try:
        from mira.platforms.index_handlers import _get_app_db

        job = get_job(_get_app_db(), job_id)
        return job.source if job is not None else ""
    except Exception as exc:  # noqa: BLE001
        logger.warning("review job read failed: %s", error_code(exc))
        return ""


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
            "DELETE FROM review_jobs WHERE status NOT IN ('queued','running') "
            "AND check_open_before=0 AND updated_at < ?",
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
        push_triggered=payload.get("action") == "synchronize",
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
# The claim could not be written: nobody owns the row. Reviewed as SHARED,
# then closed only if still queued as it was before the claim attempt.
UNCLAIMED = "unclaimed"

# (job id, that delivery's claim attempt time) -> (status, code): closes of
# unclaimed rows that failed too; retried by :func:`retry_unclaimed_closes`.
_unclaimed_closes: dict[tuple[int, float], tuple[str, str]] = {}

# The job the running review attempt owns (set by its handler), so the check
# run it starts can be recorded on the row (:func:`note_check_run`).
_attempt_job: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "review_attempt_job", default=None
)


def bind_attempt(job_id: int | None) -> contextvars.Token[int | None]:
    return _attempt_job.set(job_id)


def unbind_attempt(token: contextvars.Token[int | None]) -> None:
    _attempt_job.reset(token)


def attempt_sender() -> str:
    """Login of the sender of the event the current owned attempt serves
    (``""`` when there is none or it cannot be read). Best-effort."""
    job_id = _attempt_job.get()
    if job_id is None:
        return ""
    try:
        from mira.platforms.index_handlers import _get_app_db

        job = get_job(_get_app_db(), job_id)
        return str(job.sender or "") if job is not None else ""
    except Exception as exc:  # noqa: BLE001
        logger.warning("review job read failed: %s", error_code(exc))
        return ""


def note_check_run(run_id: int | None) -> None:
    """Record the check run the owned attempt started. Best-effort."""
    job_id = _attempt_job.get()
    if job_id is None or not run_id:
        return
    try:
        from mira.platforms.index_handlers import _get_app_db

        _run(
            _get_app_db(),
            "UPDATE review_jobs SET check_run_id=? WHERE id=? AND status='running'",
            (int(run_id), job_id),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("review job check note failed: %s", error_code(exc))


def claim_job(db: Any, job_id: int) -> str:
    """Atomically move a queued job to running for this handler.

    A ``running`` row claimed before this process started was left by a dead
    process: once the deploy grace has passed, a redelivery takes it over, or
    nothing would ever close it. Its old check is then remembered
    (``check_open_before``) for startup recovery to cancel. A deferred row
    (:data:`DEFERRED_CODE`) keeps its attempt's check the same way, by id
    only (:data:`ID_ONLY_CLEANUP`): its cleanup may never have run.
    """
    now = time.time()
    orphan_after = PROCESS_STARTED + TAKEOVER_GRACE_SECONDS
    claimed = _update(
        db,
        "UPDATE review_jobs SET status=?, attempts=attempts+1, started_at=?, updated_at=?, "
        "check_open_before=CASE WHEN status='running' AND check_open_before<? THEN ? "
        f"WHEN {_DEFERRED_ROW} AND check_open_before<{ID_ONLY_CLEANUP} THEN {ID_ONLY_CLEANUP} "
        "ELSE check_open_before END, "
        f"open_check_runs=CASE WHEN (status='running' OR ({_DEFERRED_ROW})) AND check_run_id>0 "
        "AND (',' || open_check_runs || ',') NOT LIKE "
        "('%,' || CAST(check_run_id AS TEXT) || ',%') "
        "THEN open_check_runs || ',' || CAST(check_run_id AS TEXT) ELSE open_check_runs END, "
        "check_run_id=0 "
        "WHERE id=? AND (status='queued' OR (status='running' AND started_at<? AND ?>=?))",
        (
            RUNNING,
            now,
            now,
            PROCESS_STARTED,
            PROCESS_STARTED,
            job_id,
            PROCESS_STARTED,
            now,
            orphan_after,
        ),
    )
    if claimed:
        _claim_started.set(now)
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
        # Ownership unknown: review, but close the row only if nobody has
        # touched it since this delivery's claim attempt (complete_job's
        # ``unclaimed_since``): left queued, it is newer than any recovery
        # cutoff and the sweep takes it for active.
        logger.warning("review job claim failed: %s", error_code(exc))
        return job_id, UNCLAIMED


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
        _claim_started.set(mark_running(db, job_id))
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


def _close_unclaimed(db: Any, job_id: int, tried_at: float, status: str, code: str) -> None:
    """Close a row whose claim failed, only while it is still queued as it
    was before that claim (a handler that claimed or reused it since owns it)."""
    now = time.time()
    _run(
        db,
        f"UPDATE review_jobs SET {_KEEP_DEFERRED_CHECK}status=?, error_code=?, "
        "finished_at=?, updated_at=? WHERE id=? AND status='queued' AND updated_at<=?",
        (status, code[:64], now, now, job_id, tried_at),
    )


def retry_unclaimed_closes() -> None:
    """Retry the closes :func:`complete_job` could not write. Best-effort."""
    if not _unclaimed_closes:
        return
    try:
        from mira.platforms.index_handlers import _get_app_db

        db = _get_app_db()
    except Exception as exc:  # noqa: BLE001
        logger.warning("review job close retry failed: %s", error_code(exc))
        return
    for (job_id, tried_at), (status, code) in list(_unclaimed_closes.items()):
        try:
            _close_unclaimed(db, job_id, tried_at, status, code)
        except Exception as exc:  # noqa: BLE001
            logger.warning("review job close retry failed: %s", error_code(exc))
            continue
        _unclaimed_closes.pop((job_id, tried_at), None)


def complete_job(
    job_id: int | None,
    exc: BaseException | None = None,
    *,
    not_run: str = "",
    unclaimed_since: float | None = None,
) -> None:
    """Close the job opened by :func:`begin_from_payload`.

    ``not_run`` (a code from :func:`not_run_code`) closes it ``superseded``
    instead of ``done``: the head was not reviewed, so the sweep may retry it.
    ``unclaimed_since``: this delivery's claim failed (``UNCLAIMED``) when
    tried at that time; the row is closed only if still queued as it was
    then, and the close is retried if it fails.
    """
    if job_id is None:
        return
    if unclaimed_since is not None:
        tried_at = unclaimed_since
        if not_run and exc is None:
            status, code = SUPERSEDED, not_run
        else:
            status, code = (FAILED if exc is not None else DONE), error_code(exc)
        try:
            from mira.platforms.index_handlers import _get_app_db

            _close_unclaimed(_get_app_db(), job_id, tried_at, status, code)
        except Exception as err:  # noqa: BLE001
            logger.warning("review job complete failed: %s", error_code(err))
            _unclaimed_closes[(job_id, tried_at)] = (status, code)
        return
    try:
        from mira.platforms.index_handlers import _get_app_db

        db = _get_app_db()
        if not_run and exc is None:
            now = time.time()
            _run(
                db,
                f"UPDATE review_jobs SET {_KEEP_DEFERRED_CHECK}status=?, error_code=?, "
                "finished_at=?, updated_at=? WHERE id=? AND status IN ('queued','running')",
                (SUPERSEDED, not_run[:64], now, now, job_id),
            )
            return
        finish_job(db, job_id, exc)
    except Exception as err:  # noqa: BLE001
        logger.warning("review job complete failed: %s", error_code(err))


# The deferral write and its retries live in their own module; callers keep
# using them through this one.
from mira.review_job_deferrals import (  # noqa: E402, F401
    _defer_retries,
    defer_job,
    is_deferred_as_listed,
    list_deferred,
    retry_deferrals,
)
