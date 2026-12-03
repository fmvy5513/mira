"""Storage for model-service outages: parked reviews and the alert state.

Two tables shared by every server on one database: ``review_deferrals`` (one
parked review per PR, claimed with a lease while a replay runs) and
``llm_outage_state`` (the failure streak behind the outage alert, updated by
compare-and-set). :mod:`mira.llm_outage` holds the policy around them.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger("mira.llm_outage")

# Platforms whose reviews the worker knows how to start again.
SUPPORTED_PLATFORMS = frozenset({"github", "gitlab"})

_SQLITE_DDL = """
CREATE TABLE IF NOT EXISTS review_deferrals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    platform TEXT NOT NULL DEFAULT 'github',
    owner TEXT NOT NULL,
    repo TEXT NOT NULL,
    pr_number INTEGER NOT NULL,
    head_sha TEXT NOT NULL,
    installation_id INTEGER NOT NULL DEFAULT 0,
    pr_title TEXT NOT NULL DEFAULT '',
    pr_url TEXT NOT NULL DEFAULT '',
    error_class TEXT NOT NULL DEFAULT '',
    epoch INTEGER NOT NULL DEFAULT 0,
    full_diff INTEGER NOT NULL DEFAULT 0,
    sender TEXT NOT NULL DEFAULT '',
    push_triggered INTEGER NOT NULL DEFAULT 1,
    claimed_by TEXT NOT NULL DEFAULT '',
    claimed_at DOUBLE PRECISION NOT NULL DEFAULT 0,
    created_at DOUBLE PRECISION NOT NULL DEFAULT 0,
    expires_at DOUBLE PRECISION NOT NULL DEFAULT 0,
    updated_at DOUBLE PRECISION NOT NULL DEFAULT 0
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_review_deferrals_pr
    ON review_deferrals (platform, owner, repo, pr_number);
CREATE TABLE IF NOT EXISTS llm_outage_state (
    id INTEGER PRIMARY KEY,
    state TEXT NOT NULL DEFAULT '{}',
    version INTEGER NOT NULL DEFAULT 0
);
"""
_PG_DDL = _SQLITE_DDL.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY")

_COLS = (
    "id, platform, owner, repo, pr_number, head_sha, installation_id, pr_title, pr_url, "
    "error_class, epoch, created_at, expires_at, full_diff, sender, push_triggered"
)

# A claim older than this is a worker that died: another may take the row.
CLAIM_TTL_SECONDS = 1800.0


@dataclass(frozen=True)
class Deferral:
    """A parked review (a row of ``review_deferrals``)."""

    id: int
    platform: str
    owner: str
    repo: str
    pr_number: int
    head_sha: str
    installation_id: int
    pr_title: str
    pr_url: str
    error_class: str
    epoch: int
    created_at: float
    expires_at: float
    full_diff: bool = False
    # Login of the event's sender (the pusher), re-checked against the author
    # filters when the review is replayed. Empty = unknown.
    sender: str = ""
    # The review was triggered by a push (gated on ``review_on_synchronize``).
    push_triggered: bool = False


# ── storage ─────────────────────────────────────────────────────────────


def _is_sqlite(db: Any) -> bool:
    return getattr(db, "_backend", "sqlite") == "sqlite"


def _ensure(db: Any) -> None:
    if getattr(db, "_review_deferrals_ready", False):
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
    # A failed migration propagates and leaves the schema unready: the next
    # call retries instead of working against a table without the columns.
    _add_missing_columns(db)
    db._review_deferrals_ready = True


def _add_missing_columns(db: Any) -> None:
    """A table made before the ``sender`` / ``push_triggered`` columns existed
    gets them. Raises when that fails."""
    added = {
        "sender": "TEXT NOT NULL DEFAULT ''",
        # A row parked before the column existed has no known trigger: it
        # reads as a push (the conservative side of the push-review policy).
        "push_triggered": "INTEGER NOT NULL DEFAULT 1",
    }
    try:
        if _is_sqlite(db):
            cols = {r[1] for r in db._sqlite_conn.execute("PRAGMA table_info(review_deferrals)")}
            for name, ddl in added.items():
                if name not in cols:
                    db._sqlite_conn.execute(f"ALTER TABLE review_deferrals ADD COLUMN {name} {ddl}")
            db._sqlite_conn.commit()
        else:
            with db._pg_cursor() as cur:
                for name, ddl in added.items():
                    cur.execute(
                        f"ALTER TABLE review_deferrals ADD COLUMN IF NOT EXISTS {name} {ddl}"
                    )
            db._pg_commit()
    except Exception as exc:
        logger.warning("review deferral schema update failed: %s", type(exc).__name__)
        if _is_sqlite(db):
            db._sqlite_conn.rollback()
        raise


def _run(db: Any, sql: str, params: tuple[Any, ...] = (), *, fetch: bool = False) -> list[Any]:
    """Execute ``sql`` (written with ``?`` placeholders) on either backend."""
    return _exec(db, sql, params, fetch=fetch)[0]


def _exec(
    db: Any, sql: str, params: tuple[Any, ...] = (), *, fetch: bool = False
) -> tuple[list[Any], int]:
    """Like :func:`_run`, also returning how many rows a write changed."""
    _ensure(db)
    if _is_sqlite(db):
        cur = db._sqlite_conn.execute(sql, params)
        rows = cur.fetchall() if fetch else []
        count = int(cur.rowcount or 0)
        db._sqlite_conn.commit()
        return rows, count
    with db._pg_cursor() as cur:
        cur.execute(sql.replace("?", "%s"), params)
        rows = list(cur.fetchall()) if fetch else []
        count = int(cur.rowcount or 0)
    db._pg_commit()
    return rows, count


def defer_review(
    db: Any,
    *,
    platform: str,
    owner: str,
    repo: str,
    pr_number: int,
    head_sha: str,
    installation_id: int = 0,
    pr_title: str = "",
    pr_url: str = "",
    error_class: str = "",
    full_diff: bool = False,
    sender: str = "",
    push_triggered: bool = False,
    max_wait_seconds: float = 86400.0,
    now: float | None = None,
) -> bool:
    """Park a review for a later retry. One row per PR.

    A second deferral of the same PR and head keeps the original deadline (an
    outage cannot extend the wait for ever); a new head starts a new one.
    Returns False when nothing could be stored.
    """
    if not head_sha or platform not in SUPPORTED_PLATFORMS:
        return False
    try:
        t = time.time() if now is None else now
        _run(
            db,
            "INSERT INTO review_deferrals (platform, owner, repo, pr_number, head_sha, "
            "installation_id, pr_title, pr_url, error_class, epoch, full_diff, sender, "
            "push_triggered, created_at, expires_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,0,?,?,?,?,?,?) "
            "ON CONFLICT (platform, owner, repo, pr_number) DO UPDATE SET "
            "head_sha=excluded.head_sha, installation_id=excluded.installation_id, "
            "pr_title=excluded.pr_title, pr_url=excluded.pr_url, "
            "error_class=excluded.error_class, "
            "full_diff=excluded.full_diff, sender=excluded.sender, "
            "push_triggered=excluded.push_triggered, claimed_by='', claimed_at=0, "
            "epoch=review_deferrals.epoch + 1, "
            "created_at=CASE WHEN review_deferrals.head_sha=excluded.head_sha "
            "THEN review_deferrals.created_at ELSE excluded.created_at END, "
            "expires_at=CASE WHEN review_deferrals.head_sha=excluded.head_sha "
            "THEN review_deferrals.expires_at ELSE excluded.expires_at END, "
            "updated_at=excluded.updated_at",
            (
                platform,
                owner,
                repo,
                int(pr_number),
                head_sha,
                int(installation_id or 0),
                (pr_title or "")[:300],
                pr_url,
                error_class[:64],
                1 if full_diff else 0,
                (sender or "")[:100],
                1 if push_triggered else 0,
                t,
                t + max_wait_seconds,
                t,
            ),
        )
        return True
    except Exception as exc:  # noqa: BLE001 - bookkeeping must never break a review
        logger.warning("review deferral failed: %s", type(exc).__name__)
        return False


def list_deferrals(db: Any) -> list[Deferral]:
    rows = _run(db, f"SELECT {_COLS} FROM review_deferrals ORDER BY id", fetch=True)
    return [Deferral(*r[:-3], bool(r[-3]), str(r[-2] or ""), bool(r[-1])) for r in rows]


def count_deferrals(db: Any) -> int:
    try:
        rows = _run(db, "SELECT COUNT(*) FROM review_deferrals", fetch=True)
        return int(rows[0][0]) if rows else 0
    except Exception:  # noqa: BLE001
        return 0


def remove_deferral(
    db: Any, deferral_id: int, epoch: int | None = None, token: str | None = None
) -> bool:
    """Delete a parked review. With ``epoch``, only if it was not parked again
    since it was read (a retry that failed again keeps its row); with ``token``,
    only while this worker still holds the claim. Returns whether this call
    deleted the row."""
    sql = "DELETE FROM review_deferrals WHERE id=?"
    params: tuple[Any, ...] = (deferral_id,)
    if epoch is not None:
        sql += " AND epoch=?"
        params += (epoch,)
    if token is not None:
        sql += " AND claimed_by=?"
        params += (token,)
    _, n = _exec(db, sql, params)
    return n > 0


def expire_deferral(db: Any, entry: Deferral, now: float) -> bool:
    """Delete a parked review that is past its deadline, only when this call
    wins: not parked again since it was read and not held by a live replay.
    Returns True for the one worker whose delete removed the row."""
    _, n = _exec(
        db,
        "DELETE FROM review_deferrals WHERE id=? AND epoch=? AND expires_at<=? "
        "AND (claimed_by='' OR claimed_at < ?)",
        (entry.id, entry.epoch, now, now - CLAIM_TTL_SECONDS),
    )
    return n > 0


def claim_deferral(db: Any, entry: Deferral, token: str, now: float | None = None) -> bool:
    """Take a parked review for this worker. False when another worker holds it
    (or it was parked again since it was read)."""
    t = time.time() if now is None else now
    _run(
        db,
        "UPDATE review_deferrals SET claimed_by=?, claimed_at=? WHERE id=? AND epoch=? "
        "AND (claimed_by='' OR claimed_at < ?)",
        (token, t, entry.id, entry.epoch, t - CLAIM_TTL_SECONDS),
    )
    rows = _run(
        db,
        "SELECT claimed_by FROM review_deferrals WHERE id=? AND epoch=?",
        (entry.id, entry.epoch),
        fetch=True,
    )
    return bool(rows) and rows[0][0] == token


def renew_claim(db: Any, entry: Deferral, token: str, now: float | None = None) -> bool:
    """Refresh this worker's claim on a parked review. False when it no longer
    holds it (taken over, or parked again)."""
    _, n = _exec(
        db,
        "UPDATE review_deferrals SET claimed_at=? WHERE id=? AND epoch=? AND claimed_by=?",
        (time.time() if now is None else now, entry.id, entry.epoch, token),
    )
    return n > 0


def release_deferral(db: Any, entry: Deferral, token: str) -> None:
    """Give a claimed review back (it could not be started)."""
    _run(
        db,
        "UPDATE review_deferrals SET claimed_by='', claimed_at=0 "
        "WHERE id=? AND epoch=? AND claimed_by=?",
        (entry.id, entry.epoch, token),
    )


def has_deferral(
    db: Any,
    platform: str,
    owner: str,
    repo: str,
    pr_number: int,
    head_sha: str,
    now: float | None = None,
) -> bool:
    """True when this head of the PR still waits for a retry after a model
    outage (a row past its deadline is the worker's to expire, not a reason
    to skip the PR for ever)."""
    try:
        rows = _run(
            db,
            "SELECT 1 FROM review_deferrals WHERE platform=? AND owner=? AND repo=? "
            "AND pr_number=? AND head_sha=? AND expires_at>? LIMIT 1",
            (platform, owner, repo, int(pr_number), head_sha, time.time() if now is None else now),
            fetch=True,
        )
        return bool(rows)
    except Exception:  # noqa: BLE001
        return False


def clear_for_pr(db: Any, platform: str, owner: str, repo: str, pr_number: int) -> None:
    """Forget a PR's parked review (a review of it just succeeded)."""
    try:
        _run(
            db,
            "DELETE FROM review_deferrals WHERE platform=? AND owner=? AND repo=? AND pr_number=?",
            (platform, owner, repo, int(pr_number)),
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("review deferral clear failed: %s", type(exc).__name__)


# ── outage state (alert de-duplication) ─────────────────────────────────


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_state(db: Any) -> tuple[dict[str, Any], int]:
    """The shared outage state and its version (the compare-and-set token)."""
    _exec(
        db,
        "INSERT INTO llm_outage_state (id, state, version) VALUES (1, '{}', 0) "
        "ON CONFLICT (id) DO NOTHING",
    )
    rows, _ = _exec(db, "SELECT state, version FROM llm_outage_state WHERE id=1", fetch=True)
    raw, version = (rows[0][0], int(rows[0][1])) if rows else ("{}", 0)
    try:
        data = json.loads(raw) if raw else {}
    except ValueError:
        data = {}
    return (data if isinstance(data, dict) else {}), version


def load_state(db: Any) -> dict[str, Any]:
    try:
        return _read_state(db)[0]
    except Exception:  # noqa: BLE001
        return {}


def _swap_state(db: Any, version: int, state: dict[str, Any]) -> bool:
    """Write ``state`` only if nobody changed it since ``version`` was read."""
    _, n = _exec(
        db,
        "UPDATE llm_outage_state SET state=?, version=version+1 WHERE id=1 AND version=?",
        (json.dumps(state), version),
    )
    return n > 0


def _transition(
    db: Any, step: Callable[[dict[str, Any]], tuple[dict[str, Any], Any]], attempts: int = 8
) -> Any:
    """Read-modify-write the shared state atomically: ``step(state)`` returns
    ``(new_state, result)``; the result of the one writer that wins the
    compare-and-set is returned, so a transition (alert, recovery) happens once
    however many servers share the database."""
    for _ in range(attempts):
        state, version = _read_state(db)
        new_state, result = step(dict(state))
        if _swap_state(db, version, new_state):
            return result
    logger.warning("outage state update gave up after repeated conflicts")
    return None


def note_failure(
    db: Any,
    *,
    error_class: str,
    endpoints: list[str],
    threshold: int,
    now: float | None = None,
    probe_window: float = 0.0,
) -> dict[str, Any] | None:
    """Count one more failure. Returns the ``llm.outage`` payload exactly when
    the threshold is reached for the first time in this outage, else ``None``.

    ``probe_window`` (seconds, probes only): a failed probe within this long of
    the last counted one is the same round seen by another server and is not
    counted again, so the alert waits for the same number of rounds whatever
    the number of servers."""
    t = time.time() if now is None else now

    def step(state: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        if probe_window > 0:
            last = float(state.get("last_probe_failure_at") or 0)
            if t - last < probe_window:
                return state, None
            state["last_probe_failure_at"] = t
        failures = int(state.get("failures", 0) or 0) + 1
        state.update(
            failures=failures,
            since=state.get("since") or t,
            last_failure_at=t,
            error_class=error_class,
            endpoints=list(endpoints),
        )
        payload = None
        if failures >= threshold and not state.get("alerted"):
            state["alerted"] = True
            payload = {
                "since": _iso(float(state["since"])),
                "occurred_at": _iso(t),
                "failures": failures,
                "endpoints": list(endpoints),
                "error_class": error_class,
                "pending_reviews": count_deferrals(db),
            }
        return state, payload

    return _transition(db, step)


def note_success(db: Any, *, now: float | None = None) -> dict[str, Any] | None:
    """Reset the failure streak. Returns the ``llm.recovered`` payload when an
    alert had been sent for this outage (once), else ``None``."""
    t = time.time() if now is None else now

    def step(state: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        if not state:
            return state, None
        payload = None
        if state.get("alerted"):
            payload = {
                "since": _iso(float(state.get("since") or t)),
                "occurred_at": _iso(t),
                "failures": int(state.get("failures", 0) or 0),
                "endpoints": list(state.get("endpoints") or []),
                "error_class": str(state.get("error_class") or ""),
                "pending_reviews": count_deferrals(db),
            }
        return {}, payload

    return _transition(db, step)
