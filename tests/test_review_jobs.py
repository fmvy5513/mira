"""Durable review jobs: lifecycle, restart recovery, and the catch-up sweep."""

from __future__ import annotations

import pathlib
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from mira import review_job_runner as runner
from mira import review_jobs
from mira.config import JobsConfig, MiraConfig
from mira.dashboard.db import AppDatabase
from mira.models import OpenPRRef


@pytest.fixture
def db(tmp_path):
    database = AppDatabase(url=f"sqlite:///{tmp_path}/app.db", admin_password="admin")
    yield database
    database.close()


def _job(db, number=1, sha="a" * 40, **kw):
    return review_jobs.record_job(
        db, owner="o", repo="r", pr_number=number, head_sha=sha, installation_id=7, **kw
    )


def _status(db, job_id):
    job = review_jobs.get_job(db, job_id)
    assert job is not None
    return job.status


class TestLifecycle:
    def test_queued_running_done(self, db):
        jid = _job(db)
        assert _status(db, jid) == "queued"
        review_jobs.mark_running(db, jid)
        job = review_jobs.get_job(db, jid)
        assert (job.status, job.attempts) == ("running", 1)
        review_jobs.finish_job(db, jid)
        job = review_jobs.get_job(db, jid)
        assert job.status == "done" and job.error_code == "" and job.finished_at > 0

    def test_failed_stores_code_only(self, db):
        jid = _job(db)
        review_jobs.mark_running(db, jid)
        secret = "token ghp_SECRET leaked in message"
        review_jobs.finish_job(db, jid, RuntimeError(secret))
        job = review_jobs.get_job(db, jid)
        assert job.status == "failed"
        assert job.error_code == "RuntimeError"
        # No raw error text anywhere in the row.
        assert secret not in repr([getattr(job, s) for s in job.__slots__])
        rows = db._sqlite_conn.execute("SELECT * FROM review_jobs").fetchall()
        assert "SECRET" not in repr(rows)

    def test_same_sha_reuses_active_job(self, db):
        assert _job(db) == _job(db)

    def test_newer_sha_supersedes_older_active_jobs(self, db):
        old = _job(db, sha="a" * 40)
        review_jobs.mark_running(db, old)
        new = _job(db, sha="b" * 40)
        assert new != old
        assert _status(db, old) == "superseded"
        assert _status(db, new) == "queued"
        # A late finish of the superseded run must not overwrite its status.
        review_jobs.finish_job(db, old)
        assert _status(db, old) == "superseded"

    def test_other_pr_untouched(self, db):
        a = _job(db, number=1)
        _job(db, number=2, sha="c" * 40)
        assert _status(db, a) == "queued"

    def test_missing_sha_is_not_recorded(self, db):
        assert _job(db, sha="") is None

    def test_payload_helpers(self, db, monkeypatch):
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        payload: dict[str, Any] = {
            "installation": {"id": 3},
            "pull_request": {"number": 9, "title": "t", "head": {"sha": "d" * 40}},
            "repository": {"owner": {"login": "o"}, "name": "r"},
        }
        jid = review_jobs.begin_from_payload(payload)
        assert _status(db, jid) == "running"
        review_jobs.complete_job(jid)
        assert _status(db, jid) == "done"
        # A payload with no head SHA is simply not tracked.
        assert review_jobs.begin_from_payload({"pull_request": {"number": 1}}) is None

    def test_queued_before_ack_is_reused_by_the_handler(self, db, monkeypatch):
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        payload: dict[str, Any] = {
            "installation": {"id": 3},
            "pull_request": {"number": 9, "title": "t", "head": {"sha": "d" * 40}},
            "repository": {"owner": {"login": "o"}, "name": "r"},
        }
        queued = review_jobs.queue_from_payload(payload)
        assert _status(db, queued) == "queued"
        assert review_jobs.begin_from_payload(payload) == queued
        assert _status(db, queued) == "running"

    @pytest.mark.parametrize(
        ("result", "code"),
        [(None, "NOT_RUN"), (MagicMock(superseded=True), "HEAD_MOVED")],
    )
    def test_review_that_did_not_run_is_not_done(self, db, monkeypatch, result, code):
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        jid = _job(db)
        review_jobs.mark_running(db, jid)
        review_jobs.complete_job(jid, not_run=review_jobs.not_run_code(result))
        job = review_jobs.get_job(db, jid)
        assert (job.status, job.error_code) == ("superseded", code)
        assert not review_jobs.has_done_job(db, "o", "r", 1, "a" * 40)

    def test_a_real_review_is_done(self, db, monkeypatch):
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        jid = _job(db)
        review_jobs.complete_job(jid, not_run=review_jobs.not_run_code(MagicMock(superseded=False)))
        assert _status(db, jid) == "done"


# ── recovery ────────────────────────────────────────────────────────────


def _ref(number=1, sha="a" * 40, **kw):
    base = {
        "number": number,
        "title": "t",
        "body": "",
        "head_sha": sha,
        "author": "dev",
        "base_ref": "main",
        "head_ref": "feat",
        "url": f"https://github.com/o/r/pull/{number}",
        "updated_at": time.time(),
    }
    base.update(kw)
    return OpenPRRef(**base)


class FakeProvider:
    def __init__(self, open_pr=None, runs=(101,)):
        self.open_pr = open_pr
        self.runs = list(runs)
        self.finished: list[tuple[int, str, str]] = []
        self.listed: list[OpenPRRef] = []

    async def get_open_pr(self, owner, repo, number):
        return self.open_pr

    async def list_in_progress_check_runs(self, owner, repo, sha):
        return self.runs

    async def finish_check_run(self, pr_info, run_id, conclusion, *, title="", summary="", **_):
        self.finished.append((run_id, conclusion, summary))

    async def list_open_prs(self, owner, repo, limit=20):
        return self.listed


@pytest.fixture
def app_auth():
    auth = MagicMock()
    auth.get_bot_identity = AsyncMock(return_value="mira")
    return auth


class TestRecovery:
    async def test_resumes_recent_running_job_and_closes_old_check(self, db, app_auth, monkeypatch):
        jid = _job(db)
        review_jobs.mark_running(db, jid)
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        handler = AsyncMock()

        stats = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )

        assert stats["resumed"] == 1
        handler.assert_awaited_once()
        payload = handler.await_args.args[0]
        assert payload["pull_request"]["head"]["sha"] == "a" * 40
        assert payload["installation"]["id"] == 7
        # The dead run's check is closed before the new review starts its own.
        # Cancelled, not neutral: an unfinished review is not a passing check.
        assert provider.finished and provider.finished[0][1] == "cancelled"
        assert "review" in provider.finished[0][2]
        assert _status(db, jid) == "queued"  # the handler's begin marks it running

    async def test_superseded_head_is_abandoned_and_check_closed(self, db, app_auth, monkeypatch):
        jid = _job(db)
        provider = FakeProvider(open_pr=_ref(sha="b" * 40))  # PR moved on
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        handler = AsyncMock()

        stats = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )

        assert stats["abandoned"] == 1 and stats["resumed"] == 0
        handler.assert_not_awaited()
        assert _status(db, jid) == "abandoned"
        assert len(provider.finished) == 1

    async def test_closed_pr_is_abandoned(self, db, app_auth, monkeypatch):
        jid = _job(db)
        provider = FakeProvider(open_pr=None)
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        handler.assert_not_awaited()
        assert _status(db, jid) == "abandoned"
        assert provider.finished

    async def test_stale_job_not_resumed_but_check_closed(self, db, app_auth, monkeypatch):
        jid = _job(db)
        db._sqlite_conn.execute(
            "UPDATE review_jobs SET created_at=? WHERE id=?", (time.time() - 48 * 3600, jid)
        )
        db._sqlite_conn.commit()
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        handler.assert_not_awaited()
        assert _status(db, jid) == "abandoned"
        assert len(provider.finished) == 1

    async def test_already_reviewed_head_is_closed_not_rerun(self, db, app_auth, monkeypatch):
        jid = _job(db)
        db.set_last_reviewed_sha("o", "r", 1, "a" * 40)
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        handler.assert_not_awaited()
        assert _status(db, jid) == "done"

    async def test_retarget_job_resumes_as_full_review_on_reviewed_head(
        self, db, app_auth, monkeypatch
    ):
        # A PR moved to a new base keeps its head: that head is "already
        # reviewed" against the old base, yet the new-base diff is not.
        jid = _job(db, source=review_jobs.RETARGET_SOURCE)
        db.set_last_reviewed_sha("o", "r", 1, "a" * 40)
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        handler = AsyncMock()

        stats = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )

        assert stats["resumed"] == 1
        assert handler.await_args.kwargs == {"full_diff": True}
        job = review_jobs.get_job(db, jid)
        assert job is not None and job.source == review_jobs.RETARGET_SOURCE

    async def test_retarget_payload_marks_a_reused_active_job(self, db, monkeypatch):
        jid = _job(db)
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        payload = {
            "installation": {"id": 7},
            "repository": {"owner": {"login": "o"}, "name": "r"},
            "pull_request": {"number": 1, "title": "t", "head": {"sha": "a" * 40}},
        }
        assert review_jobs.begin_from_payload(payload, full_diff=True) == jid
        job = review_jobs.get_job(db, jid)
        assert job is not None and job.source == review_jobs.RETARGET_SOURCE
        assert job.status == "running"

    async def test_off_switch(self, db, app_auth, monkeypatch):
        jid = _job(db)
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(resume_on_startup=False), db=db, handler=handler
        )
        handler.assert_not_awaited()
        assert provider.finished == []
        # Not resumed, but no longer "active": the sweep may retry the head.
        job = review_jobs.get_job(db, jid)
        assert (job.status, job.error_code) == ("abandoned", "RESUME_OFF")
        assert not review_jobs.has_active_job(db, "o", "r", 1, "a" * 40)

    async def test_paused_since_is_not_resumed(self, db, app_auth, monkeypatch):
        jid = _job(db)
        provider = FakeProvider(open_pr=_ref(labels=["mira-paused"]))
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        handler = AsyncMock()
        stats = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        handler.assert_not_awaited()
        assert stats["abandoned"] == 1
        job = review_jobs.get_job(db, jid)
        assert (job.status, job.error_code) == ("abandoned", "NOT_RESUMED_PAUSED")

    async def test_unknown_labels_are_not_resumed(self, db, app_auth, monkeypatch):
        jid = _job(db)
        provider = FakeProvider(open_pr=_ref(labels_known=False))
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        handler.assert_not_awaited()
        assert review_jobs.get_job(db, jid).error_code == "NOT_RESUMED_LABELS_UNKNOWN"

    async def test_resume_uses_the_prs_own_visibility(self, db, app_auth, monkeypatch):
        _job(db)
        provider = FakeProvider(open_pr=_ref(private=False))
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        payload = handler.await_args.args[0]
        assert payload["repository"]["private"] is False

    async def test_job_closed_meanwhile_is_not_run(self, db, app_auth, monkeypatch):
        jid = _job(db)
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        real_requeue = review_jobs.requeue

        def closing_requeue(d, job_id, source):
            review_jobs.set_status(d, job_id, review_jobs.SUPERSEDED)
            return real_requeue(d, job_id, source)

        monkeypatch.setattr(review_jobs, "requeue", closing_requeue)
        handler = AsyncMock()
        stats = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        handler.assert_not_awaited()
        assert stats["resumed"] == 0
        assert _status(db, jid) == "superseded"


# ── sweep ───────────────────────────────────────────────────────────────


@pytest.fixture
def sweep_env(db, app_auth, monkeypatch):
    db.register_repo("o", "r", installation_id=7)
    provider = FakeProvider()
    monkeypatch.setattr(runner, "_provider", lambda *_: provider)
    handler = AsyncMock()

    async def run(refs, cfg=None):
        provider.listed = refs
        return await runner.sweep_once(
            app_auth, "mira", cfg=cfg or MiraConfig(), db=db, handler=handler, pause=0
        )

    return run, handler


class TestSweep:
    async def test_enqueues_pr_with_unreviewed_head(self, db, sweep_env):
        run, handler = sweep_env
        stats = await run([_ref()])
        assert stats["enqueued"] == 1
        handler.assert_awaited_once()
        job = review_jobs.list_active(db)[0]
        assert job.source == "sweep" and job.head_sha == "a" * 40

    async def test_skips_already_reviewed_head(self, db, sweep_env):
        run, handler = sweep_env
        db.set_last_reviewed_sha("o", "r", 1, "a" * 40)
        assert (await run([_ref()]))["enqueued"] == 0
        handler.assert_not_awaited()

    async def test_skips_head_with_done_job(self, db, sweep_env):
        run, handler = sweep_env
        jid = _job(db)
        review_jobs.finish_job(db, jid)
        assert (await run([_ref()]))["enqueued"] == 0

    async def test_skips_head_with_active_job(self, db, sweep_env):
        run, handler = sweep_env
        _job(db)
        assert (await run([_ref()]))["enqueued"] == 0
        handler.assert_not_awaited()

    async def test_skips_paused_pr(self, db, sweep_env):
        run, handler = sweep_env
        assert (await run([_ref(labels=["mira-paused"])]))["enqueued"] == 0

    async def test_skips_filtered_base_branch(self, db, sweep_env):
        run, handler = sweep_env
        cfg = MiraConfig()
        cfg.filter.allowed_base_branches = ["release/*"]
        assert (await run([_ref(base_ref="main")], cfg))["enqueued"] == 0
        assert (await run([_ref(base_ref="release/1")], cfg))["enqueued"] == 1

    async def test_skips_filtered_author_and_ignore_marker(self, db, sweep_env):
        run, handler = sweep_env
        cfg = MiraConfig()
        cfg.filter.blocked_authors = ["dev"]
        assert (await run([_ref()], cfg))["enqueued"] == 0
        assert (await run([_ref(author="x", body="@mira ignore")]))["enqueued"] == 0

    async def test_author_filters_skip_because_the_pusher_is_unknown(self, db, sweep_env):
        # The webhook filters on the pusher, which a listed PR does not carry.
        run, handler = sweep_env
        cfg = MiraConfig()
        cfg.filter.allowed_authors = ["dev"]
        assert (await run([_ref(author="dev")], cfg))["enqueued"] == 0
        handler.assert_not_awaited()

    async def test_unknown_labels_skip(self, db, sweep_env):
        run, handler = sweep_env
        assert (await run([_ref(labels_known=False)]))["enqueued"] == 0

    async def test_synchronize_off_skips_a_pushed_head(self, db, sweep_env):
        run, handler = sweep_env
        cfg = MiraConfig()
        cfg.review.review_on_synchronize = False
        # An earlier job for another head: this head came from a push.
        old = _job(db, sha="b" * 40)
        review_jobs.finish_job(db, old, RuntimeError("x"))
        assert (await run([_ref()], cfg))["enqueued"] == 0

    async def test_synchronize_off_still_reviews_the_opening_head(self, db, sweep_env):
        run, handler = sweep_env
        cfg = MiraConfig()
        cfg.review.review_on_synchronize = False
        assert (await run([_ref()], cfg))["enqueued"] == 1

    async def test_sweep_uses_the_prs_own_visibility(self, db, sweep_env):
        run, handler = sweep_env
        await run([_ref(private=False)])
        assert handler.await_args.args[0]["repository"]["private"] is False

    async def test_old_pr_is_not_swept(self, db, sweep_env):
        run, handler = sweep_env
        old = _ref(updated_at=time.time() - 10 * 86400)
        assert (await run([old]))["enqueued"] == 0

    async def test_bounded_per_sweep(self, db, sweep_env):
        run, handler = sweep_env
        cfg = MiraConfig(jobs=JobsConfig(sweep_max_prs=2))
        refs = [_ref(number=n, sha=f"{n:040d}") for n in range(1, 6)]
        assert (await run(refs, cfg))["enqueued"] == 2

    async def test_gives_up_after_repeated_failures(self, db, sweep_env):
        run, handler = sweep_env
        for _ in range(3):
            jid = _job(db)
            review_jobs.finish_job(db, jid, RuntimeError("x"))
        assert (await run([_ref()]))["enqueued"] == 0

    async def test_draft_follows_webhook_path_and_is_reviewed(self, db, sweep_env):
        # The webhook path does not skip drafts, so neither does the sweep.
        run, handler = sweep_env
        assert (await run([_ref(draft=True)]))["enqueued"] == 1


# ── provider + webhook details ─────────────────────────────────────────


def _gh_pr(labels_error: bool = False, private: object = True) -> MagicMock:
    pr = MagicMock()
    pr.number = 4
    pr.title = "t"
    pr.body = ""
    pr.head.sha = "e" * 40
    pr.head.ref = "feat"
    pr.base.ref = "main"
    pr.base.repo.private = private
    pr.user.login = "dev"
    pr.draft = False
    pr.html_url = "https://github.com/o/r/pull/4"
    pr.updated_at = None
    if labels_error:
        type(pr).labels = property(lambda _self: (_ for _ in ()).throw(RuntimeError("boom")))
    else:
        pr.labels = []
    return pr


def test_open_pr_ref_reports_unreadable_labels_as_unknown() -> None:
    from mira.providers.github import _open_pr_ref

    ref = _open_pr_ref(_gh_pr(labels_error=True))
    assert ref.labels == [] and ref.labels_known is False
    ok = _open_pr_ref(_gh_pr())
    assert ok.labels_known is True


def test_open_pr_ref_carries_the_repo_visibility() -> None:
    from mira.providers.github import _open_pr_ref

    assert _open_pr_ref(_gh_pr(private=False)).private is False
    assert _open_pr_ref(_gh_pr(private=True)).private is True
    assert _open_pr_ref(_gh_pr(private="?")).private is None


def test_webhook_source_has_no_control_characters() -> None:
    # A literal TAB/BACKSPACE once replaced "\t" and "\b" in the ignore-marker
    # regex, so "@mira ignore" stopped matching when a retry re-checked the PR.
    import mira.platforms.github.webhook as webhook

    text = pathlib.Path(webhook.__file__).read_text(encoding="utf-8")
    assert "\x08" not in text
    assert "\t" not in text
