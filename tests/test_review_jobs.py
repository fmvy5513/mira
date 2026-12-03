"""Durable review jobs: lifecycle, restart recovery, and the catch-up sweep."""

from __future__ import annotations

import os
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

    def test_other_head_is_left_to_its_own_handler(self, db):
        # Deliveries arrive out of order: recording one head must not close
        # another head's job. Each handler checks the PR head itself.
        old = _job(db, sha="a" * 40)
        review_jobs.mark_running(db, old)
        new = _job(db, sha="b" * 40)
        assert new != old
        assert _status(db, old) == "running"
        assert _status(db, new) == "queued"

    def test_superseded_status_survives_a_late_finish(self, db):
        old = _job(db)
        review_jobs.mark_running(db, old)
        retarget = _job(db, source=review_jobs.RETARGET_SOURCE)
        assert retarget != old
        assert _status(db, old) == "superseded"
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
        self.start = 0.0  # every run started long ago
        self.whole = True
        self.finished: list[tuple[int, str, str]] = []
        self.listed: list[OpenPRRef] = []
        self.cutoffs: list[float | None] = []
        self.completed: set[int] = set()

    async def get_open_pr(self, owner, repo, number):
        return self.open_pr

    async def list_check_run_starts(self, owner, repo, sha):
        self.cutoffs.append(None)
        return [(r, self.start) for r in self.runs], self.whole

    async def finish_check_run(self, pr_info, run_id, conclusion, *, title="", summary="", **_):
        self.finished.append((run_id, conclusion, summary))

    async def check_run_in_progress(self, owner, repo, run_id):
        return run_id not in self.completed

    async def list_open_prs(self, owner, repo, limit=20):
        return self.listed


@pytest.fixture(autouse=True)
def _no_deploy_grace(monkeypatch):
    # Rows in these tests are left by "a dead process" that is gone at once.
    monkeypatch.setattr(review_jobs, "TAKEOVER_GRACE_SECONDS", 0.0)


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

    @pytest.mark.parametrize(
        "source,push,expected",
        [
            (review_jobs.RETARGET_SOURCE, True, False),
            ("webhook", True, True),
            ("webhook", False, False),
            (review_jobs.SWEEP_SOURCE, False, False),
            (review_jobs.SWEEP_SOURCE, True, True),
        ],
    )
    async def test_recovery_reports_the_original_trigger(
        self, db, app_auth, monkeypatch, source, push, expected
    ):
        jid = _job(db, source=source, push_triggered=push)
        review_jobs.mark_running(db, jid)
        monkeypatch.setattr(runner, "_provider", lambda *_: FakeProvider(open_pr=_ref()))
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        # The trigger the row stored; a retarget was never a push.
        assert handler.await_args.kwargs.get("push_triggered") is expected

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
        assert handler.await_args.kwargs == {
            "full_diff": True,
            "job_id": jid,
            "push_triggered": False,
        }
        job = review_jobs.get_job(db, jid)
        assert job is not None and job.source == review_jobs.RETARGET_SOURCE

    async def test_retarget_gets_its_own_row(self, db, monkeypatch):
        # The plain review may already hold the old-base diff and finish its
        # row first: the retarget must not depend on that row.
        jid = _job(db)
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        payload = {
            "installation": {"id": 7},
            "sender": {"login": "boss"},
            "repository": {"owner": {"login": "o"}, "name": "r"},
            "pull_request": {"number": 1, "title": "t", "head": {"sha": "a" * 40}},
        }
        rid = review_jobs.begin_from_payload(payload, full_diff=True)
        assert rid != jid
        assert _status(db, jid) == "superseded"
        job = review_jobs.get_job(db, rid)
        assert (job.source, job.status, job.sender) == (
            review_jobs.RETARGET_SOURCE,
            "running",
            "boss",
        )
        # A redelivered retarget reuses the retarget row.
        assert review_jobs.queue_from_payload(payload, full_diff=True) == rid

    async def test_off_switch(self, db, app_auth, monkeypatch):
        jid = _job(db)
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        monkeypatch.setattr(
            runner, "load_config", lambda **_: MiraConfig(jobs=JobsConfig(resume_on_startup=False))
        )
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(resume_on_startup=False), db=db, handler=handler
        )
        handler.assert_not_awaited()
        # Nothing will look at the row again: its check is closed now.
        assert [f[1] for f in provider.finished] == ["cancelled"]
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

        def closing_requeue(d, job_id, source, left_before=None, **kw):
            review_jobs.set_status(d, job_id, review_jobs.SUPERSEDED)
            return real_requeue(d, job_id, source, left_before, **kw)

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

    async def test_synchronize_off_retries_an_accepted_opening_head(self, db, sweep_env):
        run, handler = sweep_env
        cfg = MiraConfig()
        cfg.review.review_on_synchronize = False
        # The "opened" event was accepted for this head and its review failed.
        jid = _job(db)
        review_jobs.finish_job(db, jid, RuntimeError("x"))
        assert (await run([_ref()], cfg))["enqueued"] == 1

    async def test_synchronize_off_skips_a_head_of_unknown_origin(self, db, sweep_env):
        # No history at all: a missed "opened" delivery and an ignored push
        # look the same, so the sweep does not guess.
        run, handler = sweep_env
        cfg = MiraConfig()
        cfg.review.review_on_synchronize = False
        assert (await run([_ref()], cfg))["enqueued"] == 0

    async def test_sweep_job_is_not_evidence_of_the_opening_head(self, db, sweep_env):
        run, handler = sweep_env
        cfg = MiraConfig()
        cfg.review.review_on_synchronize = False
        jid = _job(db, source="sweep")
        review_jobs.finish_job(db, jid, RuntimeError("x"))
        assert (await run([_ref()], cfg))["enqueued"] == 0

    async def test_sweep_hands_its_job_to_the_handler(self, db, sweep_env):
        run, handler = sweep_env
        await run([_ref()])
        jid = handler.await_args.kwargs["job_id"]
        assert review_jobs.get_job(db, jid).source == "sweep"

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


# ── follow-up: claim, persistence, sender, recovery timing ─────────────


def _pr_payload(sha="d" * 40, sender="dev"):
    return {
        "installation": {"id": 3},
        "sender": {"login": sender},
        "pull_request": {"number": 9, "title": "t", "head": {"sha": sha}},
        "repository": {"owner": {"login": "o"}, "name": "r"},
    }


class TestClaim:
    def test_only_one_handler_claims_a_queued_job(self, db):
        jid = _job(db)
        assert review_jobs.claim_job(db, jid) == review_jobs.CLAIMED
        assert _status(db, jid) == "running"
        # A duplicate delivery's handler finds it running: it may review,
        # but it does not own the row.
        assert review_jobs.claim_job(db, jid) == review_jobs.SHARED

    def test_a_superseded_job_is_not_claimed(self, db):
        jid = _job(db)
        review_jobs.set_status(db, jid, review_jobs.SUPERSEDED)
        assert review_jobs.claim_job(db, jid) == review_jobs.CLOSED

    def test_delayed_older_delivery_does_not_close_the_current_head(self, db, monkeypatch):
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        # B (the current head) is queued first; a delayed delivery for its
        # predecessor A arrives after it.
        b = review_jobs.queue_from_payload(_pr_payload("b" * 40))
        a = review_jobs.queue_from_payload(_pr_payload("a" * 40))
        assert _status(db, b) == "queued"
        assert review_jobs.start_from_payload(_pr_payload("b" * 40), job_id=b) == (
            b,
            review_jobs.CLAIMED,
        )
        # A's own handler claims A; the engine then finds the head moved.
        assert review_jobs.start_from_payload(_pr_payload("a" * 40), job_id=a) == (
            a,
            review_jobs.CLAIMED,
        )
        assert _status(db, b) == "running"

    def test_sender_is_stored(self, db, monkeypatch):
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        jid = review_jobs.queue_from_payload(_pr_payload(sender="boss"))
        assert review_jobs.get_job(db, jid).sender == "boss"

    def test_old_table_gains_the_sender_column(self, tmp_path):
        import sqlite3

        path = tmp_path / "old.db"
        conn = sqlite3.connect(path)
        conn.executescript(
            review_jobs._SQLITE_DDL.replace("    sender TEXT NOT NULL DEFAULT '',\n", "")
        )
        conn.commit()
        conn.close()
        database = AppDatabase(url=f"sqlite:///{path}", admin_password="admin")
        try:
            jid = _job(database, sender="x")
            assert review_jobs.get_job(database, jid).sender == "x"
        finally:
            database.close()


class TestPersistBeforeAck:
    def test_failed_write_raises(self, db, monkeypatch):
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)

        def boom(*_a, **_k):
            raise RuntimeError("db down")

        monkeypatch.setattr(review_jobs, "_insert", boom)
        with pytest.raises(review_jobs.JobPersistError):
            review_jobs.queue_from_payload(_pr_payload())

    def test_no_head_is_not_an_error(self, db, monkeypatch):
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        assert review_jobs.queue_from_payload({"pull_request": {"number": 1}}) is None

    async def test_dispatch_does_not_acknowledge_an_unsaved_job(self, monkeypatch):
        from mira.platforms.github import webhook

        def boom(*_a, **_k):
            raise review_jobs.JobPersistError("x")

        monkeypatch.setattr(review_jobs, "queue_from_payload", boom)
        monkeypatch.setattr(webhook, "load_config", MiraConfig)
        auth = MagicMock()
        auth.get_bot_identity = AsyncMock(return_value="mira")
        tasks = MagicMock()
        payload = {
            "action": "opened",
            "sender": {"login": "dev"},
            "pull_request": {"number": 9, "head": {"sha": "d" * 40}, "base": {"ref": "main"}},
            "repository": {"owner": {"login": "o"}, "name": "r"},
        }
        status = await webhook.dispatch_github_event("pull_request", payload, auth, "mira", tasks)
        assert status == "unavailable"
        scheduled = [c.args[0] for c in tasks.add_task.call_args_list]
        assert webhook.handle_pull_request not in scheduled

    def test_unavailable_is_not_a_2xx(self):
        from mira.platforms.server import _json_status

        assert _json_status("unavailable").status_code == 503
        assert _json_status("processing").status_code == 200


class _PerPRProvider(FakeProvider):
    def __init__(self, refs):
        super().__init__()
        self.refs = refs

    async def get_open_pr(self, owner, repo, number):
        return self.refs.get(number)


class TestRecoveryFollowups:
    async def test_policy_is_rechecked_right_before_each_review(self, db, app_auth, monkeypatch):
        first = _job(db, number=1, sha="a" * 40)
        second = _job(db, number=2, sha="b" * 40)
        provider = _PerPRProvider({1: _ref(1, "a" * 40), 2: _ref(2, "b" * 40)})
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)

        async def first_review(payload, *_a, **_k):
            # While the first resumed review runs, PR 2 opts out.
            provider.refs[2] = _ref(2, "b" * 40, body="@mira ignore")

        handler = AsyncMock(side_effect=first_review)
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        assert handler.await_count == 1
        assert handler.await_args.kwargs["job_id"] == first
        job = review_jobs.get_job(db, second)
        assert (job.status, job.error_code) == ("abandoned", "NOT_RESUMED_IGNORED")

    def _filters(self, monkeypatch, **kw):
        cfg = MiraConfig()
        for k, v in kw.items():
            setattr(cfg.filter, k, v)
        monkeypatch.setattr(runner, "load_config", lambda **_: cfg)

    async def test_author_filter_uses_the_stored_sender(self, db, app_auth, monkeypatch):
        # A maintainer on the allow list pushed to someone else's PR.
        self._filters(monkeypatch, allowed_authors=["boss"])
        _job(db, sender="boss")
        provider = FakeProvider(open_pr=_ref(author="dev"))
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        handler = AsyncMock()
        stats = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        assert stats["resumed"] == 1
        assert handler.await_args.args[0]["sender"]["login"] == "boss"

    async def test_blocked_sender_is_not_resumed(self, db, app_auth, monkeypatch):
        self._filters(monkeypatch, blocked_authors=["bad"])
        jid = _job(db, sender="bad")
        provider = FakeProvider(open_pr=_ref(author="dev"))
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        handler.assert_not_awaited()
        assert review_jobs.get_job(db, jid).error_code == "NOT_RESUMED_AUTHOR_FILTERED"

    async def test_unknown_sender_with_filters_is_not_resumed(self, db, app_auth, monkeypatch):
        self._filters(monkeypatch, allowed_authors=["dev"])
        jid = _job(db)  # a row written before the sender was stored
        provider = FakeProvider(open_pr=_ref(author="dev"))
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        handler.assert_not_awaited()
        assert review_jobs.get_job(db, jid).error_code == "NOT_RESUMED_SENDER_UNKNOWN"


class TestReviewRound3:
    def test_event_takes_over_a_sweep_row(self, db):
        jid = _job(db, source=review_jobs.SWEEP_SOURCE)
        assert not review_jobs.has_accepted_job_for_head(db, "o", "r", 1, "a" * 40)
        assert _job(db, source="webhook", sender="boss") == jid
        job = review_jobs.get_job(db, jid)
        assert (job.source, job.sender) == ("webhook", "boss")
        assert review_jobs.has_accepted_job_for_head(db, "o", "r", 1, "a" * 40)

    def test_failed_insert_supersedes_nothing(self, db, monkeypatch):
        old = _job(db)

        def boom(*_a, **_k):
            raise RuntimeError("db down")

        monkeypatch.setattr(review_jobs, "_insert", boom)
        with pytest.raises(review_jobs.JobPersistError):
            _job(db, source=review_jobs.RETARGET_SOURCE, strict=True)
        assert _status(db, old) == "queued"

    def test_requeue_leaves_a_row_claimed_after_startup(self, db):
        jid = _job(db)
        startup = time.time() - 60
        review_jobs.mark_running(db, jid)  # a live handler claimed it now
        assert not review_jobs.requeue(db, jid, "resume", left_before=startup)
        assert _status(db, jid) == "running"
        assert review_jobs.requeue(db, jid, "resume", left_before=time.time() + 1)

    async def test_resumed_sweep_row_stays_a_sweep_row(self, db, app_auth, monkeypatch):
        jid = _job(db, source=review_jobs.SWEEP_SOURCE)
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        handler.assert_awaited_once()
        assert review_jobs.get_job(db, jid).source == review_jobs.SWEEP_SOURCE
        assert not review_jobs.has_accepted_job_for_head(db, "o", "r", 1, "a" * 40)

    async def test_a_failed_pr_lookup_defers_the_job(self, db, app_auth, monkeypatch):
        # A transient GitHub error must not drop a retarget review the sweep
        # cannot redo: the job waits for a pass whose lookup answers.
        jid = _job(db, source=review_jobs.RETARGET_SOURCE)
        db.set_last_reviewed_sha("o", "r", 1, "a" * 40)
        lookups = {"n": 0}

        class Flaky(FakeProvider):
            async def get_open_pr(self, owner, repo, number):
                lookups["n"] += 1
                if lookups["n"] == 1:
                    raise RuntimeError("github down")
                return self.open_pr

        monkeypatch.setattr(runner, "_provider", lambda *_: Flaky(open_pr=_ref()))
        handler = AsyncMock()
        cutoff = time.time()
        stats = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler, cutoff=cutoff
        )
        handler.assert_not_awaited()
        assert stats["deferred"] == 1
        assert _status(db, jid) == "queued"
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler, cutoff=cutoff
        )
        handler.assert_awaited_once()
        assert handler.await_args.kwargs["full_diff"] is True

    async def test_a_sweep_job_is_not_resumed_once_synchronize_reviews_are_off(
        self, db, app_auth, monkeypatch
    ):
        jid = _job(db, source=review_jobs.SWEEP_SOURCE)
        monkeypatch.setattr(runner, "_provider", lambda *_: FakeProvider(open_pr=_ref()))
        cfg = MiraConfig()
        cfg.review.review_on_synchronize = False
        monkeypatch.setattr(runner, "load_config", lambda **_: cfg)
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        handler.assert_not_awaited()
        job = review_jobs.get_job(db, jid)
        assert (job.status, job.error_code) == ("abandoned", "NOT_RESUMED_SYNCHRONIZE_OFF")

    async def test_an_opened_job_resumes_but_a_push_job_does_not_with_pushes_off(
        self, db, app_auth, monkeypatch
    ):
        opened = _job(db, number=1, push_triggered=False)
        pushed = _job(db, number=2, push_triggered=True)
        class Both(FakeProvider):
            async def get_open_pr(self, owner, repo, number):
                return _ref(number=number)

        monkeypatch.setattr(runner, "_provider", lambda *_: Both(open_pr=_ref()))
        cfg = MiraConfig()
        cfg.review.review_on_synchronize = False
        monkeypatch.setattr(runner, "load_config", lambda **_: cfg)
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        handler.assert_awaited_once()
        assert handler.await_args.kwargs["job_id"] == opened
        assert handler.await_args.kwargs["push_triggered"] is False
        job = review_jobs.get_job(db, pushed)
        assert (job.status, job.error_code) == ("abandoned", "NOT_RESUMED_SYNCHRONIZE_OFF")

    def test_a_row_from_before_the_column_reads_as_a_push(self, db):
        jid = _job(db)
        db._sqlite_conn.execute("ALTER TABLE review_jobs DROP COLUMN push_triggered")
        db._sqlite_conn.commit()
        db._review_jobs_ready = False
        job = review_jobs.get_job(db, jid)  # _ensure adds the column back
        assert job is not None and job.push_triggered == 1

    def test_the_payload_action_decides_the_stored_trigger(self, db, monkeypatch):
        import mira.platforms.index_handlers as ih

        monkeypatch.setattr(ih, "_get_app_db", lambda: db)
        for action, number, expected in [
            ("opened", 1, 0),
            ("reopened", 2, 0),
            ("ready_for_review", 3, 0),
            ("synchronize", 4, 1),
        ]:
            payload = runner.build_payload(_ref(number=number), "o", "r", 7, False)
            payload["action"] = action
            jid = review_jobs.queue_from_payload(payload)
            job = review_jobs.get_job(db, jid)
            assert job.push_triggered == expected, action

    async def test_a_sweep_head_no_event_accepted_is_gated_on_pushes_when_recovered(
        self, db, app_auth, monkeypatch
    ):
        # Swept while synchronize reviews were on; turned off before recovery.
        db.register_repo("o", "r", installation_id=7)
        provider = FakeProvider(open_pr=_ref())
        provider.listed = [_ref()]
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        handler = AsyncMock()
        await runner.sweep_once(app_auth, "mira", cfg=MiraConfig(), db=db, handler=handler, pause=0)
        assert handler.await_args.kwargs["push_triggered"] is True
        jid = handler.await_args.kwargs["job_id"]
        assert review_jobs.get_job(db, jid).push_triggered == 1
        cfg = MiraConfig()
        cfg.review.review_on_synchronize = False
        monkeypatch.setattr(runner, "load_config", lambda **_: cfg)
        resumed = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=resumed
        )
        resumed.assert_not_awaited()
        job = review_jobs.get_job(db, jid)
        assert (job.status, job.error_code) == ("abandoned", "NOT_RESUMED_SYNCHRONIZE_OFF")

    async def test_a_sweep_head_an_event_accepted_is_not_a_push_job(
        self, db, app_auth, monkeypatch
    ):
        db.register_repo("o", "r", installation_id=7)
        review_jobs.finish_job(db, _job(db), RuntimeError("x"))  # accepted, failed
        provider = FakeProvider(open_pr=_ref())
        provider.listed = [_ref()]
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        handler = AsyncMock()
        await runner.sweep_once(app_auth, "mira", cfg=MiraConfig(), db=db, handler=handler, pause=0)
        assert handler.await_args.kwargs["push_triggered"] is False
        jid = handler.await_args.kwargs["job_id"]
        assert review_jobs.get_job(db, jid).push_triggered == 0

    async def test_a_sweep_job_for_an_accepted_head_still_resumes(self, db, app_auth, monkeypatch):
        accepted = _job(db)  # an event accepted this head
        review_jobs.set_status(db, accepted, review_jobs.FAILED)
        _job(db, source=review_jobs.SWEEP_SOURCE)
        monkeypatch.setattr(runner, "_provider", lambda *_: FakeProvider(open_pr=_ref()))
        cfg = MiraConfig()
        cfg.review.review_on_synchronize = False
        monkeypatch.setattr(runner, "load_config", lambda **_: cfg)
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        handler.assert_awaited_once()

    async def test_a_lost_requeue_keeps_recovery_pending(self, db, app_auth, monkeypatch):
        jid = _job(db)
        monkeypatch.setattr(runner, "_provider", lambda *_: FakeProvider(open_pr=_ref()))
        # The version check loses to a touch that claimed nothing.
        monkeypatch.setattr(review_jobs, "requeue", lambda *a, **k: 0.0)
        handler = AsyncMock()
        stats = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        handler.assert_not_awaited()
        assert _status(db, jid) == "queued"
        assert stats.get("incomplete") == 1

    async def test_the_attempts_own_check_is_cancelled_whenever_it_started(
        self, db, app_auth, monkeypatch
    ):
        jid = _job(db)
        review_jobs.mark_running(db, jid)
        db._sqlite_conn.execute("UPDATE review_jobs SET check_run_id=7 WHERE id=?", (jid,))
        db._sqlite_conn.commit()
        later = review_jobs.PROCESS_STARTED + 2

        class Grace(FakeProvider):
            async def list_check_run_starts(self, owner, repo, sha):
                # 7: the outgoing worker's, opened during the grace period;
                # 8: a live review's of the same head.
                return [(7, later), (8, later)], True

        provider = Grace(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=AsyncMock()
        )
        assert [f[0] for f in provider.finished] == [7]

    async def test_whole_listed_cleanup_not_left_open_by_the_own_check(
        self, db, app_auth, monkeypatch
    ):
        jid = _job(db)
        review_jobs.mark_running(db, jid)
        db._sqlite_conn.execute("UPDATE review_jobs SET check_run_id=7 WHERE id=?", (jid,))
        db._sqlite_conn.commit()
        second = float(int(review_jobs.PROCESS_STARTED))

        class Own(FakeProvider):
            async def list_check_run_starts(self, owner, repo, sha):
                return [(7, second)], True

        provider = Own(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(resume_on_startup=False), db=db, handler=AsyncMock()
        )
        assert [f[0] for f in provider.finished] == [7]
        assert review_jobs.get_job(db, jid).check_open_before == 0


class TestLostRequeueKeepsOldCheck:
    async def test_a_takeover_during_recovery_keeps_only_the_old_check(
        self, db, app_auth, monkeypatch
    ):
        jid = _job(db)
        review_jobs.mark_running(db, jid)
        db._sqlite_conn.execute("UPDATE review_jobs SET check_run_id=7 WHERE id=?", (jid,))
        db._sqlite_conn.commit()
        later = review_jobs.PROCESS_STARTED + 2
        fail = {"on": True}

        class Flaky(FakeProvider):
            async def list_check_run_starts(self, owner, repo, sha):
                return [(7, later), (9, later + 5)], True

            async def finish_check_run(self, pr_info, run_id, conclusion, **kw):
                if fail["on"]:
                    raise RuntimeError("github down")
                await super().finish_check_run(pr_info, run_id, conclusion, **kw)

        provider = Flaky(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        real_requeue = review_jobs.requeue

        def taken(*a, **k):
            # A webhook takes the row first and records its own check 9.
            db._sqlite_conn.execute(
                "UPDATE review_jobs SET check_run_id=9, updated_at=updated_at+1 WHERE id=?",
                (jid,),
            )
            db._sqlite_conn.commit()
            return real_requeue(*a, **k)

        monkeypatch.setattr(review_jobs, "requeue", taken)
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        handler.assert_not_awaited()
        job = review_jobs.get_job(db, jid)
        assert job.status == "running" and job.check_run_id == 9
        assert job.check_open_before > 0 and review_jobs.open_check_ids(job) == {7}
        review_jobs.finish_job(db, jid)
        fail["on"] = False
        await runner._retry_open_checks(app_auth, "mira", db, {"checks_closed": 0})
        assert [f[0] for f in provider.finished] == [7]

    def test_remember_open_check_never_copies_the_current_check(self, db):
        jid = _job(db)
        db._sqlite_conn.execute("UPDATE review_jobs SET check_run_id=9 WHERE id=?", (jid,))
        db._sqlite_conn.commit()
        review_jobs.remember_open_check(db, jid, 50.0, 7)
        review_jobs.remember_open_check(db, jid, 40.0, 0)
        job = review_jobs.get_job(db, jid)
        assert job.check_open_before == 50.0 and review_jobs.open_check_ids(job) == {7}


class TestDeferJob:
    def test_an_owned_job_goes_back_to_the_queue_with_its_source(self, db, monkeypatch):
        jid = _job(db)
        db._sqlite_conn.execute("UPDATE review_jobs SET source='retarget' WHERE id=?", (jid,))
        db._sqlite_conn.commit()
        assert review_jobs.claim_job(db, jid) == review_jobs.CLAIMED
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        assert review_jobs.defer_job(jid)
        job = review_jobs.get_job(db, jid)
        assert job.status == "queued" and job.source == "retarget"
        assert job.error_code == review_jobs.DEFERRED_CODE
        assert set(review_jobs.list_deferred(db)) == {jid}

    def test_a_takeover_since_the_claim_is_not_deferred(self, db, monkeypatch):
        jid = _job(db)
        assert review_jobs.claim_job(db, jid) == review_jobs.CLAIMED
        # A newer process takes the running row over (its own started_at).
        db._sqlite_conn.execute("UPDATE review_jobs SET started_at=started_at+1 WHERE id=?", (jid,))
        db._sqlite_conn.commit()
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        assert not review_jobs.defer_job(jid)
        assert _status(db, jid) == "running"

    def test_an_unclaimed_row_is_deferred_only_as_it_was(self, db, monkeypatch):
        jid = _job(db)
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        tried = time.time()
        time.sleep(0.01)
        _job(db)  # a redelivery reuses (touches) the queued row
        assert not review_jobs.defer_job(jid, unclaimed_since=tried)
        assert review_jobs.defer_job(jid, unclaimed_since=time.time())
        assert set(review_jobs.list_deferred(db)) == {jid}

    def test_a_closed_job_stays_closed(self, db, monkeypatch):
        jid = _job(db)
        assert review_jobs.claim_job(db, jid) == review_jobs.CLAIMED
        review_jobs.finish_job(db, jid)
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        assert not review_jobs.defer_job(jid)
        assert _status(db, jid) == "done"


class TestDeferredRetryGuards:
    def test_a_failed_deferral_write_is_retried(self, db, monkeypatch):
        jid = _job(db)
        assert review_jobs.claim_job(db, jid) == review_jobs.CLAIMED

        def broken():
            raise RuntimeError("db down")

        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", broken)
        assert not review_jobs.defer_job(jid)
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        review_jobs.retry_deferrals()
        assert set(review_jobs.list_deferred(db)) == {jid}
        assert not review_jobs._defer_retries

    async def test_a_row_claimed_after_listing_is_left_to_its_handler(
        self, db, app_auth, monkeypatch
    ):
        jid = _job(db)
        assert review_jobs.claim_job(db, jid) == review_jobs.CLAIMED
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        assert review_jobs.defer_job(jid)
        listed = review_jobs.list_deferred(db)
        # A redelivery claims it and records its own check before the pass.
        assert review_jobs.claim_job(db, jid) == review_jobs.CLAIMED
        db._sqlite_conn.execute("UPDATE review_jobs SET check_run_id=9 WHERE id=?", (jid,))
        db._sqlite_conn.commit()
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth,
            "mira",
            cfg=JobsConfig(),
            db=db,
            handler=handler,
            cutoff=time.time(),
            only_ids=listed,
        )
        handler.assert_not_awaited()
        assert provider.finished == []
        assert _status(db, jid) == "running"

    async def test_unknown_live_visibility_keeps_the_job_deferred(self, db, app_auth, monkeypatch):
        jid = _job(db)
        assert review_jobs.claim_job(db, jid) == review_jobs.CLAIMED
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        assert review_jobs.defer_job(jid)
        ref = _ref()
        ref.private = None
        monkeypatch.setattr(runner, "_provider", lambda *_: FakeProvider(open_pr=ref))
        handler = AsyncMock()
        stats = await runner.recover_interrupted_jobs(
            app_auth,
            "mira",
            cfg=JobsConfig(),
            db=db,
            handler=handler,
            cutoff=time.time(),
            only_ids=review_jobs.list_deferred(db),
        )
        handler.assert_not_awaited()
        assert stats["deferred"] == 1
        assert set(review_jobs.list_deferred(db)) == {jid}


class TestDeferredCleanupAndVisibility:
    async def test_a_failed_targeted_cleanup_is_retried_by_exact_id(
        self, db, app_auth, monkeypatch
    ):
        jid = _job(db)
        assert review_jobs.claim_job(db, jid) == review_jobs.CLAIMED
        db._sqlite_conn.execute("UPDATE review_jobs SET check_run_id=7 WHERE id=?", (jid,))
        db._sqlite_conn.commit()
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        assert review_jobs.defer_job(jid)
        fail = {"on": True}

        class Flaky(FakeProvider):
            async def finish_check_run(self, pr_info, run_id, conclusion, **kw):
                if fail["on"]:
                    raise RuntimeError("github down")
                await super().finish_check_run(pr_info, run_id, conclusion, **kw)

        # 9 is another run on the commit, started long ago: not this job's.
        provider = Flaky(open_pr=None, runs=(7, 9))
        provider.start = 1000.0
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth,
            "mira",
            cfg=JobsConfig(),
            db=db,
            handler=handler,
            cutoff=time.time(),
            only_ids=review_jobs.list_deferred(db),
        )
        handler.assert_not_awaited()
        job = review_jobs.get_job(db, jid)
        assert job.status == "abandoned"  # the PR is gone: retired
        assert job.check_open_before == review_jobs.ID_ONLY_CLEANUP
        assert review_jobs.open_check_ids(job) == {7}
        fail["on"] = False
        await runner._retry_open_checks(app_auth, "mira", db, {"checks_closed": 0})
        assert [f[0] for f in provider.finished] == [7]
        assert review_jobs.get_job(db, jid).check_open_before == 0

    async def test_startup_recovery_keeps_a_deferred_job_on_unknown_visibility(
        self, db, app_auth, monkeypatch
    ):
        jid = _job(db)
        assert review_jobs.claim_job(db, jid) == review_jobs.CLAIMED
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        assert review_jobs.defer_job(jid)
        # Live visibility unknown; the cached flag (no repo row) reads private.
        monkeypatch.setattr(runner, "_provider", lambda *_: FakeProvider(open_pr=_ref()))
        handler = AsyncMock()
        stats = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler, cutoff=time.time()
        )
        handler.assert_not_awaited()
        assert stats["deferred"] == 1
        assert set(review_jobs.list_deferred(db)) == {jid}


class TestDeferredCleanupRaces:
    def _deferred_with_check(self, db, monkeypatch, cutoff=0.0):
        jid = _job(db)
        assert review_jobs.claim_job(db, jid) == review_jobs.CLAIMED
        db._sqlite_conn.execute(
            "UPDATE review_jobs SET check_run_id=7, check_open_before=? WHERE id=?",
            (cutoff, jid),
        )
        db._sqlite_conn.commit()
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        assert review_jobs.defer_job(jid)
        return jid

    @staticmethod
    def _provider(fail, starts):
        class Flaky(FakeProvider):
            async def list_check_run_starts(self, owner, repo, sha):
                return list(starts.items()), True

            async def finish_check_run(self, pr_info, run_id, conclusion, **kw):
                if fail["on"]:
                    raise RuntimeError("github down")
                await super().finish_check_run(pr_info, run_id, conclusion, **kw)

        return Flaky(open_pr=_ref(private=False))

    async def test_requeue_keeps_an_older_time_based_cutoff(self, db, app_auth, monkeypatch):
        jid = self._deferred_with_check(db, monkeypatch, cutoff=500.0)
        fail = {"on": True}
        # 5: older, never recorded (the earlier cutoff covers it); 7: recorded;
        # 9: started after the cutoff, not this job's.
        provider = self._provider(fail, {5: 100.0, 7: 900.0, 9: 900.0})
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        handler = AsyncMock()
        stats = await runner.recover_interrupted_jobs(
            app_auth,
            "mira",
            cfg=JobsConfig(),
            db=db,
            handler=handler,
            cutoff=time.time(),
            only_ids=review_jobs.list_deferred(db),
        )
        assert stats["resumed"] == 1
        job = review_jobs.get_job(db, jid)
        assert job.check_open_before == 500.0 and 7 in review_jobs.open_check_ids(job)
        review_jobs.finish_job(db, jid)
        fail["on"] = False
        await runner._retry_open_checks(app_auth, "mira", db, {"checks_closed": 0})
        assert sorted(f[0] for f in provider.finished) == [5, 7]

    async def test_a_redelivery_claim_keeps_the_failed_cleanup(self, db, app_auth, monkeypatch):
        jid = self._deferred_with_check(db, monkeypatch)
        fail = {"on": True}
        provider = self._provider(fail, {7: 900.0, 9: 900.0})
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        real_requeue = review_jobs.requeue

        def taken(*a, **k):
            # A redelivery claims the row before recovery's guarded write.
            assert review_jobs.claim_job(db, jid) == review_jobs.CLAIMED
            db._sqlite_conn.execute("UPDATE review_jobs SET check_run_id=11 WHERE id=?", (jid,))
            db._sqlite_conn.commit()
            return real_requeue(*a, **k)

        monkeypatch.setattr(review_jobs, "requeue", taken)
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth,
            "mira",
            cfg=JobsConfig(),
            db=db,
            handler=handler,
            cutoff=time.time(),
            only_ids=review_jobs.list_deferred(db),
        )
        handler.assert_not_awaited()
        job = review_jobs.get_job(db, jid)
        assert job.status == "running" and job.check_run_id == 11
        assert job.check_open_before > 0 and 7 in review_jobs.open_check_ids(job)
        review_jobs.finish_job(db, jid)  # the redelivered review ends
        fail["on"] = False
        await runner._retry_open_checks(app_auth, "mira", db, {"checks_closed": 0})
        assert 7 in [f[0] for f in provider.finished]
        assert 9 not in [f[0] for f in provider.finished]


class TestDeferredClaim:
    async def test_a_redelivery_before_listing_keeps_the_old_check(self, db, app_auth, monkeypatch):
        jid = _job(db)
        assert review_jobs.claim_job(db, jid) == review_jobs.CLAIMED
        db._sqlite_conn.execute("UPDATE review_jobs SET check_run_id=7 WHERE id=?", (jid,))
        db._sqlite_conn.commit()
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        assert review_jobs.defer_job(jid)
        # A redelivery claims the deferred row before any runner tick lists it.
        assert review_jobs.claim_job(db, jid) == review_jobs.CLAIMED
        assert review_jobs.list_deferred(db) == {}
        job = review_jobs.get_job(db, jid)
        assert job.check_run_id == 0 and review_jobs.open_check_ids(job) == {7}
        assert job.check_open_before == review_jobs.ID_ONLY_CLEANUP
        db._sqlite_conn.execute("UPDATE review_jobs SET check_run_id=11 WHERE id=?", (jid,))
        db._sqlite_conn.commit()
        review_jobs.finish_job(db, jid)
        provider = FakeProvider(runs=(7, 11))
        provider.start = 900.0
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        await runner._retry_open_checks(app_auth, "mira", db, {"checks_closed": 0})
        assert [f[0] for f in provider.finished] == [7]

    async def test_a_retarget_before_listing_keeps_the_old_check(self, db, app_auth, monkeypatch):
        jid = _job(db)
        assert review_jobs.claim_job(db, jid) == review_jobs.CLAIMED
        db._sqlite_conn.execute("UPDATE review_jobs SET check_run_id=7 WHERE id=?", (jid,))
        db._sqlite_conn.commit()
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        assert review_jobs.defer_job(jid)
        # The PR is retargeted before any runner tick lists the deferred row.
        new = _job(db, source="retarget")
        assert new != jid and _status(db, jid) == review_jobs.SUPERSEDED
        old = review_jobs.get_job(db, jid)
        assert review_jobs.open_check_ids(old) == {7}
        assert old.check_open_before == review_jobs.ID_ONLY_CLEANUP
        assert review_jobs.claim_job(db, new) == review_jobs.CLAIMED
        db._sqlite_conn.execute("UPDATE review_jobs SET check_run_id=11 WHERE id=?", (new,))
        db._sqlite_conn.commit()
        provider = FakeProvider(runs=(7, 11))
        provider.start = 900.0
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        await runner._retry_open_checks(app_auth, "mira", db, {"checks_closed": 0})
        assert [f[0] for f in provider.finished] == [7]

    def test_an_ordinary_queued_claim_records_no_cleanup(self, db):
        jid = _job(db)
        db._sqlite_conn.execute("UPDATE review_jobs SET check_run_id=7 WHERE id=?", (jid,))
        db._sqlite_conn.commit()
        assert review_jobs.claim_job(db, jid) == review_jobs.CLAIMED
        job = review_jobs.get_job(db, jid)
        assert job.check_open_before == 0 and review_jobs.open_check_ids(job) == set()

    def test_recording_a_failed_cleanup_twice_adds_no_duplicate(self, db):
        from mira.review_job_deferrals import record_failed_cleanup

        jid = _job(db)
        db._sqlite_conn.execute(
            "UPDATE review_jobs SET check_run_id=7, check_open_before=500 WHERE id=?", (jid,)
        )
        db._sqlite_conn.commit()
        job = review_jobs.get_job(db, jid)
        assert record_failed_cleanup(db, [job])
        assert record_failed_cleanup(db, [review_jobs.get_job(db, jid)])
        job = review_jobs.get_job(db, jid)
        assert job.open_check_runs.count("7") == 1
        assert job.check_open_before == 500.0  # an older cutoff is never lowered


def test_postgres_sql_escapes_a_literal_percent():
    assert review_jobs._pg_sql("a LIKE '%,' || ? || ',%'") == "a LIKE '%%,' || %s || ',%%'"


def test_the_deferral_module_imports_on_its_own():
    import subprocess
    import sys

    code = "import mira.review_job_deferrals, mira.review_jobs as j; assert j.defer_job"
    env = {**os.environ, "PYTHONPATH": "src"}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


class TestDeferredRetry:
    def _defer(self, db, monkeypatch, **kw):
        jid = _job(db, **kw)
        assert review_jobs.claim_job(db, jid) == review_jobs.CLAIMED
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        assert review_jobs.defer_job(jid)
        return jid

    async def test_the_live_runner_resumes_a_deferred_job(self, db, app_auth, monkeypatch):
        jid = self._defer(db, monkeypatch)
        other = _job(db, number=2)  # an ordinary queued job is not touched
        monkeypatch.setattr(
            runner, "_provider", lambda *_: FakeProvider(open_pr=_ref(private=False))
        )
        handler = AsyncMock()
        stats = await runner.recover_interrupted_jobs(
            app_auth,
            "mira",
            # The startup resume switch does not apply to a live deferral.
            cfg=JobsConfig(resume_on_startup=False),
            db=db,
            handler=handler,
            cutoff=time.time(),
            only_ids=review_jobs.list_deferred(db),
        )
        assert stats["resumed"] == 1
        assert handler.await_args.kwargs["job_id"] == jid
        assert _status(db, other) == "queued"
        assert review_jobs.get_job(db, jid).error_code == ""

    async def test_an_unreadable_repo_policy_keeps_the_job_deferred(
        self, db, app_auth, monkeypatch
    ):
        jid = self._defer(db, monkeypatch)
        monkeypatch.setattr(
            runner, "_provider", lambda *_: FakeProvider(open_pr=_ref(private=False))
        )

        def unreadable(*_a):
            raise RuntimeError("db down")

        monkeypatch.setattr(runner, "repo_policy_json_strict", unreadable)
        handler = AsyncMock()
        stats = await runner.recover_interrupted_jobs(
            app_auth,
            "mira",
            cfg=JobsConfig(),
            db=db,
            handler=handler,
            cutoff=time.time(),
            only_ids=review_jobs.list_deferred(db),
        )
        handler.assert_not_awaited()
        assert stats["deferred"] == 1
        assert set(review_jobs.list_deferred(db)) == {jid}


def test_a_malformed_stored_branch_policy_is_unreadable_on_the_strict_path(monkeypatch):
    from mira.dashboard import api
    from mira.platforms import base_branch_policy as bbp

    class Rec:
        base_branch_policy = '{"mode": "nonsense"}'

    class Db:
        def get_repo(self, owner, repo, platform="github"):
            return Rec()

    monkeypatch.setattr(api, "_app_db", Db())
    with pytest.raises(ValueError):
        bbp.repo_policy_json_strict("o", "r", "github")
    Rec.base_branch_policy = ""
    assert bbp.repo_policy_json_strict("o", "r", "github") == ""


class TestRecordedChecks:
    async def test_a_deferred_pass_leaves_a_row_a_webhook_claimed_since(
        self, db, app_auth, monkeypatch
    ):
        jid = _job(db)
        cutoff = time.time()
        time.sleep(0.01)
        # A live webhook claims the row after the cutoff and starts a check.
        assert review_jobs.claim_job(db, jid) == review_jobs.CLAIMED
        db._sqlite_conn.execute("UPDATE review_jobs SET check_run_id=9 WHERE id=?", (jid,))
        db._sqlite_conn.commit()
        later = time.time()

        class Live(FakeProvider):
            async def list_check_run_starts(self, owner, repo, sha):
                return [(9, later)], True

        provider = Live(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler, cutoff=cutoff
        )
        assert provider.finished == []
        handler.assert_not_awaited()
        assert _status(db, jid) == "running"

    async def test_every_left_rows_check_is_cancelled_when_prs_share_a_head(
        self, db, app_auth, monkeypatch
    ):
        a = _job(db, number=1)
        b = _job(db, number=2)
        for jid, run in ((a, 7), (b, 8)):
            review_jobs.mark_running(db, jid)
            db._sqlite_conn.execute("UPDATE review_jobs SET check_run_id=? WHERE id=?", (run, jid))
        db._sqlite_conn.commit()
        later = review_jobs.PROCESS_STARTED + 2

        class Shared(FakeProvider):
            async def list_check_run_starts(self, owner, repo, sha):
                return [(7, later), (8, later), (9, later)], True

        provider = Shared(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(resume_on_startup=False), db=db, handler=AsyncMock()
        )
        assert sorted(f[0] for f in provider.finished) == [7, 8]

    async def test_an_uncancelled_check_survives_the_resumed_attempt(
        self, db, app_auth, monkeypatch
    ):
        jid = _job(db)
        review_jobs.mark_running(db, jid)
        db._sqlite_conn.execute("UPDATE review_jobs SET check_run_id=7 WHERE id=?", (jid,))
        db._sqlite_conn.commit()
        later = review_jobs.PROCESS_STARTED + 2
        fail = {"on": True}

        class Flaky(FakeProvider):
            async def list_check_run_starts(self, owner, repo, sha):
                return [(7, later)], True

            async def finish_check_run(self, pr_info, run_id, conclusion, **kw):
                if fail["on"]:
                    raise RuntimeError("github down")
                await super().finish_check_run(pr_info, run_id, conclusion, **kw)

        provider = Flaky(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)

        async def resumed(*_a, job_id=None, **_k):
            # The resumed attempt claims the row and records its own check.
            assert review_jobs.claim_job(db, job_id) == review_jobs.CLAIMED
            db._sqlite_conn.execute("UPDATE review_jobs SET check_run_id=8 WHERE id=?", (job_id,))
            db._sqlite_conn.commit()
            review_jobs.finish_job(db, job_id)

        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=resumed
        )
        job = review_jobs.get_job(db, jid)
        assert job.status == "done" and job.check_run_id == 8
        assert review_jobs.open_check_ids(job) == {7}
        fail["on"] = False
        await runner._retry_open_checks(app_auth, "mira", db, {"checks_closed": 0})
        assert [f[0] for f in provider.finished] == [7]
        job = review_jobs.get_job(db, jid)
        assert job.check_open_before == 0 and review_jobs.open_check_ids(job) == set()

    def test_a_takeover_keeps_the_dead_attempts_check(self, db, monkeypatch):
        jid = _job(db)
        db._sqlite_conn.execute(
            "UPDATE review_jobs SET status='running', started_at=1, check_run_id=7 WHERE id=?",
            (jid,),
        )
        db._sqlite_conn.commit()
        assert review_jobs.claim_job(db, jid) == review_jobs.CLAIMED
        job = review_jobs.get_job(db, jid)
        assert job.check_run_id == 0 and review_jobs.open_check_ids(job) == {7}


class TestUnclaimed:
    def test_a_failed_claim_is_closed_when_the_review_ends(self, db, monkeypatch):
        jid = _job(db)

        def broken():
            raise RuntimeError("db down")

        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", broken)
        tried = time.time()
        assert review_jobs.start_from_payload({}, job_id=jid) == (jid, review_jobs.UNCLAIMED)
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        review_jobs.complete_job(jid, unclaimed_since=tried)
        assert _status(db, jid) == "done"

    def test_a_row_reused_since_the_failed_claim_is_left_alone(self, db, monkeypatch):
        jid = _job(db)

        def broken():
            raise RuntimeError("db down")

        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", broken)
        first = time.time()
        review_jobs.start_from_payload({}, job_id=jid)
        time.sleep(0.01)
        _job(db)  # a redelivery reuses the queued row...
        second = time.time()
        review_jobs.start_from_payload({}, job_id=jid)  # ...and its claim fails too
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        # The first delivery's close may not touch the row reused after it.
        review_jobs.complete_job(jid, unclaimed_since=first)
        assert _status(db, jid) == "queued"
        # The second delivery still knows its own cutoff and closes it.
        review_jobs.complete_job(jid, unclaimed_since=second)
        assert _status(db, jid) == "done"

    def test_a_failed_close_is_retried_by_the_runner(self, db, monkeypatch):
        jid = _job(db)

        def broken():
            raise RuntimeError("db down")

        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", broken)
        tried = time.time()
        review_jobs.start_from_payload({}, job_id=jid)
        review_jobs.complete_job(jid, RuntimeError("x"), unclaimed_since=tried)
        assert _status(db, jid) == "queued"
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        review_jobs.retry_unclaimed_closes()
        job = review_jobs.get_job(db, jid)
        assert (job.status, job.error_code) == ("failed", "RuntimeError")
        assert not review_jobs._unclaimed_closes

    def test_the_owned_attempt_records_its_check_run(self, db, monkeypatch):
        jid = _job(db)
        review_jobs.mark_running(db, jid)
        monkeypatch.setattr("mira.platforms.index_handlers._get_app_db", lambda: db)
        token = review_jobs.bind_attempt(jid)
        try:
            review_jobs.note_check_run(42)
        finally:
            review_jobs.unbind_attempt(token)
        review_jobs.note_check_run(43)  # no attempt bound: nothing recorded
        assert review_jobs.get_job(db, jid).check_run_id == 42

    async def test_a_check_that_stayed_open_is_retried_without_blocking_the_sweep(
        self, db, app_auth, monkeypatch
    ):
        jid = _job(db)

        class Stuck(FakeProvider):
            async def finish_check_run(self, *_a, **_k):
                raise RuntimeError("github down")

        monkeypatch.setattr(runner, "_provider", lambda *_: Stuck())
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(resume_on_startup=False), db=db, handler=AsyncMock()
        )
        # Closed, so the sweep may retry the head; the check is remembered.
        assert _status(db, jid) == "abandoned"
        assert not review_jobs.has_active_job(db, "o", "r", 1, "a" * 40)
        assert [j.id for j in review_jobs.list_open_checks(db)] == [jid]
        # The next startup cancels it and forgets it.
        provider = FakeProvider()
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        stats = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=AsyncMock()
        )
        assert stats["checks_closed"] == 1
        assert review_jobs.list_open_checks(db) == []

    def test_unknown_sender_stays_unknown_in_the_payload(self):
        payload = runner.build_payload(_ref(author="dev"), "o", "r", 7, False)
        assert payload["sender"]["login"] == ""


class TestReviewRound4:
    async def test_webhook_takeover_during_lookup_is_not_undone(self, db, app_auth, monkeypatch):
        jid = _job(db, source=review_jobs.SWEEP_SOURCE)

        class Lookup(FakeProvider):
            async def get_open_pr(self, owner, repo, number):
                # A webhook reuses the row while recovery waits for GitHub.
                time.sleep(0.01)
                _job(db, source="webhook", sender="boss")
                return _ref()

        monkeypatch.setattr(runner, "_provider", lambda *_: Lookup())
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        handler.assert_not_awaited()  # the webhook's handler owns it
        job = review_jobs.get_job(db, jid)
        assert (job.source, job.sender, job.status) == ("webhook", "boss", "queued")
        assert review_jobs.has_accepted_job_for_head(db, "o", "r", 1, "a" * 40)

    async def test_failed_lookup_does_not_retire_a_live_claim(self, db, app_auth, monkeypatch):
        jid = _job(db)

        class Lookup(FakeProvider):
            async def get_open_pr(self, owner, repo, number):
                time.sleep(0.01)
                review_jobs.claim_job(db, jid)  # a redelivery's handler claims it
                raise RuntimeError("github down")

        monkeypatch.setattr(runner, "_provider", lambda *_: Lookup())
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=AsyncMock()
        )
        assert _status(db, jid) == "running"

    def test_insert_and_supersede_commit_together(self, db, monkeypatch):
        old = _job(db)
        real = db._sqlite_conn

        class FailOnSupersede:
            def __init__(self):
                self.n = 0

            def execute(self, sql, *a):
                if sql == review_jobs._SUPERSEDE_SQL:
                    raise RuntimeError("connection dropped")
                return real.execute(sql, *a)

            def __getattr__(self, name):
                return getattr(real, name)

        monkeypatch.setattr(db, "_sqlite_conn", FailOnSupersede())
        with pytest.raises(review_jobs.JobPersistError):
            _job(db, source=review_jobs.RETARGET_SOURCE, strict=True)
        monkeypatch.setattr(db, "_sqlite_conn", real)
        assert _status(db, old) == "queued"
        rows = real.execute("SELECT COUNT(*) FROM review_jobs").fetchone()[0]
        assert rows == 1


class TestReviewRound5:
    def test_redelivery_takes_over_a_row_a_dead_process_left_running(self, db, monkeypatch):
        jid = _job(db)
        review_jobs.mark_running(db, jid)
        monkeypatch.setattr(review_jobs, "PROCESS_STARTED", time.time() + 1)
        # Within the deploy grace the previous container may still own it.
        assert review_jobs.claim_job(db, jid) == review_jobs.SHARED
        monkeypatch.setattr(review_jobs, "TAKEOVER_GRACE_SECONDS", -10)
        assert review_jobs.claim_job(db, jid) == review_jobs.CLAIMED
        # Its old check is remembered for startup recovery.
        assert review_jobs.get_job(db, jid).check_open_before == review_jobs.PROCESS_STARTED
        # A row this process claimed is shared, not taken over.
        monkeypatch.setattr(review_jobs, "PROCESS_STARTED", time.time() - 60)
        assert review_jobs.claim_job(db, jid) == review_jobs.SHARED

    async def test_startup_cancels_only_checks_started_before_the_process(
        self, db, app_auth, monkeypatch
    ):
        _job(db)
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=AsyncMock()
        )
        assert [f[0] for f in provider.finished] == [101]

    async def test_startup_leaves_checks_from_the_process_second_and_later(
        self, db, app_auth, monkeypatch
    ):
        jid = _job(db)
        now = review_jobs.PROCESS_STARTED

        class Mixed(FakeProvider):
            async def list_check_run_starts(self, owner, repo, sha):
                return [(1, now - 120), (2, float(int(now))), (3, now + 60)], True

        provider = Mixed(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(resume_on_startup=False), db=db, handler=AsyncMock()
        )
        assert [f[0] for f in provider.finished] == [1]
        # Run 2 may be stale or live: the cleanup stays open.
        assert review_jobs.get_job(db, jid).check_open_before > 0

    async def test_resumed_job_keeps_its_pending_check_cleanup(self, db, app_auth, monkeypatch):
        jid = _job(db)

        class Stuck(FakeProvider):
            async def finish_check_run(self, *_a, **_k):
                raise RuntimeError("github down")

        monkeypatch.setattr(runner, "_provider", lambda *_: Stuck(open_pr=_ref()))
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        handler.assert_awaited_once()
        assert review_jobs.get_job(db, jid).check_open_before > 0
        review_jobs.set_status(db, jid, review_jobs.DONE)  # the resumed review finished
        assert [j.id for j in review_jobs.list_open_checks(db)] == [jid]

    async def test_failure_after_requeue_still_closes_the_row(self, db, app_auth, monkeypatch):
        jid = _job(db)
        monkeypatch.setattr(runner, "_provider", lambda *_: FakeProvider(open_pr=_ref()))

        def boom(*_a, **_k):
            raise RuntimeError("bad payload")

        monkeypatch.setattr(runner, "build_payload", boom)
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        handler.assert_not_awaited()
        job = review_jobs.get_job(db, jid)
        assert (job.status, job.error_code) == ("abandoned", "RECOVERY_ERROR")


def test_check_run_start_times_are_read_safely():
    from mira.providers.github import _epoch

    assert _epoch("2026-12-02T00:00:00Z") == 1796169600.0
    assert _epoch(None) == float("inf")  # unknown start: never cancelled
    assert _epoch("yesterday") == float("inf")


def test_old_check_open_marker_survives_the_upgrade(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE review_jobs (id INTEGER PRIMARY KEY AUTOINCREMENT, platform TEXT NOT NULL "
        "DEFAULT 'github', owner TEXT NOT NULL, repo TEXT NOT NULL, pr_number INTEGER NOT NULL, "
        "head_sha TEXT NOT NULL, installation_id INTEGER NOT NULL DEFAULT 0, pr_title TEXT NOT "
        "NULL DEFAULT '', source TEXT NOT NULL DEFAULT 'webhook', sender TEXT NOT NULL DEFAULT '', "
        "status TEXT NOT NULL DEFAULT 'queued', attempts INTEGER NOT NULL DEFAULT 0, error_code "
        "TEXT NOT NULL DEFAULT '', created_at DOUBLE PRECISION NOT NULL DEFAULT 0, started_at "
        "DOUBLE PRECISION NOT NULL DEFAULT 0, finished_at DOUBLE PRECISION NOT NULL DEFAULT 0, "
        "updated_at DOUBLE PRECISION NOT NULL DEFAULT 0, check_open INTEGER NOT NULL DEFAULT 0)"
    )
    conn.execute(
        "INSERT INTO review_jobs (owner, repo, pr_number, head_sha, status, updated_at, "
        "check_open) VALUES ('o','r',1,'a','abandoned',123.0,1)"
    )
    conn.commit()

    class Db:
        _sqlite_conn = conn

    review_jobs._ensure(Db())
    row = conn.execute("SELECT check_open_before FROM review_jobs").fetchone()
    assert row[0] == 123.0


def test_check_runs_in_the_cutoff_second_are_left_alone():
    from mira.providers.github import _epoch

    cutoff = _epoch("2026-12-02T00:00:00Z") + 0.5
    assert _epoch("2026-12-02T00:00:00Z") + 1 > cutoff  # same second: kept
    assert _epoch("2026-12-01T23:59:59Z") + 1 <= cutoff  # earlier second: cancelled


def test_legacy_marker_is_moved_once(tmp_path):
    import sqlite3

    conn = sqlite3.connect(tmp_path / "x.db")
    conn.executescript(review_jobs._SQLITE_DDL)
    conn.execute("ALTER TABLE review_jobs ADD COLUMN check_open INTEGER NOT NULL DEFAULT 0")
    conn.execute(
        "INSERT INTO review_jobs (owner, repo, pr_number, head_sha, status, updated_at, "
        "check_open) VALUES ('o','r',1,'a','abandoned',123.0,1)"
    )
    conn.commit()

    class Db:
        _sqlite_conn = conn

    review_jobs._ensure(Db())
    review_jobs.mark_check_open(Db(), 1, 0.0)  # cleanup succeeded
    review_jobs._ensure(Db())  # a later startup
    assert conn.execute("SELECT check_open_before FROM review_jobs").fetchone()[0] == 0


class TestReviewRound7:
    async def test_recovery_waits_for_the_deploy_grace_before_touching_running_rows(
        self, db, app_auth, monkeypatch
    ):
        jid = _job(db)
        review_jobs.mark_running(db, jid)
        monkeypatch.setattr(review_jobs, "PROCESS_STARTED", time.time())
        monkeypatch.setattr(review_jobs, "TAKEOVER_GRACE_SECONDS", 30)
        slept = []

        async def fake_sleep(seconds):
            slept.append(seconds)
            review_jobs.set_status(db, jid, review_jobs.DONE)  # the old worker finished

        monkeypatch.setattr(runner.asyncio, "sleep", fake_sleep)
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        assert slept and slept[0] > 0
        handler.assert_not_awaited()
        assert provider.finished == []

    async def test_a_check_in_the_cutoff_second_keeps_the_cleanup_open(
        self, db, app_auth, monkeypatch
    ):
        jid = _job(db)

        class SameSecond(FakeProvider):
            async def list_check_run_starts(self, owner, repo, sha):
                # Nothing strictly before the cutoff; one run in its second.
                return [(101, float(int(cutoff[0])))], True

        cutoff = [min(time.time(), review_jobs.PROCESS_STARTED)]
        provider = SameSecond(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(resume_on_startup=False), db=db, handler=AsyncMock()
        )
        assert provider.finished == []  # not cancelled: it may be live
        assert review_jobs.get_job(db, jid).check_open_before > 0  # but not forgotten


def test_a_legacy_marker_already_copied_is_cleared_too(tmp_path):
    import sqlite3

    conn = sqlite3.connect(tmp_path / "y.db")
    conn.executescript(review_jobs._SQLITE_DDL)
    conn.execute("ALTER TABLE review_jobs ADD COLUMN check_open INTEGER NOT NULL DEFAULT 0")
    conn.execute(
        "INSERT INTO review_jobs (owner, repo, pr_number, head_sha, status, updated_at, "
        "check_open, check_open_before) VALUES ('o','r',1,'a','abandoned',999.0,1,50.0)"
    )
    conn.commit()

    class Db:
        _sqlite_conn = conn

    review_jobs._ensure(Db())
    assert conn.execute("SELECT check_open_before, check_open FROM review_jobs").fetchone() == (
        50.0,
        0,
    )
    review_jobs.mark_check_open(Db(), 1, 0.0)
    review_jobs._ensure(Db())
    assert conn.execute("SELECT check_open_before FROM review_jobs").fetchone()[0] == 0


class TestReviewRound8:
    async def test_redelivery_during_the_grace_does_not_strand_an_orphan(
        self, db, app_auth, monkeypatch
    ):
        jid = _job(db)
        review_jobs.mark_running(db, jid)
        monkeypatch.setattr(review_jobs, "PROCESS_STARTED", time.time() + 0.01)
        monkeypatch.setattr(review_jobs, "TAKEOVER_GRACE_SECONDS", 30)

        async def fake_sleep(_seconds):
            # A redelivery reuses the row but cannot take it over yet.
            time.sleep(0.02)
            assert _job(db) == jid
            assert review_jobs.claim_job(db, jid) == review_jobs.SHARED

        monkeypatch.setattr(runner.asyncio, "sleep", fake_sleep)
        monkeypatch.setattr(runner, "_provider", lambda *_: FakeProvider(open_pr=_ref()))
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        handler.assert_awaited_once()  # recovery resumes the orphan

    async def test_a_partial_listing_cancels_what_it_read_and_keeps_the_cleanup(
        self, db, app_auth, monkeypatch
    ):
        jid = _job(db)
        provider = FakeProvider(open_pr=_ref())
        provider.whole = False  # past the page budget
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(resume_on_startup=False), db=db, handler=AsyncMock()
        )
        assert [f[0] for f in provider.finished] == [101]
        assert review_jobs.get_job(db, jid).check_open_before > 0


class TestReviewRound9:
    def test_recovery_writes_are_bound_to_the_row_version(self, db):
        jid = _job(db)
        seen = review_jobs.get_job(db, jid).updated_at
        started = time.time() + 5
        # A live webhook changes the row after recovery read it.
        review_jobs._run(db, "UPDATE review_jobs SET updated_at=? WHERE id=?", (seen - 1, jid))
        assert not review_jobs.close_if_left(
            db, jid, review_jobs.ABANDONED, "X", started, seen_updated_at=seen
        )
        assert not review_jobs.requeue(db, jid, "resume", left_before=started, seen_updated_at=seen)
        now_seen = review_jobs.get_job(db, jid).updated_at
        assert review_jobs.close_if_left(
            db, jid, review_jobs.ABANDONED, "X", started, seen_updated_at=now_seen
        )


class TestReviewRound10:
    async def test_a_check_completed_before_the_write_is_left_alone(
        self, db, app_auth, monkeypatch
    ):
        _job(db)
        provider = FakeProvider(open_pr=_ref())
        provider.completed.add(101)
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(resume_on_startup=False), db=db, handler=AsyncMock()
        )
        assert provider.finished == []

    async def test_retirement_does_not_close_a_row_a_webhook_reused(
        self, db, app_auth, monkeypatch
    ):
        jid = _job(db)

        class Touching(FakeProvider):
            async def list_check_run_starts(self, *a, **k):
                # A redelivery reuses the row while recovery awaits GitHub.
                row = review_jobs.get_job(db, jid)
                review_jobs._run(
                    db,
                    "UPDATE review_jobs SET updated_at=? WHERE id=?",
                    (row.updated_at - 0.5, jid),
                )
                return [], True

        provider = Touching(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        monkeypatch.setattr(
            runner, "load_config", lambda **_: MiraConfig(jobs=JobsConfig(resume_on_startup=False))
        )
        stats = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(resume_on_startup=False), db=db, handler=AsyncMock()
        )
        assert _status(db, jid) == "queued"
        assert stats["abandoned"] == 0

    async def test_retirement_leaves_a_running_row_a_redelivery_touched(
        self, db, app_auth, monkeypatch
    ):
        jid = _job(db)
        # Claimed by the process before this one: still "left" whatever its version.
        review_jobs._run(
            db, "UPDATE review_jobs SET status='running', started_at=1 WHERE id=?", (jid,)
        )

        class Touching(FakeProvider):
            async def list_check_run_starts(self, *a, **k):
                review_jobs._run(
                    db, "UPDATE review_jobs SET updated_at=? WHERE id=?", (time.time() + 1, jid)
                )
                return [], True

        provider = Touching(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        monkeypatch.setattr(
            runner, "load_config", lambda **_: MiraConfig(jobs=JobsConfig(resume_on_startup=False))
        )
        cutoff = time.time()
        stats = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=AsyncMock(), cutoff=cutoff
        )
        assert _status(db, jid) == "running"
        assert stats["abandoned"] == 0
        # Nobody claimed it: recovery stays pending, and the next pass (same
        # cutoff, no further redelivery) retires it.
        assert stats.get("incomplete") == 1
        provider = FakeProvider(open_pr=_ref())
        stats = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=AsyncMock(), cutoff=cutoff
        )
        assert _status(db, jid) == "abandoned"
        assert stats["abandoned"] == 1

    async def test_a_lost_post_lookup_retirement_keeps_recovery_pending(
        self, db, app_auth, monkeypatch
    ):
        jid = _job(db)
        review_jobs._run(
            db, "UPDATE review_jobs SET status='running', started_at=1 WHERE id=?", (jid,)
        )
        provider = FakeProvider(open_pr=_ref(sha="b" * 40))  # the PR moved on
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        reads = {"n": 0}

        def policy(**_):
            reads["n"] += 1
            if reads["n"] == 2:  # after the post-lookup row read
                review_jobs._run(
                    db, "UPDATE review_jobs SET updated_at=? WHERE id=?", (time.time() + 1, jid)
                )
            return MiraConfig()

        monkeypatch.setattr(runner, "load_config", policy)
        cutoff = time.time()
        stats = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=AsyncMock(), cutoff=cutoff
        )
        assert _status(db, jid) == "running"
        assert stats.get("incomplete") == 1
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=AsyncMock(), cutoff=cutoff
        )
        assert _status(db, jid) == "abandoned"

    async def test_a_failed_reviewed_sha_read_defers_a_webhook_job(self, db, app_auth, monkeypatch):
        jid = _job(db)
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        real = db.get_last_reviewed_sha
        state = {"fail": True}

        def last_sha(*a, **k):
            if state["fail"]:
                state["fail"] = False
                raise RuntimeError("db read failed")
            return real(*a, **k)

        monkeypatch.setattr(db, "get_last_reviewed_sha", last_sha)
        handler = AsyncMock()
        cutoff = time.time()
        stats = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler, cutoff=cutoff
        )
        assert stats["deferred"] == 1
        assert _status(db, jid) == "queued"
        handler.assert_not_awaited()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler, cutoff=cutoff
        )
        handler.assert_awaited_once()

    async def test_a_failed_preflight_read_defers_the_job(self, db, app_auth, monkeypatch):
        jid = _job(db, source=review_jobs.RETARGET_SOURCE)
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        real_get = review_jobs.get_job
        state = {"fail": True}

        def get_job(d, job_id):
            if state["fail"]:
                state["fail"] = False
                raise RuntimeError("db read failed")
            return real_get(d, job_id)

        monkeypatch.setattr(review_jobs, "get_job", get_job)
        handler = AsyncMock()
        stats = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        handler.assert_not_awaited()
        assert stats["deferred"] == 1
        assert _status(db, jid) == "queued"


class TestReviewRound11:
    def test_requeue_returns_the_version_it_wrote(self, db):
        jid = _job(db)
        version = review_jobs.requeue(db, jid, "resume", left_before=time.time() + 5)
        assert version and version == review_jobs.get_job(db, jid).updated_at

    async def test_failure_after_requeue_does_not_close_a_row_a_webhook_took(
        self, db, app_auth, monkeypatch
    ):
        jid = _job(db)
        real_requeue = review_jobs.requeue

        def taken_requeue(d, job_id, source, left_before=None, **kw):
            version = real_requeue(d, job_id, source, left_before, **kw)
            # A webhook in another process claims it at once.
            review_jobs._run(
                d,
                "UPDATE review_jobs SET status='running', updated_at=? WHERE id=?",
                (version - 0.25, job_id),
            )
            return version

        def failing_get(d, job_id):
            raise RuntimeError("db down")

        monkeypatch.setattr(review_jobs, "requeue", taken_requeue)
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        real_get = review_jobs.get_job
        calls = []

        def get_job(d, job_id):
            calls.append(job_id)
            # The reads before the decision work; the one after the requeue fails.
            if len(calls) > 2:
                return failing_get(d, job_id)
            return real_get(d, job_id)

        monkeypatch.setattr(review_jobs, "get_job", get_job)
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        handler.assert_not_awaited()
        monkeypatch.setattr(review_jobs, "get_job", real_get)
        assert _status(db, jid) == "running"  # the webhook's, left alone


async def test_check_run_listing_is_whole_scoped_and_stable(monkeypatch):
    from mira.providers import github as gh

    pages = {
        1: [
            {
                "id": i,
                "status": "in_progress",
                "started_at": "2026-12-01T00:00:00Z",
                "app": {"id": 7},
            }
            for i in range(100)
        ],
        2: [
            {"id": 500, "status": "completed", "app": {"id": 7}},
            {"id": 501, "status": "in_progress", "started_at": None, "app": {"id": 7}},
            {"id": 502, "status": "in_progress", "app": {"id": 9}},  # another app
        ],
    }
    seen_params = []

    class Resp:
        def __init__(self, body):
            self.status_code = 200
            self._body = body

        def json(self):
            return self._body

    class Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, params=None, headers=None):
            seen_params.append(params)
            return Resp({"check_runs": pages[params["page"]]})

    monkeypatch.setattr(gh.httpx, "AsyncClient", Client)
    provider = gh.GitHubProvider("t")
    with pytest.raises(gh.ProviderError):  # app id unknown: fail closed
        await provider.list_check_run_starts("o", "r", "sha")
    provider.app_id_supplier = AsyncMock(return_value=None)
    with pytest.raises(gh.ProviderError):
        await provider.list_check_run_starts("o", "r", "sha")
    provider.app_id_supplier = AsyncMock(return_value=7)
    runs, whole = await provider.list_check_run_starts("o", "r", "sha")
    ids = {rid for rid, _ in runs}
    assert whole and 501 in ids and 500 not in ids and 502 not in ids and len(ids) == 101
    assert "status" not in seen_params[0] and seen_params[0]["app_id"] == 7


class TestReviewRound12:
    async def test_a_check_with_no_start_time_keeps_the_cleanup_open(
        self, db, app_auth, monkeypatch
    ):
        jid = _job(db)
        provider = FakeProvider(open_pr=_ref())
        provider.start = float("inf")
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(resume_on_startup=False), db=db, handler=AsyncMock()
        )
        assert provider.finished == []
        assert review_jobs.get_job(db, jid).check_open_before > 0

    async def test_app_id_comes_from_github_not_the_configured_issuer(self, monkeypatch):
        from mira.platforms.github import auth as gh_auth

        class Resp:
            status_code = 200

            def json(self):
                return {"id": 4242, "slug": "mira"}

        class Client:
            def __init__(self, *a, **k):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def get(self, *a, **k):
                return Resp()

        monkeypatch.setattr(gh_auth.httpx, "AsyncClient", Client)
        auth = gh_auth.GitHubAppAuth.__new__(gh_auth.GitHubAppAuth)
        auth._app_id = "Iv1.abcdef"  # a client id
        auth._resolved_app_id = None
        auth._app_id_retry_at = 0.0
        monkeypatch.setattr(auth, "_generate_jwt", lambda: "jwt", raising=False)
        assert await auth.get_app_id() == 4242


async def test_app_id_falls_back_to_a_numeric_configured_value(monkeypatch):
    from mira.platforms.github import auth as gh_auth

    class Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, *a, **k):
            raise gh_auth.httpx.ConnectError("down")

    monkeypatch.setattr(gh_auth.httpx, "AsyncClient", Client)
    auth = gh_auth.GitHubAppAuth.__new__(gh_auth.GitHubAppAuth)
    auth._resolved_app_id = None
    monkeypatch.setattr(auth, "_generate_jwt", lambda: "jwt", raising=False)
    auth._app_id_retry_at = 0.0
    auth._app_id = "12345"
    assert await auth.get_app_id() == 12345
    auth._app_id = "Iv1.abc"  # a client id: still unknown, cleanup fails closed
    assert await auth.get_app_id() is None
    auth._app_id = "²"  # a non-ASCII digit must not raise
    assert await auth.get_app_id() is None


async def test_app_id_lookup_backs_off_after_a_failure(monkeypatch):
    from mira.platforms.github import auth as gh_auth

    calls = []

    class Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, *a, **k):
            calls.append(1)
            raise gh_auth.httpx.ReadTimeout("slow")

    monkeypatch.setattr(gh_auth.httpx, "AsyncClient", Client)
    auth = gh_auth.GitHubAppAuth.__new__(gh_auth.GitHubAppAuth)
    auth._resolved_app_id = None
    auth._app_id_retry_at = 0.0
    auth._app_id = "12345"
    monkeypatch.setattr(auth, "_generate_jwt", lambda: "jwt", raising=False)
    for _ in range(3):
        assert await auth.get_app_id() == 12345
    assert len(calls) == 1


async def test_open_checks_are_retried_while_running(monkeypatch):
    import asyncio

    cfg = MiraConfig(jobs=JobsConfig(sweep_enabled=False))
    monkeypatch.setattr(runner, "load_config", lambda **_: cfg)
    monkeypatch.setattr(runner, "recover_interrupted_jobs", AsyncMock(return_value={}))
    monkeypatch.setattr(runner, "_db", lambda: object())
    retried = AsyncMock()
    monkeypatch.setattr(runner, "_retry_open_checks", retried)
    sleeps = []
    real_sleep = asyncio.sleep

    async def fake_sleep(seconds):
        sleeps.append(seconds)
        await real_sleep(0)  # the background retry finishes in the interval
        if len(sleeps) > 2:
            raise asyncio.CancelledError

    monkeypatch.setattr(runner.asyncio, "sleep", fake_sleep)
    with pytest.raises(asyncio.CancelledError):
        await runner.run_forever(MagicMock(), "mira")
    assert retried.await_count == 2  # with the sweep off, too


async def test_a_slow_check_retry_does_not_hold_up_the_sweep(monkeypatch):
    import asyncio

    cfg = MiraConfig(jobs=JobsConfig(sweep_enabled=True))
    calls = []

    def flaky_config(**kw):
        calls.append(kw)
        if len(calls) in (2, 5):  # a reload, then the pre-sweep read
            raise ValueError("bad yaml")
        return cfg

    monkeypatch.setattr(runner, "load_config", flaky_config)
    monkeypatch.setattr(runner, "recover_interrupted_jobs", AsyncMock(return_value={}))
    never = asyncio.Event()

    async def slow_retry(*a, **k):
        await never.wait()

    monkeypatch.setattr(runner, "_retry_open_checks", slow_retry)
    monkeypatch.setattr(runner, "_db", lambda: object())
    swept = AsyncMock()
    monkeypatch.setattr(runner, "sweep_once", swept)
    sleeps = []
    real_sleep = asyncio.sleep

    async def fake_sleep(seconds):
        sleeps.append(seconds)
        await real_sleep(0)
        if len(sleeps) > 2:
            raise asyncio.CancelledError

    monkeypatch.setattr(runner.asyncio, "sleep", fake_sleep)
    tasks_before = asyncio.all_tasks()
    with pytest.raises(asyncio.CancelledError):
        await runner.run_forever(MagicMock(), "mira")
    # Config read before the 2nd sweep failed: that sweep is skipped, not
    # run on the last good policy; the runner keeps going.
    assert swept.await_count == 1
    assert calls[2] == {"require_dashboard": True}  # the sweep reads admin policy
    leftover = [t for t in asyncio.all_tasks() - tasks_before if not t.done()]
    assert leftover == []  # the cleanup stopped with the runner
    never.set()


def test_a_sweep_config_read_needs_the_dashboard(monkeypatch):
    from mira import config as mira_config
    from mira.dashboard import api as dash_api

    class Broken:
        def get_global_review_overrides(self):
            raise RuntimeError("db down")

    monkeypatch.setattr(dash_api, "_app_db", Broken())
    mira_config.load_config(use_dashboard=True)  # a review still loads
    with pytest.raises(mira_config.ConfigError):
        mira_config.load_config(require_dashboard=True)


def test_a_malformed_stored_policy_is_not_an_empty_one(monkeypatch):
    from mira import config as mira_config
    from mira.dashboard import api as dash_api

    class Malformed:
        def get_global_review_overrides(self, *, strict=False):
            if strict:
                raise ValueError("not an object")
            return {}

    monkeypatch.setattr(dash_api, "_app_db", Malformed())
    mira_config.load_config()
    with pytest.raises(mira_config.ConfigError):
        mira_config.load_config(require_dashboard=True)


async def test_a_policy_outage_defers_recovery_until_it_is_readable(monkeypatch):
    import asyncio

    cfg = MiraConfig(jobs=JobsConfig(resume_on_startup=True, sweep_enabled=False))
    state = {"down": True}

    def config(require_dashboard=False, use_dashboard=True, **_):
        if state["down"]:
            raise ValueError("db down")  # strict and lenient reads both fail
        return cfg

    monkeypatch.setattr(runner, "load_config", config)
    calls = []

    async def recover(*a, **kw):
        calls.append(kw)
        return {"deferred": 1 if kw["defer_resume"] else 0}

    monkeypatch.setattr(runner, "recover_interrupted_jobs", recover)
    monkeypatch.setattr(runner, "_retry_open_checks", AsyncMock())
    monkeypatch.setattr(runner, "_db", lambda: object())
    sleeps = []
    real_sleep = asyncio.sleep

    async def fake_sleep(seconds):
        sleeps.append(seconds)
        await real_sleep(0)
        if len(sleeps) == 2:
            state["down"] = False
        if len(sleeps) > 3:
            raise asyncio.CancelledError

    monkeypatch.setattr(runner.asyncio, "sleep", fake_sleep)
    with pytest.raises(asyncio.CancelledError):
        await runner.run_forever(MagicMock(), "mira")
    # The runner kept going; check cleanup was retried while the policy was
    # down, the jobs were recovered once it was back, with the startup cutoff,
    # and nothing ran after that.
    assert [c["defer_resume"] for c in calls] == [True, True, False]
    assert len({c["cutoff"] for c in calls}) == 1


async def test_a_crashed_recovery_is_retried(monkeypatch):
    import asyncio

    cfg = MiraConfig(jobs=JobsConfig(sweep_enabled=False))
    monkeypatch.setattr(runner, "load_config", lambda **_: cfg)
    results = [RuntimeError("job db down"), {"incomplete": 1}, {}]
    calls = []

    async def recover(*a, **kw):
        calls.append(kw)
        r = results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(runner, "recover_interrupted_jobs", recover)
    monkeypatch.setattr(runner, "_retry_open_checks", AsyncMock())
    monkeypatch.setattr(runner, "_db", lambda: object())
    sleeps = []
    real_sleep = asyncio.sleep

    async def fake_sleep(seconds):
        sleeps.append(seconds)
        await real_sleep(0)
        if len(sleeps) > 3:
            raise asyncio.CancelledError

    monkeypatch.setattr(runner.asyncio, "sleep", fake_sleep)
    with pytest.raises(asyncio.CancelledError):
        await runner.run_forever(MagicMock(), "mira")
    assert len(calls) == 3  # crash, then an unread job list, then done


async def test_the_sweep_rereads_its_policy_after_recovery(monkeypatch):
    import asyncio

    on = MiraConfig(jobs=JobsConfig(sweep_enabled=True))
    off = MiraConfig(jobs=JobsConfig(sweep_enabled=False))
    state = {"cfg": on}
    monkeypatch.setattr(runner, "load_config", lambda **_: state["cfg"])
    results = [{"deferred": 1}, {}]

    async def recover(*a, **kw):
        if not results[1:]:
            state["cfg"] = off  # an admin turns the sweep off meanwhile
        return results.pop(0)

    monkeypatch.setattr(runner, "recover_interrupted_jobs", recover)
    monkeypatch.setattr(runner, "_retry_open_checks", AsyncMock())
    monkeypatch.setattr(runner, "_db", lambda: object())
    swept = AsyncMock()
    monkeypatch.setattr(runner, "sweep_once", swept)
    sleeps = []
    real_sleep = asyncio.sleep

    async def fake_sleep(seconds):
        sleeps.append(seconds)
        await real_sleep(0)
        if len(sleeps) > 1:
            raise asyncio.CancelledError

    monkeypatch.setattr(runner.asyncio, "sleep", fake_sleep)
    with pytest.raises(asyncio.CancelledError):
        await runner.run_forever(MagicMock(), "mira")
    swept.assert_not_awaited()


class TestPolicyOutage:
    async def test_a_requeued_row_whose_close_failed_is_closed_later(
        self, db, app_auth, monkeypatch
    ):
        jid = _job(db)
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        monkeypatch.setattr(runner, "_owed_closes", {})
        real_close = review_jobs.close_if_left
        real_get = review_jobs.get_job
        state = {"fail": True, "reads": 0}

        def get_job(d, job_id):
            state["reads"] += 1
            if state["reads"] == 3 and state["fail"]:  # the read after requeue
                raise RuntimeError("db read failed")
            return real_get(d, job_id)

        def close_if_left(*a, **k):
            if state["fail"]:
                raise RuntimeError("db write failed")
            return real_close(*a, **k)

        monkeypatch.setattr(review_jobs, "get_job", get_job)
        monkeypatch.setattr(review_jobs, "close_if_left", close_if_left)
        stats = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=AsyncMock()
        )
        assert stats.get("incomplete") == 1
        assert _status(db, jid) == "queued"
        assert jid in runner._owed_closes
        state["fail"] = False
        # Not during a policy outage.
        deferred = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=AsyncMock(), defer_resume=True
        )
        assert deferred.get("incomplete") == 1
        assert _status(db, jid) == "queued"
        stats = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=AsyncMock()
        )
        assert _status(db, jid) == "abandoned"
        assert stats["abandoned"] == 1
        assert runner._owed_closes == {}

    async def test_age_is_judged_on_the_refreshed_policy(self, db, app_auth, monkeypatch):
        jid = _job(db)
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        real_time = time.time
        monkeypatch.setattr(runner.time, "time", lambda: real_time() + 2 * 3600)
        # The startup limit (1 h) was raised to 24 h before the job's turn.
        monkeypatch.setattr(
            runner, "load_config", lambda **_: MiraConfig(jobs=JobsConfig(resume_max_age_hours=24))
        )
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(resume_max_age_hours=1), db=db, handler=handler
        )
        handler.assert_awaited_once()
        assert jid

    async def test_resume_turned_on_meanwhile_is_honoured(self, db, app_auth, monkeypatch):
        _job(db)
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        monkeypatch.setattr(
            runner, "load_config", lambda **_: MiraConfig(jobs=JobsConfig(resume_on_startup=True))
        )
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(resume_on_startup=False), db=db, handler=handler
        )
        handler.assert_awaited_once()

    async def test_an_expired_job_is_retired_without_github_calls(self, db, app_auth, monkeypatch):
        jid = _job(db)
        provider = MagicMock()
        provider.get_open_pr = AsyncMock(side_effect=AssertionError("GitHub called"))
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        real_time = time.time
        monkeypatch.setattr(runner.time, "time", lambda: real_time() + 2 * 3600)
        monkeypatch.setattr(
            runner, "load_config", lambda **_: MiraConfig(jobs=JobsConfig(resume_max_age_hours=1))
        )
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=AsyncMock()
        )
        provider.get_open_pr.assert_not_awaited()
        assert _status(db, jid) == "abandoned"

    async def test_resume_turned_off_meanwhile_is_honoured(self, db, app_auth, monkeypatch):
        jid = _job(db)
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        monkeypatch.setattr(
            runner, "load_config", lambda **_: MiraConfig(jobs=JobsConfig(resume_on_startup=False))
        )
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        handler.assert_not_awaited()
        assert _status(db, jid) == "abandoned"

    async def test_a_failed_close_keeps_recovery_pending(self, db, app_auth, monkeypatch):
        jid = _job(db)
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        monkeypatch.setattr(
            runner, "load_config", lambda **_: MiraConfig(jobs=JobsConfig(resume_on_startup=False))
        )

        def broken(*a, **k):
            raise RuntimeError("db write failed")

        monkeypatch.setattr(review_jobs, "close_if_left", broken)
        stats = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(resume_on_startup=False), db=db, handler=AsyncMock()
        )
        assert stats.get("incomplete") == 1
        assert _status(db, jid) == "queued"

    async def test_a_job_that_aged_while_waiting_is_not_resumed(self, db, app_auth, monkeypatch):
        jid = _job(db)
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        real_time = time.time
        state = {"later": 0.0}
        monkeypatch.setattr(runner.time, "time", lambda: real_time() + state["later"])

        def policy(**kw):
            state["later"] = 2 * 3600  # an earlier resumed review ran long
            return MiraConfig(jobs=JobsConfig(resume_max_age_hours=1))

        monkeypatch.setattr(runner, "load_config", policy)
        handler = AsyncMock()
        await runner.recover_interrupted_jobs(
            app_auth,
            "mira",
            cfg=JobsConfig(resume_max_age_hours=1),
            db=db,
            handler=handler,
        )
        handler.assert_not_awaited()
        assert _status(db, jid) == "abandoned"

    async def test_deferred_jobs_are_left_untouched(self, db, app_auth, monkeypatch):
        jid = _job(db)
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)
        stats = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=AsyncMock(), defer_resume=True
        )
        assert stats["deferred"] == 1
        assert _status(db, jid) == "queued"

    async def test_a_job_whose_policy_cannot_be_read_is_deferred(self, db, app_auth, monkeypatch):
        jid = _job(db)
        provider = FakeProvider(open_pr=_ref())
        monkeypatch.setattr(runner, "_provider", lambda *_: provider)

        def config(require_dashboard=False, **_):
            if require_dashboard:
                raise ValueError("db down")
            return MiraConfig()

        monkeypatch.setattr(runner, "load_config", config)
        handler = AsyncMock()
        stats = await runner.recover_interrupted_jobs(
            app_auth, "mira", cfg=JobsConfig(), db=db, handler=handler
        )
        assert stats["deferred"] == 1
        assert _status(db, jid) == "queued"
        handler.assert_not_awaited()

    def test_an_empty_stored_policy_is_not_an_empty_one(self):
        from mira.dashboard.db import AppDatabase

        app_db = AppDatabase("sqlite:///:memory:")
        app_db.set_setting(app_db._GLOBAL_OVERRIDES_KEY, "")
        assert app_db.get_global_review_overrides() == {}
        with pytest.raises(ValueError):
            app_db.get_global_review_overrides(strict=True)


def test_the_upgrade_copies_no_current_check_into_pending_cleanup(tmp_path):
    import sqlite3

    conn = sqlite3.connect(tmp_path / "pre.db")
    conn.execute(
        "CREATE TABLE review_jobs (id INTEGER PRIMARY KEY AUTOINCREMENT, platform TEXT NOT NULL "
        "DEFAULT 'github', owner TEXT NOT NULL, repo TEXT NOT NULL, pr_number INTEGER NOT NULL, "
        "head_sha TEXT NOT NULL, installation_id INTEGER NOT NULL DEFAULT 0, pr_title TEXT NOT "
        "NULL DEFAULT '', source TEXT NOT NULL DEFAULT 'webhook', sender TEXT NOT NULL DEFAULT '', "
        "status TEXT NOT NULL DEFAULT 'queued', attempts INTEGER NOT NULL DEFAULT 0, error_code "
        "TEXT NOT NULL DEFAULT '', created_at DOUBLE PRECISION NOT NULL DEFAULT 0, started_at "
        "DOUBLE PRECISION NOT NULL DEFAULT 0, finished_at DOUBLE PRECISION NOT NULL DEFAULT 0, "
        "updated_at DOUBLE PRECISION NOT NULL DEFAULT 0, check_open_before DOUBLE PRECISION NOT "
        "NULL DEFAULT 0, check_run_id BIGINT NOT NULL DEFAULT 0)"
    )
    conn.execute(
        "INSERT INTO review_jobs (owner, repo, pr_number, head_sha, status, check_open_before, "
        "check_run_id) VALUES ('o','r',1,'a','abandoned',100.0,7)"
    )
    conn.execute(
        "INSERT INTO review_jobs (owner, repo, pr_number, head_sha, status, check_run_id) "
        "VALUES ('o','r',2,'b','running',8)"
    )
    conn.commit()

    class Db:
        _sqlite_conn = conn

    review_jobs._ensure(Db())
    rows = conn.execute(
        "SELECT open_check_runs, check_open_before FROM review_jobs ORDER BY id"
    ).fetchall()
    # check_run_id may be a resumed attempt's live check: never marked
    # cancellable by id; the pending cutoff keeps its time-based cleanup.
    assert rows == [("", 100.0), ("", 0.0)]


class TestRequeueRecordsCleanup:
    def test_a_lost_requeue_records_no_pending_check(self, db):
        jid = _job(db)
        review_jobs.mark_running(db, jid)
        seen = review_jobs.get_job(db, jid).updated_at
        # Another worker takes over and records its own check meanwhile.
        db._sqlite_conn.execute(
            "UPDATE review_jobs SET check_run_id=9, updated_at=updated_at+1 WHERE id=?", (jid,)
        )
        db._sqlite_conn.commit()
        assert not review_jobs.requeue(
            db,
            jid,
            "resume",
            left_before=time.time(),
            seen_updated_at=seen,
            check_open_before=50.0,
        )
        job = review_jobs.get_job(db, jid)
        assert job.check_open_before == 0 and review_jobs.open_check_ids(job) == set()

    def test_a_requeue_records_the_interrupted_check(self, db):
        jid = _job(db)
        review_jobs.mark_running(db, jid)
        db._sqlite_conn.execute("UPDATE review_jobs SET check_run_id=7 WHERE id=?", (jid,))
        db._sqlite_conn.commit()
        seen = review_jobs.get_job(db, jid).updated_at
        assert review_jobs.requeue(
            db,
            jid,
            "resume",
            left_before=time.time(),
            seen_updated_at=seen,
            check_open_before=50.0,
        )
        job = review_jobs.get_job(db, jid)
        assert job.check_open_before == 50.0 and review_jobs.open_check_ids(job) == {7}
