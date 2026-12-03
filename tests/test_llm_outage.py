"""Model-service outages: parked reviews, the recovery worker, and the alerts."""

from __future__ import annotations

import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mira import llm_outage as lo
from mira import llm_outage_store as lo_store
from mira.config import MiraConfig, OutageConfig
from mira.dashboard.db import AppDatabase
from mira.exceptions import LLMError
from mira.models import ChunkFailure, PRInfo, ReviewComment, ReviewResult, Severity
from mira.outbound_webhooks import (
    AVAILABLE_EVENTS,
    LLM_OUTAGE,
    LLM_RECOVERED,
    render,
    sample_data,
)

CFG = OutageConfig(alert_after_failures=2, max_wait_hours=24)


@pytest.fixture
def db(tmp_path):
    database = AppDatabase(url=f"sqlite:///{tmp_path}/app.db", admin_password="admin")
    yield database
    database.close()


def _defer(db, number=1, sha="a" * 40, platform="github", now=None, **kw):
    return lo.defer_review(
        db,
        platform=platform,
        owner="o",
        repo="r",
        pr_number=number,
        head_sha=sha,
        installation_id=7,
        pr_title="Add widget",
        pr_url=f"https://example.test/o/r/pull/{number}",
        error_class="all_models_failed",
        now=now,
        **kw,
    )


def _all_failed():
    return LLMError("all_models_failed", primary_model="m", count=1, error="x")


def _failure(code="all_models_failed", idx=0):
    return ChunkFailure(chunk_index=idx, paths=[f"f{idx}.py"], reason="review failed", code=code)


# ── classification ──────────────────────────────────────────────────────


class TestClassification:
    def test_exception(self):
        exc = _all_failed()
        assert lo.exception_outage_class(exc) == "all_models_failed"
        assert lo.exception_outage_class(LLMError("completion_blocked", protocol="chat")) == ""
        assert lo.exception_outage_class(RuntimeError("boom")) == ""

    def test_result_all_chunks_failed_on_the_model(self):
        r = ReviewResult(failed_chunks=[_failure(idx=0), _failure(idx=1)], total_chunks=2)
        assert lo.result_outage_class(r) == "all_models_failed"
        assert not lo.result_proves_model_up(r)

    def test_partial_failure_is_not_an_outage(self):
        r = ReviewResult(failed_chunks=[_failure()], total_chunks=2)
        assert lo.result_outage_class(r) == ""
        assert lo.result_proves_model_up(r)

    def test_other_failure_reasons_are_not_an_outage(self):
        r = ReviewResult(failed_chunks=[_failure(code="")], total_chunks=1)
        assert lo.result_outage_class(r) == ""

    def test_result_with_comments_is_not_an_outage(self):
        comment = ReviewComment(
            path="a.py",
            line=1,
            end_line=None,
            severity=Severity.WARNING,
            category="bug",
            title="t",
            body="b",
            confidence=0.9,
        )
        r = ReviewResult(comments=[comment], failed_chunks=[_failure()], total_chunks=1)
        assert lo.result_outage_class(r) == ""

    def test_empty_result_proves_nothing(self):
        assert not lo.result_proves_model_up(ReviewResult())


# ── storage ─────────────────────────────────────────────────────────────


class TestDeferrals:
    def test_round_trip(self, db):
        assert _defer(db, now=1000.0)
        (d,) = lo.list_deferrals(db)
        assert (d.platform, d.owner, d.repo, d.pr_number) == ("github", "o", "r", 1)
        assert d.head_sha == "a" * 40 and d.installation_id == 7
        assert d.pr_title == "Add widget" and d.error_class == "all_models_failed"
        assert d.created_at == 1000.0 and d.expires_at == 1000.0 + 86400
        assert lo.count_deferrals(db) == 1

    def test_one_row_per_pr(self, db):
        _defer(db, number=1)
        _defer(db, number=1)
        _defer(db, number=2)
        assert [d.pr_number for d in lo.list_deferrals(db)] == [1, 2]

    def test_platform_scopes_the_key(self, db):
        _defer(db, number=1, platform="github")
        _defer(db, number=1, platform="gitlab")
        assert lo.count_deferrals(db) == 2

    def test_same_head_keeps_the_deadline(self, db):
        _defer(db, now=1000.0)
        _defer(db, now=5000.0)
        (d,) = lo.list_deferrals(db)
        assert d.created_at == 1000.0 and d.expires_at == 1000.0 + 86400
        assert d.epoch == 1

    def test_new_head_starts_a_new_deadline(self, db):
        _defer(db, now=1000.0)
        _defer(db, sha="b" * 40, now=5000.0)
        (d,) = lo.list_deferrals(db)
        assert d.head_sha == "b" * 40
        assert d.created_at == 5000.0 and d.expires_at == 5000.0 + 86400

    def test_unsupported_platform_or_missing_head_is_refused(self, db):
        assert not _defer(db, platform="bitbucket")
        assert not _defer(db, sha="")
        assert lo.count_deferrals(db) == 0

    def test_remove_respects_epoch(self, db):
        _defer(db)
        (d,) = lo.list_deferrals(db)
        _defer(db)  # parked again: epoch moves on
        lo.remove_deferral(db, d.id, d.epoch)
        assert lo.count_deferrals(db) == 1
        (d2,) = lo.list_deferrals(db)
        lo.remove_deferral(db, d2.id, d2.epoch)
        assert lo.count_deferrals(db) == 0

    def test_clear_for_pr(self, db):
        _defer(db, number=1)
        _defer(db, number=2)
        lo.clear_for_pr(db, "github", "o", "r", 1)
        assert [d.pr_number for d in lo.list_deferrals(db)] == [2]

    def test_postgres_ddl_is_portable(self):
        assert "SERIAL PRIMARY KEY" in lo._PG_DDL
        assert "AUTOINCREMENT" not in lo._PG_DDL


# ── alert state ─────────────────────────────────────────────────────────


class TestAlertState:
    def test_alert_fires_once_at_the_threshold(self, db):
        kw = {"error_class": "all_models_failed", "endpoints": ["m1", "m2"], "threshold": 2}
        assert lo.note_failure(db, now=1000.0, **kw) is None
        payload = lo.note_failure(db, now=1900.0, **kw)
        assert payload is not None
        assert payload["failures"] == 2 and payload["endpoints"] == ["m1", "m2"]
        assert payload["since"] == "1970-01-01T00:16:40Z"
        assert payload["error_class"] == "all_models_failed"
        # The same outage never alerts again.
        assert lo.note_failure(db, now=2800.0, **kw) is None
        assert lo.note_failure(db, now=3700.0, **kw) is None

    def test_recovery_notified_once_after_an_alert(self, db):
        kw = {"error_class": "all_models_failed", "endpoints": ["m"], "threshold": 2}
        lo.note_failure(db, **kw)
        lo.note_failure(db, **kw)
        _defer(db)
        payload = lo.note_success(db)
        assert payload is not None and payload["pending_reviews"] == 1
        assert lo.note_success(db) is None

    def test_success_below_the_threshold_is_silent_and_resets_the_streak(self, db):
        kw = {"error_class": "all_models_failed", "endpoints": ["m"], "threshold": 2}
        assert lo.note_failure(db, **kw) is None
        assert lo.note_success(db) is None
        # The streak starts over: one more failure is the first again.
        assert lo.note_failure(db, **kw) is None

    def test_new_outage_alerts_again(self, db):
        kw = {"error_class": "all_models_failed", "endpoints": ["m"], "threshold": 2}
        lo.note_failure(db, **kw)
        assert lo.note_failure(db, **kw) is not None
        lo.note_success(db)
        lo.note_failure(db, **kw)
        assert lo.note_failure(db, **kw) is not None

    def test_payload_has_no_pr_content(self, db):
        _defer(db)
        kw = {"error_class": "all_models_failed", "endpoints": ["m"], "threshold": 1}
        payload = lo.note_failure(db, **kw)
        assert set(payload) == {
            "since",
            "occurred_at",
            "failures",
            "endpoints",
            "error_class",
            "pending_reviews",
        }


# ── webhook events ──────────────────────────────────────────────────────


class TestWebhookEvents:
    def test_events_are_offered(self):
        values = {e["value"] for e in AVAILABLE_EVENTS}
        assert {LLM_OUTAGE, LLM_RECOVERED} <= values

    @pytest.mark.parametrize("event", [LLM_OUTAGE, LLM_RECOVERED])
    @pytest.mark.parametrize("fmt", ["slack", "teams", "generic"])
    def test_render(self, event, fmt):
        body = render(event, sample_data(event), fmt)
        assert body
        assert "primary-model" in str(body) or event == LLM_RECOVERED

    def test_generic_payload_is_the_data_as_given(self):
        data = {"since": "x", "endpoints": ["m"], "pending_reviews": 2}
        assert render(LLM_OUTAGE, data, "generic")["data"] == data


# ── review-path hooks ───────────────────────────────────────────────────


class TestHooks:
    async def test_outage_parks_counts_and_alerts_once(self, db):
        provider = MagicMock()
        provider.get_pr_info = AsyncMock(return_value=MagicMock(head_sha="c" * 40))
        sent: list[tuple[str, dict]] = []

        async def fake_dispatch(event, payload):
            sent.append((event, payload))

        kw = {
            "platform": "github",
            "owner": "o",
            "repo": "r",
            "pr_url": "https://example.test/o/r/pull/1",
            "installation_id": 7,
            "error_class": "all_models_failed",
            "cfg": CFG,
            "db": db,
        }
        with patch.object(lo, "_dispatch", fake_dispatch):
            await lo.on_review_outage(provider, number=1, **kw)
            assert sent == []  # one failure is not an alert
            await lo.on_review_outage(provider, number=2, head_sha="d" * 40, **kw)
            await lo.on_review_outage(provider, number=3, head_sha="e" * 40, **kw)
        assert [e for e, _ in sent] == [LLM_OUTAGE]
        assert sent[0][1]["pending_reviews"] == 2
        heads = {d.pr_number: d.head_sha for d in lo.list_deferrals(db)}
        assert heads == {1: "c" * 40, 2: "d" * 40, 3: "e" * 40}

    async def test_disabled_does_nothing(self, db):
        await lo.on_review_outage(
            MagicMock(),
            platform="github",
            owner="o",
            repo="r",
            number=1,
            pr_url="u",
            head_sha="a" * 40,
            error_class="all_models_failed",
            cfg=OutageConfig(enabled=False),
            db=db,
        )
        assert lo.count_deferrals(db) == 0
        assert lo.load_state(db) == {}

    async def test_unreadable_head_parks_nothing_but_never_raises(self, db):
        provider = MagicMock()
        provider.get_pr_info = AsyncMock(side_effect=RuntimeError("down"))
        await lo.on_review_outage(
            provider,
            platform="github",
            owner="o",
            repo="r",
            number=1,
            pr_url="u",
            error_class="all_models_failed",
            cfg=CFG,
            db=db,
        )
        assert lo.count_deferrals(db) == 0

    async def test_successful_review_clears_the_pr_and_ends_the_outage(self, db):
        _defer(db, number=1)
        _defer(db, number=2)
        kw = {"error_class": "all_models_failed", "endpoints": ["m"], "threshold": 1}
        lo.note_failure(db, **kw)
        sent: list[str] = []

        async def fake_dispatch(event, payload):
            sent.append(event)

        with patch.object(lo, "_dispatch", fake_dispatch):
            await lo.on_review_ok("github", "o", "r", 1, db=db)
            await lo.on_review_ok("github", "o", "r", 2, db=db)
        assert sent == [LLM_RECOVERED]
        assert lo.count_deferrals(db) == 0


# ── the worker ──────────────────────────────────────────────────────────


def _hooks(redispatch=None, expire=None):
    return {
        "github": lo.PlatformHooks(
            redispatch=redispatch or AsyncMock(return_value=True),
            expire=expire or AsyncMock(),
        )
    }


def _probe(*results):
    outcomes = iter(results)
    calls = []

    async def probe():
        calls.append(1)
        return next(outcomes)

    probe.calls = calls  # type: ignore[attr-defined]
    return probe


class TestWorker:
    async def test_nothing_waiting_means_no_probe(self, db):
        probe = _probe((True, ""))
        stats = await lo.tick(db, _hooks(), cfg=CFG, probe=probe)
        assert probe.calls == [] and stats["retried"] == 0

    async def test_probe_failure_counts_and_alerts_at_the_second_failure(self, db):
        _defer(db)
        sent: list[tuple[str, dict]] = []

        async def fake_dispatch(event, payload):
            sent.append((event, payload))

        hooks = _hooks()
        probe = _probe((False, "all_models_failed"), (False, "all_models_failed"))
        with patch.object(lo, "_dispatch", fake_dispatch):
            # One failure was recorded when the review was abandoned.
            lo.note_failure(
                db,
                error_class="all_models_failed",
                endpoints=["m"],
                threshold=CFG.alert_after_failures,
            )
            await lo.tick(db, hooks, cfg=CFG, probe=probe)
            await lo.tick(db, hooks, cfg=CFG, probe=probe)
        assert [e for e, _ in sent] == [LLM_OUTAGE]
        hooks["github"].redispatch.assert_not_awaited()
        assert lo.count_deferrals(db) == 1

    async def test_recovery_retries_each_review_exactly_once(self, db):
        _defer(db, number=1)
        _defer(db, number=2)
        lo.note_failure(db, error_class="all_models_failed", endpoints=["m"], threshold=1)
        sent: list[str] = []

        async def fake_dispatch(event, payload):
            sent.append(event)

        hooks = _hooks()
        probe = _probe((True, ""), (True, ""))
        with patch.object(lo, "_dispatch", fake_dispatch):
            first = await lo.tick(db, hooks, cfg=CFG, probe=probe)
            second = await lo.tick(db, hooks, cfg=CFG, probe=probe)
        assert first["retried"] == 2
        assert hooks["github"].redispatch.await_count == 2
        assert sent == [LLM_RECOVERED]
        assert lo.count_deferrals(db) == 0
        assert second["retried"] == 0
        assert len(probe.calls) == 1  # nothing waits and no outage is open: no probe

    async def test_changed_head_or_closed_pr_is_dropped(self, db):
        _defer(db)
        redispatch = AsyncMock(return_value=False)  # the hook found a new head
        stats = await lo.tick(db, _hooks(redispatch=redispatch), cfg=CFG, probe=_probe((True, "")))
        assert stats["dropped"] == 1 and stats["retried"] == 0
        assert lo.count_deferrals(db) == 0

    async def test_expired_review_is_dropped_and_the_pr_told(self, db):
        _defer(db, number=1, now=time.time() - 3 * 86400)
        _defer(db, number=2)
        expire = AsyncMock()
        redispatch = AsyncMock(return_value=True)
        stats = await lo.tick(
            db,
            _hooks(redispatch=redispatch, expire=expire),
            cfg=CFG,
            probe=_probe((False, "all_models_failed")),
        )
        assert stats["expired"] == 1
        expire.assert_awaited_once()
        assert expire.await_args.args[0].pr_number == 1
        assert [d.pr_number for d in lo.list_deferrals(db)] == [2]
        redispatch.assert_not_awaited()

    async def test_a_review_that_fails_again_stays_parked_and_stops_the_pass(self, db):
        _defer(db, number=1)
        _defer(db, number=2)

        async def redispatch(entry):
            # What run_pr_review does when the model is down again.
            _defer(db, number=entry.pr_number, sha=entry.head_sha)
            return True

        hook = AsyncMock(side_effect=redispatch)
        stats = await lo.tick(db, _hooks(redispatch=hook), cfg=CFG, probe=_probe((True, "")))
        assert hook.await_count == 1  # the second review was not started
        assert sorted(d.pr_number for d in lo.list_deferrals(db)) == [1, 2]
        assert stats["waiting"] >= 1

    async def test_redispatch_error_does_not_stop_the_other_reviews(self, db):
        _defer(db, number=1)
        _defer(db, number=2)
        hook = AsyncMock(side_effect=[RuntimeError("x"), True])
        stats = await lo.tick(db, _hooks(redispatch=hook), cfg=CFG, probe=_probe((True, "")))
        assert hook.await_count == 2
        assert stats["retried"] == 1
        # The one that could not start stays parked for the next tick.
        assert [d.pr_number for d in lo.list_deferrals(db)] == [1]
        assert lo.list_deferrals(db)[0].head_sha == "a" * 40

    async def test_recovery_alert_without_waiting_reviews(self, db):
        kw = {"error_class": "all_models_failed", "endpoints": ["m"], "threshold": 1}
        lo.note_failure(db, **kw)
        sent: list[str] = []

        async def fake_dispatch(event, payload):
            sent.append(event)

        with patch.object(lo, "_dispatch", fake_dispatch):
            await lo.tick(db, _hooks(), cfg=CFG, probe=_probe((True, "")))
        assert sent == [LLM_RECOVERED]

    async def test_a_platform_without_hooks_is_left_for_the_worker_that_has_them(self, db):
        _defer(db, platform="gitlab")
        _defer(db, number=2, platform="gitlab", now=time.time() - 3 * 86400)
        hooks = _hooks()
        probe = _probe((True, ""))
        stats = await lo.tick(db, hooks, cfg=CFG, probe=probe)
        assert stats["dropped"] == 0 and stats["expired"] == 0
        assert lo.count_deferrals(db) == 2
        hooks["github"].redispatch.assert_not_awaited()
        hooks["github"].expire.assert_not_awaited()
        assert probe.calls  # health probing does not depend on the platform filter


# ── platform hooks ──────────────────────────────────────────────────────


class TestPlatformHooks:
    def _entry(self, platform="github"):
        return lo.Deferral(
            id=1,
            platform=platform,
            owner="o",
            repo="r",
            pr_number=5,
            head_sha="a" * 40,
            installation_id=7,
            pr_title="t",
            pr_url="https://example.test/o/r/pull/5",
            error_class="all_models_failed",
            epoch=0,
            created_at=0.0,
            expires_at=1.0,
        )

    def _app_auth(self):
        auth = MagicMock()
        auth.get_installation_token = AsyncMock(return_value="tok")
        auth.get_bot_identity = AsyncMock(return_value=None)
        return auth

    def test_hooks_only_for_configured_platforms(self):
        assert set(lo.build_hooks(app_auth=self._app_auth(), bot_name="mira")) == {"github"}
        assert set(lo.build_hooks(gitlab_auth=MagicMock(), bot_name="mira")) == {"gitlab"}
        assert lo.build_hooks(bot_name="mira") == {}

    async def test_github_drops_when_head_moved(self):
        provider = MagicMock()
        provider.get_open_pr = AsyncMock(return_value=MagicMock(head_sha="b" * 40))
        with patch("mira.providers.create_provider", return_value=provider):
            hooks = lo.build_hooks(app_auth=self._app_auth(), bot_name="mira")
            assert await hooks["github"].redispatch(self._entry()) is False

    async def test_github_preflight_refusal_ends_the_deferral(self):
        from github import GithubException

        from mira.exceptions import ProviderError

        provider = MagicMock()
        missing = ProviderError("Failed to fetch PR: not found")
        missing.__cause__ = GithubException(404, {"message": "Not Found"}, None)
        provider.get_open_pr = AsyncMock(side_effect=missing)
        with patch("mira.providers.create_provider", return_value=provider):
            hooks = lo.build_hooks(app_auth=self._app_auth(), bot_name="mira")
            assert await hooks["github"].redispatch(self._entry()) is True

    async def test_github_drops_closed_pr(self):
        provider = MagicMock()
        provider.get_open_pr = AsyncMock(return_value=None)
        with patch("mira.providers.create_provider", return_value=provider):
            hooks = lo.build_hooks(app_auth=self._app_auth(), bot_name="mira")
            assert await hooks["github"].redispatch(self._entry()) is False

    async def test_gitlab_preflight_refusal_ends_the_deferral(self):
        # A 403 on the preflight read would fail the same way again: the row
        # goes instead of waiting to expire as a "model outage".
        from mira.exceptions import ProviderError

        auth = MagicMock()
        auth.get_token = AsyncMock(return_value="tok")
        auth.get_bot_identity = AsyncMock(return_value=None)
        provider = MagicMock()
        provider.get_pr_info = AsyncMock(side_effect=ProviderError("GitLab GET /mr → 403: denied"))
        with patch("mira.providers.create_provider", return_value=provider):
            hooks = lo.build_hooks(gitlab_auth=auth, bot_name="mira")
            assert await hooks["gitlab"].redispatch(self._entry("gitlab")) is True
        provider.get_pr_info = AsyncMock(side_effect=ProviderError("GitLab GET /mr → 502: x"))
        with patch("mira.providers.create_provider", return_value=provider):
            hooks = lo.build_hooks(gitlab_auth=auth, bot_name="mira")
            with pytest.raises(ProviderError):
                await hooks["gitlab"].redispatch(self._entry("gitlab"))

    async def test_gitlab_drops_when_head_moved_and_reviews_when_unchanged(self):
        auth = MagicMock()
        auth.get_token = AsyncMock(return_value="tok")
        auth.get_bot_identity = AsyncMock(return_value=None)
        provider = MagicMock()
        info = PRInfo(
            title="t",
            description="",
            base_branch="main",
            head_branch="f",
            url="u",
            number=5,
            owner="o",
            repo="r",
            head_sha="b" * 40,
            pr_state="open",
            labels=[],
        )
        provider.get_pr_info = AsyncMock(return_value=info)
        review = AsyncMock(return_value=MagicMock())
        with (
            patch("mira.providers.create_provider", return_value=provider),
            patch("mira.platforms.handlers.run_pr_review", review),
        ):
            hooks = lo.build_hooks(gitlab_auth=auth, bot_name="mira")
            entry = self._entry("gitlab")
            assert await hooks["gitlab"].redispatch(entry) is False
            review.assert_not_awaited()
            info.head_sha = entry.head_sha
            assert await hooks["gitlab"].redispatch(entry) is True
        review.assert_awaited_once()
        assert review.await_args.kwargs["expected_head_sha"] == entry.head_sha
        assert review.await_args.kwargs["platform"] == "gitlab"

    async def test_expiry_notice_names_the_command_and_no_pr_content(self):
        auth = MagicMock()
        auth.get_token = AsyncMock(return_value="tok")
        provider = MagicMock()
        info = PRInfo(
            title="secret title",
            description="secret body",
            base_branch="main",
            head_branch="f",
            url="u",
            number=5,
            owner="o",
            repo="r",
            pr_state="open",
        )
        provider.get_pr_info = AsyncMock(return_value=info)
        provider.post_comment = AsyncMock()
        with patch("mira.providers.create_provider", return_value=provider):
            hooks = lo.build_hooks(gitlab_auth=auth, bot_name="mira")
            await hooks["gitlab"].expire(self._entry("gitlab"))
        body = provider.post_comment.await_args.args[1]
        assert "@mira review" in body and "24 hours" in body
        assert "secret" not in body

    async def test_expiry_notice_skipped_for_a_closed_pr(self):
        auth = MagicMock()
        auth.get_token = AsyncMock(return_value="tok")
        provider = MagicMock()
        provider.get_pr_info = AsyncMock(return_value=MagicMock(pr_state="merged"))
        provider.post_comment = AsyncMock()
        with patch("mira.providers.create_provider", return_value=provider):
            hooks = lo.build_hooks(gitlab_auth=auth, bot_name="mira")
            await hooks["gitlab"].expire(self._entry("gitlab"))
        provider.post_comment.assert_not_awaited()


# ── wiring into run_pr_review ───────────────────────────────────────────


@patch("mira.platforms.handlers.ReviewEngine")
@patch("mira.platforms.handlers.create_llm")
@patch("mira.platforms.handlers.load_config")
class TestRunPrReviewWiring:
    async def _run(self, mock_config, engine_cls, **kw):
        from mira.platforms.handlers import run_pr_review

        mock_config.return_value = MagicMock()
        engine_cls.return_value = engine = AsyncMock()
        return engine, run_pr_review(
            MagicMock(),
            "o",
            "r",
            1,
            "https://example.test/o/r/pull/1",
            False,
            "mira",
            expected_head_sha="a" * 40,
            installation_id=7,
            **kw,
        )

    async def test_all_models_failed_exception_is_reported(self, mock_config, _llm, engine_cls):
        engine, call = await self._run(mock_config, engine_cls)
        engine.review_pr = AsyncMock(side_effect=_all_failed())
        with (
            patch.object(lo, "on_review_outage", new=AsyncMock()) as outage,
            pytest.raises(LLMError),
        ):
            await call
        outage.assert_awaited_once()
        kw = outage.await_args.kwargs
        assert kw["error_class"] == "all_models_failed" and kw["head_sha"] == "a" * 40
        assert kw["installation_id"] == 7 and kw["platform"] == "github"

    async def test_failed_result_is_reported(self, mock_config, _llm, engine_cls):
        engine, call = await self._run(mock_config, engine_cls)
        engine.review_pr = AsyncMock(
            return_value=ReviewResult(failed_chunks=[_failure()], total_chunks=1)
        )
        with patch.object(lo, "on_review_outage", new=AsyncMock()) as outage:
            await call
        outage.assert_awaited_once()

    async def test_a_pending_retry_is_not_reported(self, mock_config, _llm, engine_cls):
        from mira.core.review_retry import RetryAttempt

        engine, call = await self._run(
            mock_config, engine_cls, retry=RetryAttempt(number=1, max_attempts=3, next_delay=60.0)
        )
        engine.review_pr = AsyncMock(side_effect=_all_failed())
        with (
            patch.object(lo, "on_review_outage", new=AsyncMock()) as outage,
            pytest.raises(LLMError),
        ):
            await call
        outage.assert_not_awaited()

    async def test_a_review_the_model_answered_ends_the_outage(self, mock_config, _llm, engine_cls):
        engine, call = await self._run(mock_config, engine_cls)
        engine.review_pr = AsyncMock(
            return_value=ReviewResult(summary="ok", total_chunks=2, failed_chunks=[_failure()])
        )
        with (
            patch.object(lo, "on_review_outage", new=AsyncMock()) as outage,
            patch.object(lo, "on_review_ok", new=AsyncMock()) as ok,
        ):
            await call
        outage.assert_not_awaited()
        ok.assert_awaited_once_with("github", "o", "r", 1, complete=False)


def test_config_defaults():
    cfg = MiraConfig().outage
    assert cfg.enabled and cfg.probe_interval_minutes == 15
    assert cfg.max_wait_hours == 24 and cfg.alert_after_failures == 2


def test_probe_reports_error_class_only():
    llm = MagicMock()
    llm.complete = AsyncMock(side_effect=_all_failed())
    with (
        patch("mira.llm._create_single", return_value=llm),
        patch("mira.dashboard.models_config.llm_config_for"),
    ):
        import asyncio

        ok, code = asyncio.run(lo.probe_model_service())
    assert (ok, code) == (False, "all_models_failed")


def _unused(_: Any) -> None:  # pragma: no cover - keeps the typing import used
    pass


# ── review round 1 fixes ────────────────────────────────────────────────


class TestClaimAndFlags:
    def test_two_workers_cannot_claim_the_same_row(self, db):
        _defer(db)
        (d,) = lo.list_deferrals(db)
        assert lo.claim_deferral(db, d, "w1")
        assert not lo.claim_deferral(db, d, "w2")
        lo.release_deferral(db, d, "w1")
        assert lo.claim_deferral(db, d, "w2")

    def test_stale_claim_can_be_taken_over(self, db):
        _defer(db)
        (d,) = lo.list_deferrals(db)
        assert lo.claim_deferral(db, d, "w1", now=1000.0)
        assert lo.claim_deferral(db, d, "w2", now=1000.0 + lo.CLAIM_TTL_SECONDS + 1)

    def test_full_diff_round_trip(self, db):
        _defer(db, full_diff=True)
        assert lo.list_deferrals(db)[0].full_diff is True
        _defer(db, full_diff=False)
        assert lo.list_deferrals(db)[0].full_diff is False

    def test_has_deferral_matches_the_head(self, db):
        _defer(db)
        assert lo.has_deferral(db, "github", "o", "r", 1, "a" * 40)
        assert not lo.has_deferral(db, "github", "o", "r", 1, "b" * 40)
        assert not lo.has_deferral(db, "gitlab", "o", "r", 1, "a" * 40)

    async def test_busy_slot_keeps_the_row(self, db):
        _defer(db)
        hook = AsyncMock(side_effect=RuntimeError("review slot busy"))
        await lo.tick(db, _hooks(redispatch=hook), cfg=CFG, probe=_probe((True, "")))
        assert lo.count_deferrals(db) == 1


async def test_probe_reaches_a_healthy_backup_after_a_hung_primary():
    import asyncio

    async def hang(*a, **k):
        await asyncio.sleep(10)

    hung = MagicMock()
    hung.complete = hang
    healthy = MagicMock()
    healthy.complete = AsyncMock(return_value="ok")
    base = MagicMock()
    base.fallbacks = [MagicMock(api_key="k", api_key_env="")]
    with (
        patch("mira.dashboard.models_config.llm_config_for", return_value=base),
        patch("mira.llm._create_single", return_value=hung),
        patch("mira.llm.fallback_chain.create_backup", return_value=healthy),
    ):
        assert await lo.probe_model_service(timeout=0.05) == (True, "")


class TestHooksRound1:
    def _entry(self, **kw):
        base = {
            "id": 1,
            "platform": "github",
            "owner": "o",
            "repo": "r",
            "pr_number": 5,
            "head_sha": "a" * 40,
            "installation_id": 7,
            "pr_title": "t",
            "pr_url": "https://example.test/o/r/pull/5",
            "error_class": "all_models_failed",
            "epoch": 0,
            "created_at": 0.0,
            "expires_at": 1.0,
        }
        base.update(kw)
        return lo.Deferral(**base)

    async def test_expiry_notice_skipped_when_head_moved(self):
        auth = MagicMock()
        auth.get_token = AsyncMock(return_value="tok")
        provider = MagicMock()
        provider.get_pr_info = AsyncMock(return_value=MagicMock(pr_state="open", head_sha="b" * 40))
        provider.post_comment = AsyncMock()
        with patch("mira.providers.create_provider", return_value=provider):
            hooks = lo.build_hooks(gitlab_auth=auth, bot_name="mira")
            await hooks["gitlab"].expire(self._entry(platform="gitlab"))
        provider.post_comment.assert_not_awaited()

    async def test_gitlab_busy_slot_raises_and_branch_policy_drops(self):
        auth = MagicMock()
        auth.get_token = AsyncMock(return_value="tok")
        auth.get_bot_identity = AsyncMock(return_value=None)
        provider = MagicMock()
        info = PRInfo(
            title="t",
            description="",
            base_branch="main",
            head_branch="f",
            url="u",
            number=5,
            owner="o",
            repo="r",
            head_sha="a" * 40,
            pr_state="open",
            labels=[],
        )
        provider.get_pr_info = AsyncMock(return_value=info)
        entry = self._entry(platform="gitlab")
        with (
            patch("mira.providers.create_provider", return_value=provider),
            patch("mira.platforms.handlers.run_pr_review", AsyncMock(return_value=None)),
        ):
            hooks = lo.build_hooks(gitlab_auth=auth, bot_name="mira")
            with pytest.raises(RuntimeError):
                await hooks["gitlab"].redispatch(entry)
        with (
            patch("mira.providers.create_provider", return_value=provider),
            patch(
                "mira.platforms.base_branch_policy.base_branch_is_filtered",
                return_value=True,
            ),
            patch("mira.platforms.handlers.run_pr_review", AsyncMock()) as review,
        ):
            hooks = lo.build_hooks(gitlab_auth=auth, bot_name="mira")
            assert await hooks["gitlab"].redispatch(entry) is False
        review.assert_not_awaited()

    async def test_github_replay_keeps_full_diff(self):
        provider = MagicMock()
        provider.get_open_pr = AsyncMock(return_value=MagicMock(head_sha="a" * 40))
        auth = MagicMock()
        auth.get_bot_identity = AsyncMock(return_value=None)
        handler = AsyncMock()
        with (
            patch("mira.providers.create_provider", return_value=provider),
            patch("mira.review_job_runner._policy_reason", return_value=None),
            patch("mira.review_job_runner.build_payload", return_value={}),
            patch("mira.review_job_runner._visibility", return_value=False),
            patch.object(lo, "_app_db", return_value=MagicMock()),
            patch("mira.platforms.github.webhook.handle_pull_request", handler),
        ):
            hooks = lo.build_hooks(app_auth=auth, bot_name="mira")
            await hooks["github"].redispatch(self._entry(full_diff=True))
            await hooks["github"].redispatch(self._entry())
        assert handler.await_args_list[0].kwargs == {"full_diff": True, "push_triggered": False}
        assert handler.await_args_list[1].kwargs == {"push_triggered": False}


def test_gitlab_state_words():
    from mira.providers.gitlab import _gitlab_pr_state

    assert _gitlab_pr_state("opened") == "open"
    assert _gitlab_pr_state("merged") == "merged"
    assert _gitlab_pr_state("locked") == "closed"
    assert _gitlab_pr_state(None) == ""


def test_sweep_skips_a_parked_head(db):
    from mira import review_job_runner as runner
    from mira.models import OpenPRRef

    _defer(db, number=3)
    ref = OpenPRRef(
        number=3,
        title="t",
        url="u",
        body="",
        head_sha="a" * 40,
        head_ref="f",
        base_ref="main",
        author="someone",
        labels_known=True,
    )
    assert runner._skip_reason(ref, "o", "r", MiraConfig(), ["mira"], "mira", db) == "model-outage"


async def test_agentic_loop_carries_the_outage_code():
    from mira.core.passes import agentic_review_loop

    llm = MagicMock()
    llm.complete_agentic = AsyncMock(side_effect=_all_failed())
    result = await agentic_review_loop(llm, [{"role": "user", "content": "x"}], MagicMock())
    assert not result.raw_arguments
    assert result.error_code == "all_models_failed"


# ── review round 2 ──────────────────────────────────────────────────────


def _bare_http_error(status=500):
    from mira.exceptions import NonRetriableLLMError

    if 400 <= status < 500 and status != 429:
        return NonRetriableLLMError("api_error", status=status, body="b")
    return LLMError("api_error", status=status, body="b")


class TestSingleProviderOutage:
    def test_exhausted_service_failure_is_an_outage(self):
        primary = _bare_http_error(500)
        exc = LLMError("completion_failed", model="m", error=primary)
        exc.__cause__ = primary
        assert lo.exception_outage_class(exc) == "all_models_failed"

    def test_transport_failure_is_an_outage(self):
        import httpx

        cause = httpx.ConnectTimeout("t")
        exc = LLMError("completion_failed", model="m", error=cause)
        exc.__cause__ = cause
        assert lo.exception_outage_class(exc) == "all_models_failed"

    def test_refusals_and_bad_answers_are_not(self):
        from mira.exceptions import NonRetriableLLMError, StructuredOutputError

        blocked = NonRetriableLLMError("completion_blocked", protocol="http")
        wrapped = LLMError("completion_failed", model="m", error=blocked)
        wrapped.__cause__ = blocked
        assert lo.exception_outage_class(wrapped) == ""
        client = _bare_http_error(401)
        wrapped = LLMError("completion_failed", model="m", error=client)
        wrapped.__cause__ = client
        assert lo.exception_outage_class(wrapped) == ""
        prose = StructuredOutputError("structured_output", model="m", tool="t", excerpt="x")
        assert lo.exception_outage_class(prose) == ""
        assert lo.exception_outage_class(LLMError("completion_failed", model="m", error="x")) == ""

    async def test_real_factory_single_provider_500_parks_the_review(self, db):
        """No ``llm.fallbacks``: create_llm returns the bare provider, and a
        stub endpoint that always answers 500 still ends in a deferral."""
        import httpx

        from mira.config import LLMConfig
        from mira.core.passes import _coded
        from mira.llm import create_llm

        cfg = LLMConfig(model="m", base_url="https://stub.example/v1", api_key="k", max_retries=1)
        llm = create_llm(cfg)
        assert not hasattr(llm, "_backups")  # not the chain
        transport = httpx.MockTransport(lambda request: httpx.Response(500, text="boom"))
        real = httpx.AsyncClient

        def client(*a, **k):
            k["transport"] = transport
            return real(*a, **k)

        with patch("httpx.AsyncClient", client), pytest.raises(LLMError) as err:
            await llm.complete([{"role": "user", "content": "x"}], json_mode=False)
        assert lo.exception_outage_class(err.value) == "all_models_failed"
        assert _coded(err.value, "x").code == "all_models_failed"
        assert lo.defer_review(
            db,
            platform="github",
            owner="o",
            repo="r",
            pr_number=1,
            head_sha="a" * 40,
            error_class=lo.exception_outage_class(err.value),
        )
        assert lo.count_deferrals(db) == 1


class TestProbeCredentialGuard:
    async def test_backup_with_unset_named_key_is_not_contacted(self, monkeypatch):
        from mira.config import FallbackModelConfig, LLMConfig

        monkeypatch.delenv("BACKUP_KEY_UNSET", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "primary-secret")
        llm_cfg = LLMConfig(
            model="m",
            base_url="https://primary.example/v1",
            api_key="k",
            fallbacks=[
                FallbackModelConfig(
                    model="b", base_url="https://backup.example/v1", api_key_env="BACKUP_KEY_UNSET"
                )
            ],
        )
        primary = MagicMock()
        primary.complete = AsyncMock(side_effect=_all_failed())
        with (
            patch("mira.dashboard.models_config.llm_config_for", return_value=llm_cfg),
            patch("mira.llm._create_single", return_value=primary),
            patch("mira.llm.fallback_chain.create_backup") as backup,
        ):
            ok, code = await lo.probe_model_service(timeout=1)
        assert (ok, code) == (False, "fallback_key_missing")
        backup.assert_not_called()


class TestGithubReplayOutcome:
    def _run(self, outcome):
        from mira.platforms.github import webhook

        provider = MagicMock()
        provider.get_open_pr = AsyncMock(return_value=MagicMock(head_sha="a" * 40))
        auth = MagicMock()
        auth.get_bot_identity = AsyncMock(return_value=None)
        handler = AsyncMock(return_value=outcome)
        entry = TestPlatformHooks()._entry()
        return provider, auth, handler, entry, webhook

    @pytest.mark.parametrize("outcome", ["not_run"])
    async def test_a_review_that_did_not_run_keeps_the_row(self, outcome):
        provider, auth, handler, entry, _ = self._run(outcome)
        with (
            patch("mira.providers.create_provider", return_value=provider),
            patch("mira.review_job_runner._policy_reason", return_value=None),
            patch("mira.review_job_runner.build_payload", return_value={}),
            patch("mira.review_job_runner._visibility", return_value=False),
            patch.object(lo, "_app_db", return_value=MagicMock()),
            patch("mira.platforms.github.webhook.handle_pull_request", handler),
        ):
            hooks = lo.build_hooks(app_auth=auth, bot_name="mira")
            with pytest.raises(RuntimeError):
                await hooks["github"].redispatch(entry)

    async def test_busy_slot_through_the_real_handler_keeps_the_deferral(self, db, caplog):
        from mira.platforms.github import webhook

        _defer(db, number=5)
        provider = MagicMock()
        provider.get_open_pr = AsyncMock(return_value=MagicMock(head_sha="a" * 40))
        auth = MagicMock()
        auth.get_bot_identity = AsyncMock(return_value=None)
        payload = {
            "pull_request": {"number": 5, "title": "t", "head": {"sha": "a" * 40}},
            "repository": {"owner": {"login": "o"}, "name": "r", "private": False},
            "installation": {"id": 7},
            "sender": {"login": "u"},
        }

        async def busy(*a, **k):
            return None  # run_pr_review: another review holds the slot

        with (
            patch("mira.providers.create_provider", return_value=provider),
            patch("mira.review_job_runner._policy_reason", return_value=None),
            patch("mira.review_job_runner.build_payload", return_value=payload),
            patch("mira.review_job_runner._visibility", return_value=False),
            patch.object(lo, "_app_db", return_value=db),
            patch.object(webhook, "run_pr_review", busy),
            patch.object(webhook, "create_provider", return_value=provider),
            patch.object(webhook, "_record_pr_contribution"),
        ):
            hooks = lo.build_hooks(app_auth=auth, bot_name="mira")
            stats = await lo.tick(db, hooks, cfg=CFG, probe=_probe((True, "")), now=time.time() + 1)
        assert stats["retried"] == 0 and stats["waiting"] == 1
        assert lo.count_deferrals(db) == 1
        assert "could not be started: RuntimeError" in caplog.text


class TestWorkerRound2:
    async def test_second_outage_ends_the_pass_on_the_exception_path(self, db):
        _defer(db, number=1)
        _defer(db, number=2)

        async def redispatch(entry):
            # run_pr_review re-parks itself, then re-raises the LLMError.
            _defer(db, number=entry.pr_number, sha=entry.head_sha)
            raise _all_failed()

        hook = AsyncMock(side_effect=redispatch)
        stats = await lo.tick(db, _hooks(redispatch=hook), cfg=CFG, probe=_probe((True, "")))
        assert hook.await_count == 1
        assert stats["waiting"] >= 1 and lo.count_deferrals(db) == 2

    async def test_deadline_is_rechecked_before_each_replay(self, db):
        import asyncio

        t0 = time.time()
        # Both expire 0.3 s from now; the first replay takes longer than that.
        _defer(db, number=1, now=t0 - 86400 + 0.3)
        _defer(db, number=2, now=t0 - 86400 + 0.3)
        expire = AsyncMock()
        calls = []

        async def redispatch(entry):
            calls.append(entry.pr_number)
            await asyncio.sleep(0.5)
            return True

        stats = await lo.tick(
            db,
            _hooks(redispatch=redispatch, expire=expire),
            cfg=CFG,
            probe=_probe((True, "")),
        )
        assert calls == [1]  # the second crossed its deadline while the first ran
        assert stats["expired"] == 1 and stats["retried"] == 1
        expire.assert_awaited_once()
        assert expire.await_args.args[0].pr_number == 2

    async def test_expiry_notice_only_for_the_worker_that_wins(self, db):
        _defer(db, number=1, now=time.time() - 3 * 86400)
        entry = lo.list_deferrals(db)[0]
        assert lo.expire_deferral(db, entry, time.time()) is True
        assert lo.expire_deferral(db, entry, time.time()) is False

    async def test_expiry_skips_a_row_a_live_claim_holds(self, db):
        _defer(db, number=1, now=time.time() - 3 * 86400)
        entry = lo.list_deferrals(db)[0]
        assert lo.claim_deferral(db, entry, "other-worker")
        expire = AsyncMock()
        stats = await lo.tick(db, _hooks(expire=expire), cfg=CFG, probe=_probe((False, "x")))
        assert stats["expired"] == 0
        expire.assert_not_awaited()
        assert lo.count_deferrals(db) == 1


class TestGitlabPause:
    async def _info(self, labels):
        return PRInfo(
            title="t",
            description="",
            base_branch="main",
            head_branch="f",
            url="u",
            number=5,
            owner="o",
            repo="r",
            head_sha="a" * 40,
            pr_state="open",
            labels=labels,
        )

    async def test_paused_mr_is_not_replayed_and_unknown_labels_keep_it(self):
        auth = MagicMock()
        auth.get_token = AsyncMock(return_value="tok")
        auth.get_bot_identity = AsyncMock(return_value=None)
        entry = TestHooksRound1()._entry(platform="gitlab")
        provider = MagicMock()
        with (
            patch("mira.providers.create_provider", return_value=provider),
            patch("mira.platforms.handlers.run_pr_review", AsyncMock()) as review,
        ):
            hooks = lo.build_hooks(gitlab_auth=auth, bot_name="mira")
            provider.get_pr_info = AsyncMock(return_value=await self._info(["mira-paused"]))
            assert await hooks["gitlab"].redispatch(entry) is False
            provider.get_pr_info = AsyncMock(return_value=await self._info(None))
            with pytest.raises(RuntimeError):
                await hooks["gitlab"].redispatch(entry)
        review.assert_not_awaited()

    def test_gitlab_labels_are_read_from_the_mr(self):
        from mira.providers.gitlab import _gitlab_label_names

        assert _gitlab_label_names(["a", {"title": "b"}, 3]) == ["a", "b"]
        assert _gitlab_label_names(None) is None


class TestSweepAndEvents:
    def _ref(self):
        from mira.models import OpenPRRef

        return OpenPRRef(
            number=3,
            title="t",
            url="u",
            body="",
            head_sha="a" * 40,
            head_ref="f",
            base_ref="main",
            author="someone",
            labels_known=True,
        )

    def test_sweep_ignores_a_gitlab_row_and_a_disabled_feature(self, db):
        from mira import review_job_runner as runner

        _defer(db, number=3, platform="gitlab")
        assert (
            runner._skip_reason(self._ref(), "o", "r", MiraConfig(), ["mira"], "mira", db) is None
        )
        _defer(db, number=3)
        off = MiraConfig(outage=OutageConfig(enabled=False))
        assert runner._skip_reason(self._ref(), "o", "r", off, ["mira"], "mira", db) is None

    async def test_partial_review_ends_the_outage_but_keeps_the_parked_row(self, db):
        _defer(db, number=1)
        with (
            patch.object(lo, "load_config", return_value=MiraConfig()),
            patch.object(lo, "_app_db", return_value=db),
        ):
            await lo.on_review_ok("github", "o", "r", 1, complete=False)
            assert lo.count_deferrals(db) == 1
            await lo.on_review_ok("github", "o", "r", 1)
            assert lo.count_deferrals(db) == 0


@patch("mira.platforms.handlers.ReviewEngine")
@patch("mira.platforms.handlers.create_llm")
@patch("mira.platforms.handlers.load_config")
class TestParkedReviewEvents:
    async def test_a_parked_review_emits_no_review_completed(self, mock_config, _llm, engine_cls):
        from mira.platforms.handlers import run_pr_review

        mock_config.return_value = MagicMock()
        engine_cls.return_value = engine = AsyncMock()
        engine.review_pr = AsyncMock(
            return_value=ReviewResult(failed_chunks=[_failure()], total_chunks=1)
        )
        with (
            patch.object(lo, "on_review_outage", new=AsyncMock()),
            patch("mira.outbound_webhooks.dispatch_event", new=AsyncMock()) as dispatch,
        ):
            result = await run_pr_review(
                MagicMock(),
                "o",
                "r",
                1,
                "https://example.test/o/r/pull/1",
                False,
                "mira",
                expected_head_sha="a" * 40,
            )
        assert result is not None
        dispatch.assert_not_awaited()


# ── review round 3 (independent review) ─────────────────────────────────


class TestProbeRequest:
    async def test_empty_reply_counts_as_reachable_and_uses_the_health_probe_ping(self):
        from mira.llm.health_probe import PROBE_MAX_TOKENS

        llm = MagicMock()
        llm.complete = AsyncMock(side_effect=LLMError("empty_response", detail="reasoning only"))
        base = MagicMock()
        base.fallbacks = []
        with (
            patch("mira.dashboard.models_config.llm_config_for", return_value=base),
            patch("mira.llm._create_single", return_value=llm),
            patch("mira.llm.create_llm", side_effect=AssertionError("recording wrapper used")),
        ):
            assert await lo.probe_model_service(timeout=1) == (True, "")
        assert llm.complete.await_args.kwargs["max_tokens"] == PROBE_MAX_TOKENS >= 256


class TestStoredSender:
    def test_sender_is_stored_and_read_back(self, db):
        _defer(db, sender="pusher")
        assert lo.list_deferrals(db)[0].sender == "pusher"

    async def test_github_replay_reapplies_author_filters_to_the_stored_sender(self):
        from mira.config import FilterConfig

        provider = MagicMock()
        provider.get_open_pr = AsyncMock(
            return_value=MagicMock(
                head_sha="a" * 40,
                author="someone",
                labels_known=True,
                labels=[],
                base_ref="main",
                body="",
            )
        )
        auth = MagicMock()
        auth.get_bot_identity = AsyncMock(return_value=None)
        handler = AsyncMock(return_value="reviewed")
        cfg = MiraConfig(filter=FilterConfig(blocked_authors=["blocked-user"]))
        entry = TestPlatformHooks()._entry()
        import dataclasses

        with (
            patch("mira.providers.create_provider", return_value=provider),
            patch.object(lo, "load_config", return_value=cfg),
            patch("mira.review_job_runner.build_payload", return_value={}),
            patch("mira.review_job_runner._visibility", return_value=False),
            patch.object(lo, "_app_db", return_value=MagicMock()),
            patch("mira.platforms.github.webhook.handle_pull_request", handler),
        ):
            hooks = lo.build_hooks(app_auth=auth, bot_name="mira")
            ok = dataclasses.replace(entry, sender="fine-user")
            assert await hooks["github"].redispatch(ok) is True
            bad = dataclasses.replace(entry, sender="blocked-user")
            assert await hooks["github"].redispatch(bad) is False
            unknown = dataclasses.replace(entry, sender="")
            # Filters set and the pusher unknown: not guessed, dropped.
            cfg.filter.allowed_authors = ["x"]
            assert await hooks["github"].redispatch(unknown) is False


class TestHasDeferralDeadline:
    def test_a_row_past_its_deadline_does_not_suppress_the_sweep(self, db):
        _defer(db, number=1, now=time.time() - 3 * 86400)
        assert not lo.has_deferral(db, "github", "o", "r", 1, "a" * 40)
        _defer(db, number=2)
        assert lo.has_deferral(db, "github", "o", "r", 2, "a" * 40)


class TestRunForever:
    async def test_survives_a_failed_config_read_and_a_disabled_phase(self):
        import asyncio

        reads = iter(
            [
                RuntimeError("read failed"),
                MiraConfig(outage=OutageConfig(enabled=False)),
                MiraConfig(outage=OutageConfig(enabled=True)),
                MiraConfig(outage=OutageConfig(enabled=True)),
            ]
        )

        def load():
            v = next(reads, None)
            if isinstance(v, Exception):
                raise v
            return v or MiraConfig()

        sleeps: list[float] = []

        async def sleep(sec):
            sleeps.append(sec)
            if len(sleeps) >= 4:
                raise asyncio.CancelledError

        ticks = []

        async def fake_tick(*a, **k):
            ticks.append(1)
            return {"expired": 0, "retried": 0, "probe_failed": 0}

        with (
            patch.object(lo, "load_config", load),
            patch.object(lo, "tick", fake_tick),
            patch.object(lo, "_app_db", return_value=MagicMock()),
            pytest.raises(asyncio.CancelledError),
        ):
            await lo.run_forever({}, sleep=sleep)
        assert ticks  # it ran once re-enabled, instead of exiting at the failure/disabled read


class TestGitlabFullDiff:
    async def test_full_diff_is_carried_to_the_replayed_review(self):
        auth = MagicMock()
        auth.get_token = AsyncMock(return_value="tok")
        auth.get_bot_identity = AsyncMock(return_value=None)
        provider = MagicMock()
        info = PRInfo(
            title="t",
            description="",
            base_branch="main",
            head_branch="f",
            url="u",
            number=5,
            owner="o",
            repo="r",
            head_sha="a" * 40,
            pr_state="open",
            labels=[],
        )
        provider.get_pr_info = AsyncMock(return_value=info)
        entry = TestHooksRound1()._entry(platform="gitlab", full_diff=True)
        with (
            patch("mira.providers.create_provider", return_value=provider),
            patch("mira.platforms.handlers.run_pr_review", AsyncMock()) as review,
        ):
            hooks = lo.build_hooks(gitlab_auth=auth, bot_name="mira")
            await hooks["gitlab"].redispatch(entry)
        assert review.await_args.kwargs["full_diff"] is True


class TestStateCompareAndSet:
    def test_a_stale_writer_loses_and_the_alert_is_sent_once(self, db):
        kw = {"error_class": "all_models_failed", "endpoints": ["m"], "threshold": 2}
        lo.note_failure(db, **kw)
        # Two servers read the same state (one failure, below the threshold)...
        state, version = lo._read_state(db)
        # ...one of them writes first and gets the alert...
        assert lo.note_failure(db, **kw) is not None
        # ...the other's stale write is refused instead of overwriting it.
        assert lo._swap_state(db, version, dict(state, failures=2, alerted=True)) is False
        assert lo.load_state(db)["alerted"] is True
        assert lo.note_failure(db, **kw) is None

    def test_retries_a_lost_swap_without_losing_the_increment(self, db):
        kw = {"error_class": "all_models_failed", "endpoints": ["m"], "threshold": 9}
        real = lo._swap_state
        calls = []

        def racing(db_, version, state):
            if not calls:
                calls.append(1)
                real(db_, version, dict(state, failures=5))  # another server wrote first
            return real(db_, version, state)

        with patch.object(lo_store, "_swap_state", racing):
            lo.note_failure(db, **kw)
        assert lo.load_state(db)["failures"] == 6


class TestProbeRoundsAcrossServers:
    """Every server on one database probes on its own timer; a failed round
    counts once however many servers saw it."""

    KW = {"error_class": "server_error", "endpoints": ["m"], "threshold": 2}

    def test_a_second_server_in_the_same_round_is_not_counted(self, db):
        assert lo.note_failure(db, now=1000.0, probe_window=450.0, **self.KW) is None
        # Another server's probe a minute later: the same round.
        assert lo.note_failure(db, now=1060.0, probe_window=450.0, **self.KW) is None
        assert lo.load_state(db)["failures"] == 1

    def test_the_next_round_counts_and_alerts(self, db):
        lo.note_failure(db, now=1000.0, probe_window=450.0, **self.KW)
        payload = lo.note_failure(db, now=1900.0, probe_window=450.0, **self.KW)
        assert payload is not None and payload["failures"] == 2

    def test_review_failures_are_always_counted(self, db):
        lo.note_failure(db, now=1000.0, probe_window=450.0, **self.KW)
        # An abandoned review (no window) right after the probe still counts.
        assert lo.note_failure(db, now=1010.0, **self.KW) is not None

    async def test_two_servers_ticking_together_count_one_round(self, db):
        cfg = OutageConfig(probe_interval_minutes=15, alert_after_failures=2)
        lo.defer_review(
            db,
            platform="github",
            owner="o",
            repo="r",
            pr_number=1,
            head_sha="h",
            error_class="all_models_failed",
        )

        async def down() -> tuple[bool, str]:
            return False, "server_error"

        with patch.object(lo, "_dispatch", new=AsyncMock()) as sent:
            await lo.tick(db, {}, cfg=cfg, probe=down, now=5000.0)
            await lo.tick(db, {}, cfg=cfg, probe=down, now=5030.0)
            assert lo.load_state(db)["failures"] == 1
            sent.assert_not_awaited()
            await lo.tick(db, {}, cfg=cfg, probe=down, now=5000.0 + 900)
        assert lo.load_state(db)["failures"] == 2
        sent.assert_awaited_once()


# ── review round 4 ──────────────────────────────────────────────────────


class TestRound4:
    async def test_probe_tries_the_legacy_same_endpoint_fallback(self):
        from mira.config import LLMConfig

        cfg = LLMConfig(
            model="down", fallback_model="up", base_url="https://x.example/v1", api_key="k"
        )
        seen = []

        def make(c):
            seen.append(c.model)
            p = MagicMock()
            if c.model == "down":
                p.complete = AsyncMock(side_effect=_all_failed())
            else:
                p.complete = AsyncMock(return_value="ok")
            return p

        with (
            patch("mira.dashboard.models_config.llm_config_for", return_value=cfg),
            patch("mira.llm._create_single", side_effect=make),
        ):
            assert await lo.probe_model_service(timeout=1) == (True, "")
        assert seen == ["down", "up"]

    @pytest.mark.parametrize("code", ["tool_call_failed", "bedrock_call_failed"])
    def test_other_exhausted_wrappers_with_a_service_cause_are_outages(self, code):
        cause = _bare_http_error(503)
        kw = {"model": "m", "error": cause}
        exc = LLMError(code, **kw)
        exc.__cause__ = cause
        assert lo.exception_outage_class(exc) == "all_models_failed"

    async def test_a_handler_failure_that_did_not_park_keeps_the_row(self, db):
        entry_row = _defer(db, number=5)
        assert entry_row
        provider = MagicMock()
        provider.get_open_pr = AsyncMock(return_value=MagicMock(head_sha="a" * 40))
        auth = MagicMock()
        auth.get_bot_identity = AsyncMock(return_value=None)
        handler = AsyncMock(return_value="failed")
        entry = lo.list_deferrals(db)[0]
        with (
            patch("mira.providers.create_provider", return_value=provider),
            patch.object(lo, "load_config", return_value=MiraConfig()),
            patch("mira.platforms.base_branch_policy.repo_policy_json_strict", return_value=None),
            patch("mira.review_job_runner._policy_reason", return_value=None),
            patch("mira.review_job_runner.build_payload", return_value={}),
            patch("mira.review_job_runner._visibility", return_value=False),
            patch.object(lo, "_app_db", return_value=db),
            patch("mira.platforms.github.webhook.handle_pull_request", handler),
        ):
            hooks = lo.build_hooks(app_auth=auth, bot_name="mira")
            with pytest.raises(RuntimeError):
                await hooks["github"].redispatch(entry)

    async def test_on_review_outage_reports_whether_it_stored_the_review(self, db):
        kw = {
            "platform": "github",
            "owner": "o",
            "repo": "r",
            "number": 1,
            "pr_url": "https://example.test/o/r/pull/1",
            "head_sha": "a" * 40,
            "error_class": "all_models_failed",
            "db": db,
        }
        assert await lo.on_review_outage(MagicMock(), cfg=CFG, **kw) is True
        off = OutageConfig(enabled=False)
        assert await lo.on_review_outage(MagicMock(), cfg=off, **kw) is False
        assert await lo.on_review_outage(MagicMock(), cfg=CFG, **{**kw, "head_sha": ""}) is False


# ── review round 5 ──────────────────────────────────────────────────────


class TestRound5:
    @pytest.mark.parametrize("name", ["ReadTimeoutError", "EndpointConnectionError"])
    def test_bedrock_transport_failures_are_outages(self, name):
        cause = type(name, (Exception,), {})("x")
        exc = LLMError("bedrock_api_error", model="m", error="x")
        exc.__cause__ = cause
        assert lo.exception_outage_class(exc) == "all_models_failed"
        plain = LLMError("bedrock_api_error", model="m", error="x")
        plain.__cause__ = ValueError("bad")
        assert lo.exception_outage_class(plain) == ""

    async def test_gitlab_replay_keeps_the_row_when_policy_cannot_be_read(self):
        auth = MagicMock()
        auth.get_token = AsyncMock(return_value="tok")
        auth.get_bot_identity = AsyncMock(return_value=None)
        provider = MagicMock()
        info = PRInfo(
            title="t",
            description="",
            base_branch="main",
            head_branch="f",
            url="u",
            number=5,
            owner="o",
            repo="r",
            head_sha="a" * 40,
            pr_state="open",
            labels=[],
        )
        provider.get_pr_info = AsyncMock(return_value=info)
        entry = TestHooksRound1()._entry(platform="gitlab")
        with (
            patch("mira.providers.create_provider", return_value=provider),
            patch.object(lo, "load_config", side_effect=RuntimeError("dashboard down")),
            patch("mira.platforms.handlers.run_pr_review", AsyncMock()) as review,
        ):
            hooks = lo.build_hooks(gitlab_auth=auth, bot_name="mira")
            with pytest.raises(RuntimeError):
                await hooks["gitlab"].redispatch(entry)
        review.assert_not_awaited()

    async def test_handler_reports_terminal_for_a_permanent_error(self):
        from mira.platforms.github import webhook

        payload = {
            "pull_request": {"number": 5, "title": "t", "head": {"sha": "a" * 40}},
            "repository": {"owner": {"login": "o"}, "name": "r", "private": False},
            "installation": {"id": 7},
            "sender": {"login": "u"},
        }

        def boom(*a, **k):
            raise LLMError("no_api_key", api_key_env="K")

        with (
            patch.object(webhook, "run_with_retry", AsyncMock(side_effect=boom)),
            patch.object(webhook, "create_provider", return_value=MagicMock()),
            patch.object(webhook, "_record_pr_contribution"),
            patch("mira.outbound_webhooks.dispatch_event", new=AsyncMock()),
        ):
            assert await webhook.handle_pull_request(payload, MagicMock(), "mira") == "terminal"

    @patch("mira.platforms.handlers.ReviewEngine")
    @patch("mira.platforms.handlers.create_llm")
    @patch("mira.platforms.handlers.load_config")
    async def test_unstored_total_failure_is_reported_failed_not_completed(
        self, mock_config, _llm, engine_cls
    ):
        from mira.outbound_webhooks import REVIEW_COMPLETED, REVIEW_FAILED
        from mira.platforms.handlers import run_pr_review

        mock_config.return_value = MagicMock()
        engine_cls.return_value = engine = AsyncMock()
        engine.review_pr = AsyncMock(
            return_value=ReviewResult(failed_chunks=[_failure()], total_chunks=1)
        )
        with (
            patch.object(lo, "on_review_outage", new=AsyncMock(return_value=False)),
            patch("mira.outbound_webhooks.dispatch_event", new=AsyncMock()) as dispatch,
        ):
            await run_pr_review(
                MagicMock(),
                "o",
                "r",
                1,
                "https://example.test/o/r/pull/1",
                False,
                "mira",
                expected_head_sha="a" * 40,
            )
        events = [c.args[0] for c in dispatch.await_args_list]
        assert REVIEW_FAILED in events and REVIEW_COMPLETED not in events


class TestRound6:
    def test_terminal_means_a_mira_error_a_retry_cannot_fix(self):
        import sqlite3

        from mira.core.review_retry import is_terminal_error

        assert is_terminal_error(LLMError("no_api_key", api_key_env="K"))
        assert not is_terminal_error(_all_failed())
        assert not is_terminal_error(sqlite3.OperationalError("database is locked"))
        # A platform state that can change (e.g. GitLab diff verification) is
        # not terminal, even when not retried within one review.
        from mira.exceptions import ProviderError

        assert not is_terminal_error(
            ProviderError("MR revision could not be verified during diff retrieval")
        )
        # A definite refusal is terminal; a throttle or server error is not.
        assert is_terminal_error(ProviderError("GitLab GET /x -> 403"))
        assert not is_terminal_error(ProviderError("GitLab GET /x -> 429"))
        assert not is_terminal_error(ProviderError("GitLab GET /x -> 502"))
        # A refusal wrapped by the GitHub provider: the status is on the cause.
        from github import GithubException

        try:
            try:
                raise GithubException(403, {"message": "denied"}, None)
            except GithubException as inner:
                raise ProviderError("Failed to fetch PR info: denied") from inner
        except ProviderError as wrapped:
            assert is_terminal_error(wrapped)
        # A rate-limit 403 is a throttle; a failed settings read is not final.
        from github import RateLimitExceededException

        from mira.exceptions import ConfigError

        try:
            try:
                raise RateLimitExceededException(403, {"message": "API rate limit exceeded"}, None)
            except RateLimitExceededException as inner:
                raise ProviderError("Failed to fetch PR: limited") from inner
        except ProviderError as limited:
            assert not is_terminal_error(limited)
        assert not is_terminal_error(ProviderError("GitHub GET /x -> 403: secondary rate limit"))
        assert not is_terminal_error(ConfigError("dashboard settings unreadable"))

    async def test_a_database_error_during_setup_is_failed_not_terminal(self):
        import sqlite3

        from mira.platforms.github import webhook

        payload = {
            "pull_request": {"number": 5, "title": "t", "head": {"sha": "a" * 40}},
            "repository": {"owner": {"login": "o"}, "name": "r", "private": False},
            "installation": {"id": 7},
            "sender": {"login": "u"},
        }
        with (
            patch.object(
                webhook, "run_with_retry", AsyncMock(side_effect=sqlite3.OperationalError("x"))
            ),
            patch.object(webhook, "create_provider", return_value=MagicMock()),
            patch.object(webhook, "_record_pr_contribution"),
            patch("mira.outbound_webhooks.dispatch_event", new=AsyncMock()),
        ):
            assert await webhook.handle_pull_request(payload, MagicMock(), "mira") == "failed"

    async def test_gitlab_permanent_failure_ends_the_row_a_transient_one_keeps_it(self):
        auth = MagicMock()
        auth.get_token = AsyncMock(return_value="tok")
        auth.get_bot_identity = AsyncMock(return_value=None)
        provider = MagicMock()
        info = PRInfo(
            title="t",
            description="",
            base_branch="main",
            head_branch="f",
            url="u",
            number=5,
            owner="o",
            repo="r",
            head_sha="a" * 40,
            pr_state="open",
            labels=[],
        )
        provider.get_pr_info = AsyncMock(return_value=info)
        entry = TestHooksRound1()._entry(platform="gitlab")
        with (
            patch("mira.providers.create_provider", return_value=provider),
            patch.object(lo, "load_config", return_value=MiraConfig()),
            patch("mira.platforms.base_branch_policy.repo_policy_json_strict", return_value=None),
            patch(
                "mira.platforms.handlers.run_pr_review",
                AsyncMock(side_effect=LLMError("no_api_key", api_key_env="K")),
            ),
        ):
            hooks = lo.build_hooks(gitlab_auth=auth, bot_name="mira")
            assert await hooks["gitlab"].redispatch(entry) is True
        with (
            patch("mira.providers.create_provider", return_value=provider),
            patch.object(lo, "load_config", return_value=MiraConfig()),
            patch("mira.platforms.base_branch_policy.repo_policy_json_strict", return_value=None),
            patch("mira.platforms.handlers.run_pr_review", AsyncMock(side_effect=_all_failed())),
        ):
            hooks = lo.build_hooks(gitlab_auth=auth, bot_name="mira")
            with pytest.raises(LLMError):
                await hooks["gitlab"].redispatch(entry)


class TestRound7:
    async def test_run_forever_rechecks_enabled_after_the_sleep(self):
        import asyncio

        configs = iter(
            [
                MiraConfig(outage=OutageConfig(enabled=True)),  # before the sleep
                MiraConfig(outage=OutageConfig(enabled=False)),  # after it
            ]
        )
        sleeps: list[float] = []

        async def sleep(sec):
            sleeps.append(sec)
            if len(sleeps) >= 2:
                raise asyncio.CancelledError

        tick = AsyncMock(return_value={"expired": 0, "retried": 0, "probe_failed": 0})
        with (
            patch.object(lo, "load_config", lambda *a, **k: next(configs)),
            patch.object(lo, "tick", tick),
            patch.object(lo, "_app_db", return_value=MagicMock()),
            pytest.raises(asyncio.CancelledError),
        ):
            await lo.run_forever({}, sleep=sleep)
        tick.assert_not_awaited()

    async def test_the_claim_is_renewed_while_a_replay_runs(self, db, monkeypatch):
        import asyncio

        monkeypatch.setattr(lo, "CLAIM_RENEW_SECONDS", 0.05)
        _defer(db)
        seen: list[float] = []

        async def redispatch(entry):
            await asyncio.sleep(0.02)
            first = db._sqlite_conn.execute("SELECT claimed_at FROM review_deferrals").fetchone()[0]
            await asyncio.sleep(0.2)
            seen.extend(
                [
                    first,
                    db._sqlite_conn.execute("SELECT claimed_at FROM review_deferrals").fetchone()[
                        0
                    ],
                ]
            )
            return True

        await lo.tick(db, _hooks(redispatch=redispatch), cfg=CFG, probe=_probe((True, "")))
        assert seen[1] > seen[0]

    def test_renew_and_delete_need_the_claim_token(self, db):
        _defer(db)
        entry = lo.list_deferrals(db)[0]
        assert lo.claim_deferral(db, entry, "mine")
        assert not lo.renew_claim(db, entry, "other")
        assert lo.renew_claim(db, entry, "mine")
        assert not lo.remove_deferral(db, entry.id, entry.epoch, "other")
        assert lo.remove_deferral(db, entry.id, entry.epoch, "mine")

    @patch("mira.platforms.handlers.ReviewEngine")
    @patch("mira.platforms.handlers.create_llm")
    @patch("mira.platforms.handlers.load_config")
    @pytest.mark.parametrize("stored", [True, False])
    async def test_a_parked_exception_is_marked_final_only_when_stored(
        self, mock_config, _llm, engine_cls, stored
    ):
        from mira.platforms.handlers import run_pr_review

        mock_config.return_value = MagicMock()
        engine_cls.return_value = engine = AsyncMock()
        engine.review_pr = AsyncMock(side_effect=_all_failed())
        with (
            patch.object(lo, "on_review_outage", new=AsyncMock(return_value=stored)),
            pytest.raises(LLMError) as raised,
        ):
            await run_pr_review(
                MagicMock(),
                "o",
                "r",
                1,
                "https://example.test/o/r/pull/1",
                False,
                "mira",
                expected_head_sha="a" * 40,
            )
        assert lo.is_parked(raised.value) is stored

    @pytest.mark.parametrize("parked", [True, False])
    async def test_github_handler_sends_review_failed_only_for_a_final_failure(self, parked):
        from mira.platforms.github import webhook

        payload = {
            "pull_request": {"number": 5, "title": "t", "head": {"sha": "a" * 40}},
            "repository": {"owner": {"login": "o"}, "name": "r", "private": False},
            "installation": {"id": 7},
            "sender": {"login": "u"},
        }
        exc = _all_failed()
        if parked:
            lo.mark_parked(exc)
        dispatch = AsyncMock()
        with (
            patch.object(webhook, "run_with_retry", AsyncMock(side_effect=exc)),
            patch.object(webhook, "create_provider", return_value=MagicMock()),
            patch.object(webhook, "_record_pr_contribution"),
            patch("mira.outbound_webhooks.dispatch_event", new=dispatch),
        ):
            await webhook.handle_pull_request(payload, MagicMock(), "mira")
        assert dispatch.await_count == (0 if parked else 1)

    def _gl_entry(self, **kw):
        return TestHooksRound1()._entry(platform="gitlab", **kw)

    def _gl_auth(self, identity="mira-bot"):
        auth = MagicMock()
        auth.get_token = AsyncMock(return_value="tok")
        auth.get_bot_identity = AsyncMock(return_value=identity)
        return auth

    def _gl_info(self, description=""):
        return PRInfo(
            title="t",
            description=description,
            base_branch="main",
            head_branch="f",
            url="u",
            number=5,
            owner="o",
            repo="r",
            head_sha="a" * 40,
            pr_state="open",
            labels=[],
        )

    async def _gl_replay(self, entry, auth, info, cfg=None):
        provider = MagicMock()
        provider.get_pr_info = AsyncMock(return_value=info)
        with (
            patch("mira.providers.create_provider", return_value=provider),
            patch.object(lo, "load_config", return_value=cfg or MiraConfig()),
            patch("mira.platforms.base_branch_policy.repo_policy_json_strict", return_value=None),
            patch("mira.platforms.handlers.run_pr_review", AsyncMock()) as review,
        ):
            hooks = lo.build_hooks(gitlab_auth=auth, bot_name="mira")
            try:
                outcome = await hooks["gitlab"].redispatch(entry)
            except RuntimeError as exc:
                outcome = exc
        return outcome, review

    async def test_gitlab_unresolved_identity_with_an_ignore_marker_keeps_the_row(self):
        info = self._gl_info("please @mira-bot ignore this")
        outcome, review = await self._gl_replay(self._gl_entry(), self._gl_auth(None), info)
        assert isinstance(outcome, RuntimeError)
        review.assert_not_awaited()
        # With the identity known, the same marker ends the replay.
        outcome, review = await self._gl_replay(self._gl_entry(), self._gl_auth(), info)
        assert outcome is False
        review.assert_not_awaited()
        # No marker at all: an unresolved identity does not block the review.
        outcome, review = await self._gl_replay(
            self._gl_entry(), self._gl_auth(None), self._gl_info("plain text")
        )
        assert outcome is True
        review.assert_awaited_once()

    async def test_github_unresolved_identity_with_an_ignore_marker_keeps_the_row(self):
        provider = MagicMock()
        provider.get_open_pr = AsyncMock(
            return_value=MagicMock(
                head_sha="a" * 40,
                author="someone",
                labels_known=True,
                labels=[],
                base_ref="main",
                body="@mira-bot ignore",
            )
        )
        auth = TestPlatformHooks()._app_auth()
        handler = AsyncMock(return_value="reviewed")
        with (
            patch("mira.providers.create_provider", return_value=provider),
            patch.object(lo, "load_config", return_value=MiraConfig()),
            patch("mira.platforms.base_branch_policy.repo_policy_json_strict", return_value=None),
            patch("mira.platforms.github.webhook.handle_pull_request", handler),
        ):
            hooks = lo.build_hooks(app_auth=auth, bot_name="mira")
            with pytest.raises(RuntimeError):
                await hooks["github"].redispatch(TestPlatformHooks()._entry())
        handler.assert_not_awaited()

    async def test_gitlab_replay_rechecks_the_stored_sender_against_author_filters(self):
        from mira.config import FilterConfig

        auth, info = self._gl_auth(), self._gl_info()
        cfg = MiraConfig(filter=FilterConfig(blocked_authors=["blocked-user"]))
        outcome, review = await self._gl_replay(self._gl_entry(sender="fine-user"), auth, info, cfg)
        assert outcome is True and review.await_count == 1
        outcome, review = await self._gl_replay(
            self._gl_entry(sender="blocked-user"), auth, info, cfg
        )
        assert outcome is False
        review.assert_not_awaited()
        # Filters on and the sender unknown: not guessed (the author is not used).
        outcome, review = await self._gl_replay(self._gl_entry(sender=""), auth, info, cfg)
        assert outcome is False
        review.assert_not_awaited()
        # No filters: an unknown sender is fine.
        outcome, review = await self._gl_replay(self._gl_entry(sender=""), auth, info)
        assert outcome is True

    async def test_gitlab_bot_identity_failure_is_not_cached(self):
        import httpx

        from mira.platforms.gitlab.auth import GitLabTokenAuth

        auth = GitLabTokenAuth("tok")
        client = MagicMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)
        ok = MagicMock(status_code=200)
        ok.json.return_value = {"username": "mira-bot"}
        client.get = AsyncMock(side_effect=[httpx.ConnectTimeout("x"), ok])
        with patch("httpx.AsyncClient", return_value=client):
            assert await auth.get_bot_identity() is None
            assert await auth.get_bot_identity() == "mira-bot"
            assert await auth.get_bot_identity() == "mira-bot"
        assert client.get.await_count == 2


class TestRound8:
    def test_diff_version_validator_is_real_on_the_gitlab_provider(self):
        from mira.exceptions import ProviderError
        from mira.providers.gitlab import GitLabProvider

        check = GitLabProvider._require_collected_version
        with pytest.raises(ProviderError):
            check(None, None, "a" * 40)  # no version yet: transient
        with pytest.raises(ProviderError):
            check({"id": 1}, {"head_commit_sha": "a" * 40, "state": "empty"}, "a" * 40)
        check({"id": 1}, {"head_commit_sha": "a" * 40, "state": "collected"}, "a" * 40)

    def test_push_flag_round_trips_and_an_old_table_gains_the_column(self, db):
        _defer(db, push_triggered=True)
        assert lo.list_deferrals(db)[0].push_triggered is True
        _defer(db, number=2)
        assert lo.list_deferrals(db)[1].push_triggered is False

    async def test_gitlab_replay_binds_target_and_keeps_sender_and_push_flag(self):
        helper = TestRound7()
        entry = helper._gl_entry(sender="pusher", push_triggered=True)
        outcome, review = await helper._gl_replay(entry, helper._gl_auth(), helper._gl_info())
        assert outcome is True
        kw = review.await_args.kwargs
        assert kw["expected_base_branch"] == "main"
        assert kw["sender"] == "pusher" and kw["push_triggered"] is True

    async def test_gitlab_replay_needs_a_known_target_and_a_review_of_it(self):
        helper = TestRound7()
        info = helper._gl_info()
        info.base_branch = ""
        outcome, review = await helper._gl_replay(helper._gl_entry(), helper._gl_auth(), info)
        assert isinstance(outcome, RuntimeError)
        review.assert_not_awaited()
        # A superseded result is not a review of the vetted revision.
        provider = MagicMock()
        provider.get_pr_info = AsyncMock(return_value=helper._gl_info())
        with (
            patch("mira.providers.create_provider", return_value=provider),
            patch.object(lo, "load_config", return_value=MiraConfig()),
            patch("mira.platforms.base_branch_policy.repo_policy_json_strict", return_value=None),
            patch(
                "mira.platforms.handlers.run_pr_review",
                AsyncMock(return_value=MagicMock(superseded=True)),
            ),
        ):
            hooks = lo.build_hooks(gitlab_auth=helper._gl_auth(), bot_name="mira")
            with pytest.raises(RuntimeError):
                await hooks["gitlab"].redispatch(helper._gl_entry())

    async def test_parked_push_review_is_dropped_when_push_reviews_are_turned_off(self):
        from mira.config import ReviewConfig

        helper = TestRound7()
        cfg = MiraConfig(review=ReviewConfig(review_on_synchronize=False))
        outcome, review = await helper._gl_replay(
            helper._gl_entry(push_triggered=True), helper._gl_auth(), helper._gl_info(), cfg
        )
        assert outcome is False
        review.assert_not_awaited()
        outcome, review = await helper._gl_replay(
            helper._gl_entry(push_triggered=False), helper._gl_auth(), helper._gl_info(), cfg
        )
        assert outcome is True

    async def test_a_late_failed_lookup_keeps_the_cached_identity(self):
        import httpx

        from mira.platforms.gitlab.auth import GitLabTokenAuth

        auth = GitLabTokenAuth("tok")
        client = MagicMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)
        ok = MagicMock(status_code=200)
        ok.json.return_value = {"username": "mira-bot"}
        client.get = AsyncMock(side_effect=[ok, httpx.ConnectTimeout("x")])
        with patch("httpx.AsyncClient", return_value=client):
            assert await auth.get_bot_identity() == "mira-bot"
            # A lookup that was already in flight fails afterwards.
            auth._username_fetched = False
            assert await auth.get_bot_identity() == "mira-bot"
            auth._username_fetched = True
            assert await auth.get_bot_identity() == "mira-bot"


class TestRound9:
    def _old_db(self, tmp_path):
        """A database whose review_deferrals table predates sender/push_triggered."""
        database = AppDatabase(url=f"sqlite:///{tmp_path}/old.db", admin_password="admin")
        database._sqlite_conn.executescript(
            """
            CREATE TABLE review_deferrals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                platform TEXT NOT NULL DEFAULT 'github',
                owner TEXT NOT NULL, repo TEXT NOT NULL, pr_number INTEGER NOT NULL,
                head_sha TEXT NOT NULL, installation_id INTEGER NOT NULL DEFAULT 0,
                pr_title TEXT NOT NULL DEFAULT '', pr_url TEXT NOT NULL DEFAULT '',
                error_class TEXT NOT NULL DEFAULT '', epoch INTEGER NOT NULL DEFAULT 0,
                full_diff INTEGER NOT NULL DEFAULT 0,
                claimed_by TEXT NOT NULL DEFAULT '', claimed_at DOUBLE PRECISION NOT NULL DEFAULT 0,
                created_at DOUBLE PRECISION NOT NULL DEFAULT 0,
                expires_at DOUBLE PRECISION NOT NULL DEFAULT 0,
                updated_at DOUBLE PRECISION NOT NULL DEFAULT 0
            );
            INSERT INTO review_deferrals (platform, owner, repo, pr_number, head_sha, pr_url)
            VALUES ('gitlab', 'o', 'r', 5, 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 'u');
            """
        )
        database._sqlite_conn.commit()
        return database

    async def test_a_pre_upgrade_row_reads_as_a_push_and_is_not_replayed_with_push_reviews_off(
        self, tmp_path
    ):
        from mira.config import ReviewConfig

        database = self._old_db(tmp_path)
        try:
            entry = lo.list_deferrals(database)[0]
            assert entry.push_triggered is True  # unknown trigger: the conservative side
            helper = TestRound7()
            cfg = MiraConfig(review=ReviewConfig(review_on_synchronize=False))
            outcome, review = await helper._gl_replay(
                entry, helper._gl_auth(), helper._gl_info(), cfg
            )
            assert outcome is False
            review.assert_not_awaited()
        finally:
            database.close()

    async def test_github_replay_passes_and_enforces_the_stored_trigger(self):
        from mira.config import ReviewConfig

        provider = MagicMock()
        provider.get_open_pr = AsyncMock(
            return_value=MagicMock(
                head_sha="a" * 40,
                author="someone",
                labels_known=True,
                labels=[],
                base_ref="main",
                body="",
            )
        )
        auth = TestPlatformHooks()._app_auth()
        handler = AsyncMock(return_value="reviewed")
        import dataclasses

        entry = TestPlatformHooks()._entry()

        async def replay(cfg, **kw):
            with (
                patch("mira.providers.create_provider", return_value=provider),
                patch.object(lo, "load_config", return_value=cfg),
                patch(
                    "mira.platforms.base_branch_policy.repo_policy_json_strict", return_value=None
                ),
                patch("mira.review_job_runner.build_payload", return_value={}),
                patch("mira.review_job_runner._visibility", return_value=False),
                patch.object(lo, "_app_db", return_value=MagicMock()),
                patch("mira.platforms.github.webhook.handle_pull_request", handler),
            ):
                hooks = lo.build_hooks(app_auth=auth, bot_name="mira")
                return await hooks["github"].redispatch(dataclasses.replace(entry, **kw))

        off = MiraConfig(review=ReviewConfig(review_on_synchronize=False))
        assert await replay(off, push_triggered=True) is False
        handler.assert_not_awaited()
        assert await replay(off, push_triggered=False) is True
        assert handler.await_args.kwargs["push_triggered"] is False
        assert await replay(MiraConfig(), push_triggered=True) is True
        assert handler.await_args.kwargs["push_triggered"] is True

    @patch("mira.platforms.github.webhook.run_pr_review", new_callable=AsyncMock)
    async def test_github_handler_reports_the_original_push_flag(self, run):
        from mira.platforms.github import webhook

        payload = {
            "action": "opened",
            "pull_request": {"number": 5, "title": "t", "head": {"sha": "a" * 40}},
            "repository": {"owner": {"login": "o"}, "name": "r", "private": False},
            "installation": {"id": 7},
            "sender": {"login": "u"},
        }
        for kwargs, payload_action, expected in [
            ({}, "opened", False),
            ({}, "synchronize", True),
            ({"push_triggered": False}, "synchronize", False),
        ]:
            run.reset_mock()
            run.return_value = None
            payload["action"] = payload_action
            with (
                patch.object(webhook, "create_provider", return_value=MagicMock()),
                patch.object(webhook, "_record_pr_contribution"),
                patch("mira.outbound_webhooks.dispatch_event", new=AsyncMock()),
            ):
                await webhook.handle_pull_request(payload, MagicMock(), "mira", **kwargs)
            if run.await_args is not None:
                assert run.await_args.kwargs["push_triggered"] is expected

    def test_a_failed_migration_is_retried_not_marked_ready(self, tmp_path):
        database = self._old_db(tmp_path)
        try:
            real = database._sqlite_conn

            class Failing:
                """Fails the first ALTER, like a transient database error."""

                def __init__(self):
                    self.failed = False

                def __getattr__(self, name):
                    return getattr(real, name)

                def execute(self, sql, *a):
                    if sql.startswith("ALTER") and not self.failed:
                        self.failed = True
                        raise RuntimeError("locked")
                    return real.execute(sql, *a)

            database._sqlite_conn = Failing()
            with pytest.raises(RuntimeError):
                lo.list_deferrals(database)
            assert not getattr(database, "_review_deferrals_ready", False)
            assert lo.list_deferrals(database)[0].push_triggered is True
            assert database._review_deferrals_ready
        finally:
            database._sqlite_conn = real
            database.close()


class TestRound10:
    _PAYLOAD = {
        "action": "synchronize",
        "pull_request": {"number": 5, "title": "t", "head": {"sha": "a" * 40}},
        "repository": {"owner": {"login": "o"}, "name": "r", "private": False},
        "installation": {"id": 7},
        "sender": {"login": "u"},
    }

    async def _still_current(self, push_triggered, review_on_synchronize):
        """Run the handler with a fake retry loop that calls its policy gate."""
        from mira.config import ReviewConfig
        from mira.platforms.github import webhook

        seen = {}

        async def fake_loop(attempt, *, still_current, **kw):
            seen["ok"] = await still_current()

        provider = MagicMock()
        provider.get_pr_info = AsyncMock(
            return_value=PRInfo(
                title="t",
                description="",
                base_branch="main",
                head_branch="f",
                url="u",
                number=5,
                owner="o",
                repo="r",
                head_sha="a" * 40,
                pr_state="open",
            )
        )
        cfg = MiraConfig(review=ReviewConfig(review_on_synchronize=review_on_synchronize))
        auth = MagicMock()
        auth.get_bot_identity = AsyncMock(return_value=None)
        with (
            patch.object(webhook, "run_with_retry", fake_loop),
            patch.object(webhook, "create_provider", return_value=provider),
            patch.object(webhook, "_record_pr_contribution"),
            patch.object(webhook, "load_config", return_value=cfg),
            patch.object(webhook, "repo_policy_json_strict", return_value=None),
            patch("mira.outbound_webhooks.dispatch_event", new=AsyncMock()),
        ):
            await webhook.handle_pull_request(
                self._PAYLOAD, auth, "mira", push_triggered=push_triggered
            )
        return seen.get("ok")

    async def test_a_push_retry_stops_when_push_reviews_are_turned_off(self):
        assert await self._still_current(True, review_on_synchronize=False) is False
        assert await self._still_current(True, review_on_synchronize=True) is True
        # A review that was not a push stays eligible.
        assert await self._still_current(False, review_on_synchronize=False) is True

    async def test_recovered_retarget_and_sweep_reviews_are_not_pushes(self):
        from mira import review_job_runner as runner

        assert {
            runner.review_jobs.RETARGET_SOURCE,
            runner.review_jobs.SWEEP_SOURCE,
        } == runner._NOT_PUSH_SOURCES
