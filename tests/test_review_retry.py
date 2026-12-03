"""Tests for review reliability: visible outcomes and automatic retry."""

from __future__ import annotations

from dataclasses import replace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mira.config import MiraConfig
from mira.core.engine import ReviewEngine
from mira.core.review_retry import (
    RetryAttempt,
    RetryPolicy,
    RetryState,
    is_transient_error,
    retryable_paths,
    run_with_retry,
    safe_failure_reason,
)
from mira.exceptions import LLMError, NonRetriableLLMError, ProviderError
from mira.models import ChunkFailure, PRInfo, ReviewResult
from mira.platforms.github.webhook import handle_pull_request
from mira.platforms.handlers import (
    _manual_failure_reply,
    _manual_review_reply,
    run_pr_command,
    run_pr_review,
)

SECRET = "FAKE-TEST-VALUE-not-a-real-credential"


def _policy(max_attempts: int = 3) -> RetryPolicy:
    return RetryPolicy(max_attempts=max_attempts, delays=(1.0, 5.0))


async def _no_sleep(_: float) -> None:
    return None


async def _always_current() -> bool:
    return True


def _incomplete(paths: list[str]) -> ReviewResult:
    return ReviewResult(
        failed_chunks=[ChunkFailure(chunk_index=0, paths=paths, reason="structured output failed")],
        failed_paths=paths,
        total_chunks=1,
    )


class TestClassification:
    def test_llm_outage_is_transient(self) -> None:
        assert is_transient_error(
            LLMError("all_models_failed", primary_model="m", count=1, error="x")
        )

    def test_timeouts_and_network_are_transient(self) -> None:
        assert is_transient_error(TimeoutError())
        assert is_transient_error(ConnectionError())

    def test_content_policy_refusal_is_permanent(self) -> None:
        assert not is_transient_error(LLMError("completion_blocked", protocol="p"))

    def test_non_retriable_and_unknown_errors_are_permanent(self) -> None:
        assert not is_transient_error(NonRetriableLLMError("api_error", status=400, body="x"))
        assert not is_transient_error(RuntimeError("boom"))
        assert not is_transient_error(KeyError("x"))

    def test_github_status_codes(self) -> None:
        assert is_transient_error(ProviderError("GitHub POST u → 502: bad gateway"))
        assert is_transient_error(ProviderError("GitHub POST u → 429: slow down"))
        assert not is_transient_error(ProviderError("GitHub POST u → 403: forbidden"))
        assert not is_transient_error(ProviderError("GitHub PATCH u → 404: nope"))
        assert is_transient_error(ProviderError("GitHub POST u failed: timed out"))

    def test_size_budget_chunk_failures_are_not_retried(self) -> None:
        result = ReviewResult(
            failed_chunks=[
                ChunkFailure(0, ["a.py"], "Review chunk budget exceeded; this fragment ...")
            ],
            failed_paths=["a.py"],
            total_chunks=1,
        )
        assert retryable_paths(result) == frozenset()
        assert retryable_paths(_incomplete(["a.py"])) == frozenset({"a.py"})

    def test_transient_security_only_failure_is_retried(self) -> None:
        result = ReviewResult(
            security_failures=[ChunkFailure(0, ["a.py"], "structured output failed")],
            total_chunks=1,
        )
        assert retryable_paths(result) == frozenset({"a.py"})
        permanent = ReviewResult(
            security_failures=[
                ChunkFailure(0, ["a.py"], "Security diff hunk exceeds the review token budget")
            ],
            total_chunks=1,
        )
        assert retryable_paths(permanent) == frozenset()
        refused = ReviewResult(
            security_failures=[ChunkFailure(0, ["a.py"], "security pass blocked")],
            total_chunks=1,
        )
        assert retryable_paths(refused) == frozenset()

    def test_safe_reason_never_echoes_exception_text(self) -> None:
        for exc in (
            RuntimeError(SECRET),
            ProviderError(f"GitHub POST → 500: {SECRET}"),
            LLMError("all_models_failed", primary_model="m", count=1, error=SECRET),
            TimeoutError(SECRET),
        ):
            assert SECRET not in safe_failure_reason(exc)


class TestRunWithRetry:
    @pytest.mark.asyncio
    async def test_transient_failure_retries_and_succeeds(self) -> None:
        seen: list[RetryAttempt] = []

        async def attempt(info: RetryAttempt) -> ReviewResult:
            seen.append(info)
            if info.number == 1:
                raise LLMError("all_models_failed", primary_model="m", count=1, error="timeout")
            return ReviewResult(summary="ok")

        result = await run_with_retry(
            attempt, policy=_policy(), still_current=_always_current, sleep=_no_sleep
        )
        assert result is not None and result.summary == "ok"
        assert [a.number for a in seen] == [1, 2]
        assert seen[0].next_delay == 1.0
        assert seen[0].max_attempts == 3
        assert seen[1].resume_paths is None  # a raised attempt re-runs in full

    @pytest.mark.asyncio
    async def test_waits_with_backoff_between_attempts(self) -> None:
        waits: list[float] = []

        async def sleep(delay: float) -> None:
            waits.append(delay)

        async def attempt(info: RetryAttempt) -> ReviewResult:
            raise TimeoutError

        with pytest.raises(TimeoutError):
            await run_with_retry(
                attempt, policy=_policy(), still_current=_always_current, sleep=sleep
            )
        assert waits == [1.0, 5.0]

    @pytest.mark.asyncio
    async def test_exhausted_retries_raise_the_last_error(self) -> None:
        calls = 0

        async def attempt(info: RetryAttempt) -> ReviewResult:
            nonlocal calls
            calls += 1
            assert info.will_retry == (info.number < 3)
            raise TimeoutError

        with pytest.raises(TimeoutError):
            await run_with_retry(
                attempt, policy=_policy(), still_current=_always_current, sleep=_no_sleep
            )
        assert calls == 3

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "exc",
        [
            LLMError("completion_blocked", protocol="p"),
            RuntimeError("boom"),
            ProviderError("x → 403: y"),
        ],
    )
    async def test_non_transient_failure_does_not_retry(self, exc: Exception) -> None:
        calls = 0

        async def attempt(info: RetryAttempt) -> ReviewResult:
            nonlocal calls
            calls += 1
            raise exc

        with pytest.raises(type(exc)):
            await run_with_retry(
                attempt, policy=_policy(), still_current=_always_current, sleep=_no_sleep
            )
        assert calls == 1

    @pytest.mark.asyncio
    async def test_newer_push_or_closed_pr_drops_the_retry(self) -> None:
        calls = 0

        async def attempt(info: RetryAttempt) -> ReviewResult:
            nonlocal calls
            calls += 1
            raise TimeoutError

        async def stale() -> bool:
            return False

        result = await run_with_retry(
            attempt, policy=_policy(), still_current=stale, sleep=_no_sleep
        )
        assert result is None
        assert calls == 1

    @pytest.mark.asyncio
    async def test_partial_failure_resumes_only_failed_paths(self) -> None:
        seen: list[RetryAttempt] = []

        async def attempt(info: RetryAttempt) -> ReviewResult:
            seen.append(info)
            if info.number == 1:
                return _incomplete(["a.py", "b.py"])
            return ReviewResult(summary="done")

        result = await run_with_retry(
            attempt, policy=_policy(), still_current=_always_current, sleep=_no_sleep
        )
        assert result is not None and result.summary == "done"
        assert seen[1].resume_paths == frozenset({"a.py", "b.py"})


# -- engine: visible check run ------------------------------------------------


@pytest.fixture
def provider() -> AsyncMock:
    p = AsyncMock()
    p.requires_full_delivery_review = MagicMock(return_value=False)
    p.start_delivery_review = AsyncMock(return_value=None)
    p.finish_delivery_review = AsyncMock(return_value=None)
    p.get_pr_info.return_value = PRInfo(
        title="T",
        description="",
        base_branch="main",
        head_branch="f",
        url="https://github.com/o/r/pull/1",
        number=1,
        owner="o",
        repo="r",
        head_sha="deadbeefcafe",
    )

    p.start_check_run = AsyncMock(return_value=7)
    p.find_bot_comment = AsyncMock(return_value=None)
    p.get_all_bot_threads = AsyncMock(return_value=[])
    return p


def _engine(provider: AsyncMock, retry: RetryAttempt | None = None) -> ReviewEngine:
    engine = ReviewEngine(config=MiraConfig(), llm=MagicMock(), provider=provider)
    engine.retry_info = retry
    return engine


def _finish_args(provider: AsyncMock) -> tuple[str, str, str]:
    call = provider.finish_check_run.await_args
    return call.args[2], call.kwargs["title"], call.kwargs["summary"]


class TestVisibleCheckRun:
    @pytest.mark.asyncio
    async def test_no_findings_run_completes_with_clear_title(self, provider: AsyncMock) -> None:
        engine = _engine(provider)
        result = ReviewResult(summary="ok", reviewed_files=2, walkthrough=MagicMock())
        engine._review_pr = AsyncMock(return_value=result)  # type: ignore[method-assign]
        await engine.review_pr("https://github.com/o/r/pull/1")

        conclusion, title, summary = _finish_args(provider)
        assert conclusion == "success"
        assert title == "No Issues Found"
        assert "2 files" in summary and "no issues" in summary

    @pytest.mark.asyncio
    async def test_already_reviewed_commit_says_so(self, provider: AsyncMock) -> None:
        engine = _engine(provider)
        result = ReviewResult(
            summary="No files to review.",
            skipped_reason="No files to review",
            already_reviewed_sha="abc1234567",
        )
        engine._review_pr = AsyncMock(return_value=result)  # type: ignore[method-assign]
        await engine.review_pr("https://github.com/o/r/pull/1")

        conclusion, title, summary = _finish_args(provider)
        assert conclusion == "success"
        assert title == "Nothing New to Review"
        assert "abc1234" in summary

    @pytest.mark.asyncio
    async def test_failure_shows_safe_reason_not_raw_error(self, provider: AsyncMock) -> None:
        engine = _engine(provider)
        engine._review_pr = AsyncMock(  # type: ignore[method-assign]
            side_effect=ProviderError(f"GitHub POST → 500: {SECRET}")
        )
        with pytest.raises(ProviderError):
            await engine.review_pr("https://github.com/o/r/pull/1")

        conclusion, title, summary = _finish_args(provider)
        assert conclusion == "failure"
        assert SECRET not in summary and SECRET not in title
        assert "`@miracodeai review`" in summary  # no saved progress: full review
        assert provider.finish_check_run.await_args.kwargs["details"] == ""

    @pytest.mark.asyncio
    async def test_transient_failure_with_retry_pending_says_retrying(
        self, provider: AsyncMock
    ) -> None:
        engine = _engine(provider, RetryAttempt(number=1, max_attempts=3, next_delay=60.0))
        engine._review_pr = AsyncMock(  # type: ignore[method-assign]
            side_effect=LLMError("all_models_failed", primary_model="m", count=1, error=SECRET)
        )
        with pytest.raises(LLMError):
            await engine.review_pr("https://github.com/o/r/pull/1")

        # The run stays in progress: it is updated, never completed.
        provider.finish_check_run.assert_not_awaited()
        call = provider.update_check_run.await_args
        title, summary = call.kwargs["title"], call.kwargs["summary"]
        assert "attempt 2 of 3" in title
        assert "1 minute" in summary
        assert "`@miracodeai review`" in summary
        assert SECRET not in summary
        assert "attempt 1 of 3" in provider.start_check_run.await_args.kwargs["title"]

    @pytest.mark.asyncio
    async def test_final_attempt_failure_is_a_failure_that_mentions_review_rest(
        self, provider: AsyncMock
    ) -> None:
        engine = _engine(provider, RetryAttempt(number=3, max_attempts=3, next_delay=None))
        engine._review_pr = AsyncMock(side_effect=TimeoutError(SECRET))  # type: ignore[method-assign]
        with pytest.raises(TimeoutError):
            await engine.review_pr("https://github.com/o/r/pull/1")

        conclusion, _title, summary = _finish_args(provider)
        assert conclusion == "failure"
        assert "`@miracodeai review`" in summary and "3 attempts" in summary
        assert SECRET not in summary

    @pytest.mark.asyncio
    async def test_permanent_failure_is_not_announced_as_retrying(
        self, provider: AsyncMock
    ) -> None:
        engine = _engine(provider, RetryAttempt(number=1, max_attempts=3, next_delay=60.0))
        engine._review_pr = AsyncMock(side_effect=LLMError("completion_blocked", protocol="p"))  # type: ignore[method-assign]
        with pytest.raises(LLMError):
            await engine.review_pr("https://github.com/o/r/pull/1")
        assert _finish_args(provider)[0] == "failure"

    @pytest.mark.asyncio
    async def test_incomplete_result_with_retry_pending_says_retrying(
        self, provider: AsyncMock
    ) -> None:
        engine = _engine(provider, RetryAttempt(number=1, max_attempts=3, next_delay=300.0))
        engine._review_pr = AsyncMock(return_value=_incomplete(["a.py"]))  # type: ignore[method-assign]
        await engine.review_pr("https://github.com/o/r/pull/1")
        provider.finish_check_run.assert_not_awaited()
        call = provider.update_check_run.await_args
        assert "attempt 2 of 3" in call.kwargs["title"]
        assert "5 minutes" in call.kwargs["summary"]


# -- manual command replies ----------------------------------------------------


class TestManualReviewReply:
    def test_already_reviewed_commit(self) -> None:
        text = _manual_review_reply(
            ReviewResult(skipped_reason="x", already_reviewed_sha="abc1234567"), "alice", "@mira"
        )
        assert "@alice" in text and "abc1234" in text and "nothing new" in text

    def test_no_findings_and_findings_and_incomplete(self) -> None:
        assert "no issues" in _manual_review_reply(ReviewResult(reviewed_files=3), "a", "@mira")
        assert "review-rest" in _manual_review_reply(_incomplete(["a.py"]), "a", "@mira")

    @pytest.mark.asyncio
    async def test_manual_review_on_reviewed_commit_posts_a_reply(self) -> None:
        provider = AsyncMock()
        provider.get_pr_info.return_value = MagicMock()
        result = ReviewResult(skipped_reason="x", already_reviewed_sha="abc1234567")
        engine = MagicMock()
        engine.review_pr = AsyncMock(return_value=result)
        with (
            patch("mira.platforms.handlers.load_config", return_value=MagicMock()),
            patch("mira.platforms.handlers.is_command_allowed", AsyncMock(return_value=True)),
            patch("mira.platforms.handlers.create_llm", MagicMock()),
            patch("mira.platforms.handlers.ReviewEngine", return_value=engine),
            patch("mira.dashboard.models_config.llm_config_for", MagicMock()),
        ):
            await run_pr_command(
                provider,
                "o",
                "r",
                991,
                "https://github.com/o/r/pull/991",
                "review",
                "alice",
                "mira",
            )
        body = provider.post_comment.await_args.args[1]
        assert "already reviewed" in body and "abc1234" in body

    @pytest.mark.asyncio
    async def test_manual_review_stopped_by_a_revision_change_offers_a_rerun(
        self, provider: AsyncMock
    ) -> None:
        # The real engine turns GitLab's mid-read RevisionChanged into a
        # superseded result; the sender must hear that nothing was reviewed.
        from mira.exceptions import RevisionChanged

        provider.get_pr_diff.side_effect = RevisionChanged("MR source or target changed")
        result = await _engine(provider).review_pr("https://github.com/o/r/pull/1")
        assert result.superseded
        text = _manual_review_reply(result, "alice", "@mira")
        assert "@alice" in text and "`@mira review`" in text
        assert "no review was needed" not in text

    @pytest.mark.asyncio
    async def test_manual_review_failure_replies_without_raw_error(self) -> None:
        provider = AsyncMock()
        provider.get_pr_info.return_value = MagicMock()
        engine = MagicMock()
        engine.review_pr = AsyncMock(side_effect=RuntimeError(SECRET))
        with (
            patch("mira.platforms.handlers.load_config", return_value=MagicMock()),
            patch("mira.platforms.handlers.is_command_allowed", AsyncMock(return_value=True)),
            patch("mira.platforms.handlers.create_llm", MagicMock()),
            patch("mira.platforms.handlers.ReviewEngine", return_value=engine),
            patch("mira.dashboard.models_config.llm_config_for", MagicMock()),
            pytest.raises(RuntimeError),
        ):
            await run_pr_command(
                provider,
                "o",
                "r",
                992,
                "https://github.com/o/r/pull/992",
                "review",
                "alice",
                "mira",
            )
        body = provider.post_comment.await_args.args[1]
        assert "failed" in body and "`@mira review`" in body and SECRET not in body


# -- webhook wiring ------------------------------------------------------------


def _payload(head_sha: str = "sha-1") -> dict[str, Any]:
    return {
        "installation": {"id": 1},
        "action": "opened",
        "pull_request": {"number": 42, "head": {"sha": head_sha}},
        "repository": {"owner": {"login": "o"}, "name": "r"},
    }


def _fast_config() -> MiraConfig:
    cfg = MiraConfig()
    cfg.review.retry_delays_seconds = [0.0, 0.0]
    return cfg


@pytest.fixture
def app_auth() -> AsyncMock:
    auth = AsyncMock()
    auth.get_installation_token = AsyncMock(return_value="t")
    auth.get_bot_identity = AsyncMock(return_value=None)
    return auth


class TestWebhookRetry:
    @pytest.mark.asyncio
    async def test_transient_failure_is_retried_until_success(self, app_auth: AsyncMock) -> None:
        review = AsyncMock(
            side_effect=[
                LLMError("all_models_failed", primary_model="m", count=1, error="t"),
                ReviewResult(summary="ok"),
            ]
        )
        gh = AsyncMock()
        gh.get_pr_info.return_value = PRInfo(
            "t", "", "main", "f", "u", 42, "o", "r", head_sha="sha-1"
        )
        with (
            patch("mira.platforms.github.webhook.run_pr_review", review),
            patch("mira.platforms.github.webhook.create_provider", return_value=gh),
            patch("mira.platforms.github.webhook.load_config", return_value=_fast_config()),
            patch("mira.outbound_webhooks.dispatch_event", new_callable=AsyncMock) as dispatch,
        ):
            await handle_pull_request(_payload(), app_auth, "mira")
        assert review.await_count == 2
        assert review.await_args_list[1].kwargs["retry"].number == 2
        dispatch.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_non_transient_failure_is_not_retried(self, app_auth: AsyncMock) -> None:
        review = AsyncMock(side_effect=LLMError("completion_blocked", protocol="p"))
        with (
            patch("mira.platforms.github.webhook.run_pr_review", review),
            patch("mira.platforms.github.webhook.create_provider", return_value=AsyncMock()),
            patch("mira.platforms.github.webhook.load_config", return_value=_fast_config()),
            patch("mira.outbound_webhooks.dispatch_event", new_callable=AsyncMock) as dispatch,
        ):
            await handle_pull_request(_payload(), app_auth, "mira")
        assert review.await_count == 1
        dispatch.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_newer_head_sha_cancels_the_retry(self, app_auth: AsyncMock) -> None:
        review = AsyncMock(side_effect=TimeoutError())
        gh = AsyncMock()
        gh.get_pr_info.return_value = PRInfo(
            "t", "", "main", "f", "u", 42, "o", "r", head_sha="sha-2"
        )
        with (
            patch("mira.platforms.github.webhook.run_pr_review", review),
            patch("mira.platforms.github.webhook.create_provider", return_value=gh),
            patch("mira.platforms.github.webhook.load_config", return_value=_fast_config()),
            patch("mira.outbound_webhooks.dispatch_event", new_callable=AsyncMock),
        ):
            await handle_pull_request(_payload("sha-1"), app_auth, "mira")
        assert review.await_count == 1

    @pytest.mark.asyncio
    async def test_closed_pr_cancels_the_retry(self, app_auth: AsyncMock) -> None:
        review = AsyncMock(side_effect=TimeoutError())
        gh = AsyncMock()
        gh.get_pr_info.return_value = replace(
            PRInfo("t", "", "main", "f", "u", 42, "o", "r", head_sha="sha-1"), pr_state="merged"
        )
        with (
            patch("mira.platforms.github.webhook.run_pr_review", review),
            patch("mira.platforms.github.webhook.create_provider", return_value=gh),
            patch("mira.platforms.github.webhook.load_config", return_value=_fast_config()),
            patch("mira.outbound_webhooks.dispatch_event", new_callable=AsyncMock),
        ):
            await handle_pull_request(_payload(), app_auth, "mira")
        assert review.await_count == 1


# -- review follow-ups -----------------------------------------------------------


def _budget_failure(path: str) -> ChunkFailure:
    return ChunkFailure(1, [path], "Review chunk budget exceeded; this fragment ...")


class TestRetryFollowups:
    @pytest.mark.asyncio
    async def test_retrying_keeps_check_run_in_progress_and_reuses_it(
        self, provider: AsyncMock
    ) -> None:
        state = RetryState()
        first = _engine(provider, RetryAttempt(1, 3, next_delay=60.0, state=state))
        first._review_pr = AsyncMock(side_effect=TimeoutError())  # type: ignore[method-assign]
        with pytest.raises(TimeoutError):
            await first.review_pr("https://github.com/o/r/pull/1")
        provider.finish_check_run.assert_not_awaited()
        assert state.check_run_id == 7

        second = _engine(provider, RetryAttempt(2, 3, next_delay=None, state=state))
        second._review_pr = AsyncMock(return_value=ReviewResult(walkthrough=MagicMock()))  # type: ignore[method-assign]
        await second.review_pr("https://github.com/o/r/pull/1")
        assert provider.start_check_run.await_count == 1  # reused, not recreated
        assert provider.finish_check_run.await_args.args[1] == 7

    @pytest.mark.asyncio
    async def test_non_retryable_failures_are_carried_to_final_outcome(
        self, provider: AsyncMock
    ) -> None:
        mixed = ReviewResult(
            failed_chunks=[
                ChunkFailure(0, ["a.py"], "structured output failed"),
                _budget_failure("big.py"),
            ],
            failed_paths=["a.py", "big.py"],
            total_chunks=2,
        )

        async def attempt(info: RetryAttempt) -> ReviewResult:
            if info.number == 1:
                return mixed
            engine = _engine(provider, info)
            engine._review_pr = AsyncMock(return_value=ReviewResult(total_chunks=1))  # type: ignore[method-assign]
            return await engine.review_pr("https://github.com/o/r/pull/1")

        result = await run_with_retry(
            attempt, policy=_policy(), still_current=_always_current, sleep=_no_sleep
        )
        assert result is not None
        assert result.failed_paths == ["big.py"]
        assert [f.reason for f in result.failed_chunks] == [_budget_failure("x").reason]
        assert _finish_args(provider)[1] == "Code Review Incomplete"

    @pytest.mark.asyncio
    async def test_permanent_security_failures_survive_a_partial_retry(
        self, provider: AsyncMock
    ) -> None:
        refused = ChunkFailure(0, ["b.py"], "security pass blocked")
        mixed = ReviewResult(
            failed_chunks=[ChunkFailure(0, ["a.py"], "structured output failed")],
            failed_paths=["a.py"],
            security_failures=[refused],
            total_chunks=1,
        )

        async def attempt(info: RetryAttempt) -> ReviewResult:
            if info.number == 1:
                return mixed
            assert info.resume_paths == frozenset({"a.py"})
            engine = _engine(provider, info)
            engine._review_pr = AsyncMock(return_value=ReviewResult(total_chunks=1))  # type: ignore[method-assign]
            return await engine.review_pr("https://github.com/o/r/pull/1")

        result = await run_with_retry(
            attempt, policy=_policy(), still_current=_always_current, sleep=_no_sleep
        )
        assert result is not None
        assert result.security_failures == [refused]

    @pytest.mark.asyncio
    async def test_abandoned_retry_runs_cleanup_callback(self) -> None:
        closed: list[int | None] = []

        async def attempt(info: RetryAttempt) -> ReviewResult:
            info.state.check_run_id = 9
            raise TimeoutError

        async def stale() -> bool:
            return False

        async def abandon(state: RetryState) -> None:
            closed.append(state.check_run_id)

        result = await run_with_retry(
            attempt, policy=_policy(), still_current=stale, sleep=_no_sleep, on_abandon=abandon
        )
        assert result is None and closed == [9]

    @pytest.mark.asyncio
    async def test_attempt_for_a_superseded_head_reviews_nothing(self, provider: AsyncMock) -> None:
        engine = _engine(provider)
        engine.expected_head_sha = "oldsha"
        engine._review_pr = AsyncMock()  # type: ignore[method-assign]
        result = await engine.review_pr("https://github.com/o/r/pull/1")
        assert result.superseded
        engine._review_pr.assert_not_awaited()
        provider.start_check_run.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_attempt_for_a_retargeted_mr_reviews_nothing(self, provider: AsyncMock) -> None:
        # Same head, different target: resume paths from the old diff must not run.
        engine = _engine(provider)
        engine.expected_base_branch = "not-" + provider.get_pr_info.return_value.base_branch
        engine._review_pr = AsyncMock()  # type: ignore[method-assign]
        result = await engine.review_pr("https://github.com/o/r/pull/1")
        assert result.superseded
        engine._review_pr.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_matching_base_branch_reviews_normally(self, provider: AsyncMock) -> None:
        engine = _engine(provider)
        engine.expected_base_branch = provider.get_pr_info.return_value.base_branch
        engine._review_pr = AsyncMock(return_value=ReviewResult())  # type: ignore[method-assign]
        await engine.review_pr("https://github.com/o/r/pull/1")
        engine._review_pr.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_provider_revision_change_is_superseded_not_failed(
        self, provider: AsyncMock
    ) -> None:
        # GitLab's diff reader reports a push or retarget mid-read itself.
        from mira.exceptions import RevisionChanged

        provider.get_pr_diff.side_effect = RevisionChanged("MR source or target changed")
        engine = _engine(provider)
        result = await engine.review_pr("https://github.com/o/r/pull/1")
        assert result.superseded
        provider.post_review.assert_not_awaited()

    @pytest.fixture
    def app_db(self, tmp_path, monkeypatch):  # noqa: ANN001, ANN201
        from mira.dashboard import api
        from mira.dashboard.db import AppDatabase

        monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))
        monkeypatch.delenv("DATABASE_URL", raising=False)
        db = AppDatabase(url="", admin_password="admin")
        monkeypatch.setattr(api, "_app_db", db)
        return db

    def test_baseline_is_keyed_to_the_target_branch(self, app_db) -> None:  # noqa: ANN001
        app_db.set_last_reviewed_sha("o", "r", 1, "a" * 40, base_branch="main")
        assert app_db.get_last_reviewed_sha("o", "r", 1, base_branch="main") == "a" * 40
        # Commit A was reviewed against main; after a retarget it is no
        # baseline, so the next review is the full new-target diff.
        assert app_db.get_last_reviewed_sha("o", "r", 1, base_branch="release") == ""
        # Callers that do not ask about the target are unchanged.
        assert app_db.get_last_reviewed_sha("o", "r", 1) == "a" * 40

    def test_legacy_baseline_without_a_target_is_not_trusted(self, app_db) -> None:  # noqa: ANN001
        app_db.set_last_reviewed_sha("o", "r", 1, "a" * 40)
        assert app_db.get_last_reviewed_sha("o", "r", 1, base_branch="main") == ""

    def test_review_rest_progress_is_keyed_to_the_target_branch(self, app_db) -> None:  # noqa: ANN001
        from mira.dashboard.db import PRReviewProgress

        app_db.upsert_pr_review_progress(
            PRReviewProgress(
                owner="o",
                repo="r",
                pr_number=1,
                total_paths=["a.py", "b.py"],
                reviewed_paths=["a.py"],
                skipped_paths=["b.py"],
                base_branch="main",
            )
        )
        kept = app_db.get_pr_review_progress("o", "r", 1, base_branch="main")
        assert kept is not None and kept.skipped_paths == ["b.py"] and kept.base_branch == "main"
        assert app_db.get_pr_review_progress("o", "r", 1, base_branch="release") is None
        assert app_db.get_pr_review_progress("o", "r", 1) is not None

    @pytest.mark.asyncio
    async def test_superseded_attempts_delete_no_progress(
        self, provider: AsyncMock, app_db
    ) -> None:  # noqa: ANN001
        # A source-only push or a dry run must not lose saved progress; the
        # target key, not a delete, is what keeps a retarget from reusing it.
        from mira.exceptions import RevisionChanged

        info = provider.get_pr_info.return_value
        app_db.set_last_reviewed_sha(
            info.owner, info.repo, info.number, "a" * 40, base_branch=info.base_branch
        )
        provider.get_pr_diff.side_effect = RevisionChanged("MR source or target changed")
        result = await _engine(provider).review_pr("https://github.com/o/r/pull/1")
        assert result.superseded
        assert (
            app_db.get_last_reviewed_sha(
                info.owner, info.repo, info.number, base_branch=info.base_branch
            )
            == "a" * 40
        )

    def test_sha_and_progress_targets_are_independent(self, app_db) -> None:  # noqa: ANN001
        # A write of one half must never relabel the other half's target.
        from mira.dashboard.db import PRReviewProgress

        app_db.upsert_pr_review_progress(
            PRReviewProgress(
                owner="o",
                repo="r",
                pr_number=1,
                total_paths=["a.py"],
                reviewed_paths=[],
                skipped_paths=["a.py"],
                base_branch="main",
            )
        )
        app_db.set_last_reviewed_sha("o", "r", 1, "b" * 40, base_branch="release")
        assert app_db.get_pr_review_progress("o", "r", 1, base_branch="release") is None
        assert app_db.get_pr_review_progress("o", "r", 1, base_branch="main") is not None
        assert app_db.get_last_reviewed_sha("o", "r", 1, base_branch="release") == "b" * 40

        app_db.set_last_reviewed_sha("o", "r", 2, "a" * 40, base_branch="main")
        app_db.upsert_pr_review_progress(
            PRReviewProgress(
                owner="o",
                repo="r",
                pr_number=2,
                total_paths=["a.py"],
                reviewed_paths=["a.py"],
                skipped_paths=[],
                base_branch="release",
            )
        )
        assert app_db.get_last_reviewed_sha("o", "r", 2, base_branch="release") == ""
        assert app_db.get_last_reviewed_sha("o", "r", 2, base_branch="main") == "a" * 40

    @pytest.mark.asyncio
    async def test_review_rest_does_not_claim_coverage_after_a_retarget(self, app_db) -> None:  # noqa: ANN001
        import dataclasses

        from mira.dashboard.db import PRReviewProgress

        info = PRInfo(
            title="t",
            description="",
            base_branch="main",
            head_branch="f",
            url="https://github.com/o/r/pull/993",
            number=993,
            owner="o",
            repo="r",
            head_sha="a" * 40,
        )
        app_db.upsert_pr_review_progress(
            PRReviewProgress(
                owner="o",
                repo="r",
                pr_number=993,
                total_paths=["a.py"],
                reviewed_paths=["a.py"],
                skipped_paths=[],
                base_branch="main",
            )
        )
        provider = AsyncMock()
        # Progress verified against main, then the PR is retargeted.
        provider.get_pr_info.side_effect = [info, dataclasses.replace(info, base_branch="release")]
        engine = MagicMock()
        engine.review_pr = AsyncMock(return_value=ReviewResult(reviewed_files=1))
        with (
            patch("mira.platforms.handlers.load_config", return_value=MagicMock()),
            patch("mira.platforms.handlers.is_command_allowed", AsyncMock(return_value=True)),
            patch("mira.platforms.handlers.create_llm", MagicMock()),
            patch("mira.platforms.handlers.ReviewEngine", return_value=engine),
            patch("mira.dashboard.models_config.llm_config_for", MagicMock()),
        ):
            await run_pr_command(provider, "o", "r", 993, info.url, "review-rest", "alice", "mira")
        engine.review_pr.assert_awaited_once()
        assert not hasattr(engine, "_review_only_paths") or not isinstance(
            engine._review_only_paths, set
        )
        for call in provider.post_comment.await_args_list:
            assert "already been covered" not in call.args[1]

    def test_review_rest_progress_records_its_head(self, app_db) -> None:  # noqa: ANN001
        from mira.dashboard.db import PRReviewProgress

        app_db.upsert_pr_review_progress(
            PRReviewProgress(
                owner="o",
                repo="r",
                pr_number=1,
                total_paths=["a.py"],
                reviewed_paths=["a.py"],
                skipped_paths=[],
                base_branch="main",
                head_sha="c" * 40,
            )
        )
        kept = app_db.get_pr_review_progress("o", "r", 1, base_branch="main")
        assert kept is not None and kept.head_sha == "c" * 40

    async def _review_rest(self, app_db, progress_head: str, current_head: str):  # noqa: ANN001, ANN202
        from mira.dashboard.db import PRReviewProgress

        info = PRInfo(
            title="t",
            description="",
            base_branch="main",
            head_branch="f",
            url="https://github.com/o/r/pull/994",
            number=994,
            owner="o",
            repo="r",
            head_sha=current_head,
        )
        app_db.upsert_pr_review_progress(
            PRReviewProgress(
                owner="o",
                repo="r",
                pr_number=994,
                total_paths=["a.py"],
                reviewed_paths=["a.py"],
                skipped_paths=[],
                base_branch="main",
                head_sha=progress_head,
            )
        )
        provider = AsyncMock()
        provider.get_pr_info.return_value = info
        engine = MagicMock()
        engine.review_pr = AsyncMock(return_value=ReviewResult(reviewed_files=1))
        with (
            patch("mira.platforms.handlers.load_config", return_value=MagicMock()),
            patch("mira.platforms.handlers.is_command_allowed", AsyncMock(return_value=True)),
            patch("mira.platforms.handlers.create_llm", MagicMock()),
            patch("mira.platforms.handlers.ReviewEngine", return_value=engine),
            patch("mira.dashboard.models_config.llm_config_for", MagicMock()),
        ):
            await run_pr_command(provider, "o", "r", 994, info.url, "review-rest", "alice", "mira")
        replies = [call.args[1] for call in provider.post_comment.await_args_list]
        return engine, replies

    @pytest.mark.asyncio
    async def test_review_rest_claims_coverage_only_for_the_same_head(self, app_db) -> None:  # noqa: ANN001
        engine, replies = await self._review_rest(app_db, "a" * 40, "a" * 40)
        engine.review_pr.assert_not_awaited()
        assert any("already been covered" in r for r in replies)

    @pytest.mark.asyncio
    async def test_review_rest_after_a_push_reviews_in_full(self, app_db) -> None:  # noqa: ANN001
        engine, replies = await self._review_rest(app_db, "a" * 40, "b" * 40)
        engine.review_pr.assert_awaited_once()
        assert all("already been covered" not in r for r in replies)

    @pytest.mark.asyncio
    async def test_review_rest_with_unknown_coverage_head_reviews_in_full(self, app_db) -> None:  # noqa: ANN001
        engine, replies = await self._review_rest(app_db, "", "a" * 40)
        engine.review_pr.assert_awaited_once()
        assert all("already been covered" not in r for r in replies)

    @pytest.mark.asyncio
    async def test_resumed_review_rest_retargeted_mid_review_reviews_in_full(self, app_db) -> None:  # noqa: ANN001
        from mira.dashboard.db import PRReviewProgress

        info = PRInfo(
            title="t",
            description="",
            base_branch="main",
            head_branch="f",
            url="https://github.com/o/r/pull/995",
            number=995,
            owner="o",
            repo="r",
            head_sha="a" * 40,
        )
        app_db.upsert_pr_review_progress(
            PRReviewProgress(
                owner="o",
                repo="r",
                pr_number=995,
                total_paths=["a.py", "b.py"],
                reviewed_paths=["a.py"],
                skipped_paths=["b.py"],
                base_branch="main",
                head_sha="a" * 40,
            )
        )
        provider = AsyncMock()
        provider.get_pr_info.return_value = info
        engines = [MagicMock(), MagicMock()]
        engines[0].review_pr = AsyncMock(return_value=ReviewResult(superseded=True))
        engines[1].review_pr = AsyncMock(return_value=ReviewResult(reviewed_files=2))
        with (
            patch("mira.platforms.handlers.load_config", return_value=MagicMock()),
            patch("mira.platforms.handlers.is_command_allowed", AsyncMock(return_value=True)),
            patch("mira.platforms.handlers.create_llm", MagicMock()),
            patch("mira.platforms.handlers.ReviewEngine", side_effect=engines),
            patch("mira.dashboard.models_config.llm_config_for", MagicMock()),
        ):
            await run_pr_command(provider, "o", "r", 995, info.url, "review-rest", "alice", "mira")
        # The resume is bound to the target its path list belongs to ...
        assert engines[0]._review_only_paths == {"b.py"}
        assert engines[0].expected_base_branch == "main"
        assert engines[0].expected_head_sha == "a" * 40
        # ... and a superseded resume falls through to a full review.
        engines[1].review_pr.assert_awaited_once()
        assert not isinstance(getattr(engines[1], "_review_only_paths", None), set)

    def test_dependent_visibility_needs_every_platform_public(self) -> None:
        from types import SimpleNamespace

        from mira.core.engine import dependent_private_any_platform

        db = MagicMock()
        pub = SimpleNamespace(private=False)
        db.get_repo_any_platform.return_value = [pub]
        assert dependent_private_any_platform(db, "o/r") is False
        # Same path on another platform marked private: not known public.
        db.get_repo_any_platform.return_value = [pub, SimpleNamespace(private=True)]
        assert dependent_private_any_platform(db, "o/r") is None
        db.get_repo_any_platform.return_value = [pub, SimpleNamespace(private=None)]
        assert dependent_private_any_platform(db, "o/r") is None
        db.get_repo_any_platform.return_value = []
        assert dependent_private_any_platform(db, "o/r") is None
        assert dependent_private_any_platform(db, "no-slash") is None

    async def _stale_review_rest(self, app_db, allowed: list[bool]):  # noqa: ANN001, ANN202
        """review-rest with a path list saved at head A while the PR is at B."""
        from mira.dashboard.db import PRReviewProgress

        info = PRInfo(
            title="t",
            description="",
            base_branch="main",
            head_branch="f",
            url="https://github.com/o/r/pull/996",
            number=996,
            owner="o",
            repo="r",
            head_sha="b" * 40,
        )
        app_db.upsert_pr_review_progress(
            PRReviewProgress(
                owner="o",
                repo="r",
                pr_number=996,
                total_paths=["a.py", "b.py"],
                reviewed_paths=["a.py"],
                skipped_paths=["b.py"],
                base_branch="main",
                head_sha="a" * 40,
            )
        )
        provider = AsyncMock()
        provider.get_pr_info.return_value = info
        engine = MagicMock()
        engine.review_pr = AsyncMock(return_value=ReviewResult(reviewed_files=2))
        with (
            patch("mira.platforms.handlers.load_config", return_value=MagicMock()),
            patch("mira.platforms.handlers.is_command_allowed", AsyncMock(side_effect=allowed)),
            patch("mira.platforms.handlers.create_llm", MagicMock()),
            patch("mira.platforms.handlers.ReviewEngine", return_value=engine) as built,
            patch("mira.dashboard.models_config.llm_config_for", MagicMock()),
        ):
            await run_pr_command(provider, "o", "r", 996, info.url, "review-rest", "alice", "mira")
        return engine, built, provider

    @pytest.mark.asyncio
    async def test_stale_path_list_is_dropped_for_a_forced_full_review(self, app_db) -> None:  # noqa: ANN001
        engine, built, _ = await self._stale_review_rest(app_db, [True, True])
        engine.review_pr.assert_awaited_once()
        # The list saved at the older head is not applied to the newer one,
        # and the fallback cannot narrow to an incremental compare.
        assert not isinstance(engine._review_only_paths, set)
        assert engine._force_full_diff is True

    @pytest.mark.asyncio
    async def test_fallback_to_full_review_needs_the_review_permission(self, app_db) -> None:  # noqa: ANN001
        engine, built, provider = await self._stale_review_rest(app_db, [True, False])
        built.assert_not_called()
        engine.review_pr.assert_not_awaited()
        assert any("not allowed" in call.args[1] for call in provider.post_comment.await_args_list)

    def test_progress_is_carried_only_within_one_head(self) -> None:
        from mira.core.engine import carried_progress
        from mira.dashboard.db import PRReviewProgress

        prior = PRReviewProgress(
            owner="o",
            repo="r",
            pr_number=1,
            total_paths=["a.py", "b.py"],
            reviewed_paths=["a.py"],
            skipped_paths=["b.py"],
            base_branch="main",
            head_sha="a" * 40,
        )
        assert carried_progress(prior, "a" * 40) == ({"a.py"}, {"b.py"})
        # a.py may have changed since head A: its coverage is not relabelled,
        # but b.py is still unreviewed and stays outstanding.
        assert carried_progress(prior, "b" * 40) == (set(), {"b.py"})
        assert carried_progress(None, "a" * 40) == (set(), set())
        # A skipped file reverted out of the PR has nothing left to review.
        assert carried_progress(prior, "b" * 40, {"a.py"}) == (set(), set())
        assert carried_progress(prior, "b" * 40, {"b.py"}) == (set(), {"b.py"})
        prior.head_sha = ""
        assert carried_progress(prior, "") == (set(), {"b.py"})

    def test_private_visibility_needs_both_sources(self) -> None:
        from mira.core.engine import reviewed_repo_private

        assert reviewed_repo_private(False, True) is False
        assert reviewed_repo_private(True, False) is False
        assert reviewed_repo_private(True, True) is True
        assert reviewed_repo_private(True, None) is True
        # A cached private flag alone (e.g. a manual review) may be stale.
        assert reviewed_repo_private(None, True) is None
        assert reviewed_repo_private(None, False) is False
        assert reviewed_repo_private(None, None) is None

    def test_dependent_lookup_splits_nested_groups_at_the_last_slash(self) -> None:
        from types import SimpleNamespace

        from mira.core.engine import dependent_private_any_platform

        db = MagicMock()
        db.get_repo_any_platform.return_value = [SimpleNamespace(private=False)]
        assert dependent_private_any_platform(db, "group/sub/project") is False
        db.get_repo_any_platform.assert_called_once_with("group/sub", "project")

    @pytest.mark.asyncio
    async def test_coverage_is_not_claimed_when_the_pr_moves_before_the_reply(self, app_db) -> None:  # noqa: ANN001
        import dataclasses

        from mira.dashboard.db import PRReviewProgress

        info = PRInfo(
            title="t",
            description="",
            base_branch="main",
            head_branch="f",
            url="https://github.com/o/r/pull/997",
            number=997,
            owner="o",
            repo="r",
            head_sha="a" * 40,
        )
        app_db.upsert_pr_review_progress(
            PRReviewProgress(
                owner="o",
                repo="r",
                pr_number=997,
                total_paths=["a.py"],
                reviewed_paths=["a.py"],
                skipped_paths=[],
                base_branch="main",
                head_sha="a" * 40,
            )
        )
        provider = AsyncMock()
        moved = dataclasses.replace(info, head_sha="b" * 40)
        provider.get_pr_info.side_effect = [info, moved, moved, moved, moved]
        engine = MagicMock()
        engine.review_pr = AsyncMock(return_value=ReviewResult(reviewed_files=1))
        with (
            patch("mira.platforms.handlers.load_config", return_value=MagicMock()),
            patch("mira.platforms.handlers.is_command_allowed", AsyncMock(return_value=True)),
            patch("mira.platforms.handlers.create_llm", MagicMock()),
            patch("mira.platforms.handlers.ReviewEngine", return_value=engine),
            patch("mira.dashboard.models_config.llm_config_for", MagicMock()),
        ):
            await run_pr_command(provider, "o", "r", 997, info.url, "review-rest", "alice", "mira")
        replies = [call.args[1] for call in provider.post_comment.await_args_list]
        assert all("already been covered" not in r for r in replies)
        engine.review_pr.assert_awaited_once()
        assert engine._force_full_diff is True

    @pytest.mark.asyncio
    async def test_unconfirmed_expected_head_is_superseded(self, provider: AsyncMock) -> None:
        import dataclasses

        provider.get_pr_info.return_value = dataclasses.replace(
            provider.get_pr_info.return_value, head_sha=""
        )
        engine = _engine(provider)
        engine.expected_head_sha = "a" * 40
        result = await engine.review_pr("https://github.com/o/r/pull/1")
        assert result.superseded
        provider.get_pr_diff.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_failed_coverage_recheck_falls_back_without_claiming(self, app_db) -> None:  # noqa: ANN001
        import httpx

        from mira.dashboard.db import PRReviewProgress

        info = PRInfo(
            title="t",
            description="",
            base_branch="main",
            head_branch="f",
            url="https://github.com/o/r/pull/998",
            number=998,
            owner="o",
            repo="r",
            head_sha="a" * 40,
        )
        app_db.upsert_pr_review_progress(
            PRReviewProgress(
                owner="o",
                repo="r",
                pr_number=998,
                total_paths=["a.py"],
                reviewed_paths=["a.py"],
                skipped_paths=[],
                base_branch="main",
                head_sha="a" * 40,
            )
        )
        provider = AsyncMock()
        provider.get_pr_info.side_effect = [info, httpx.ConnectTimeout(""), info, info, info]
        engine = MagicMock()
        engine.review_pr = AsyncMock(return_value=ReviewResult(reviewed_files=1))
        with (
            patch("mira.platforms.handlers.load_config", return_value=MagicMock()),
            patch("mira.platforms.handlers.is_command_allowed", AsyncMock(return_value=True)),
            patch("mira.platforms.handlers.create_llm", MagicMock()),
            patch("mira.platforms.handlers.ReviewEngine", return_value=engine),
            patch("mira.dashboard.models_config.llm_config_for", MagicMock()),
        ):
            await run_pr_command(provider, "o", "r", 998, info.url, "review-rest", "alice", "mira")
        replies = [call.args[1] for call in provider.post_comment.await_args_list]
        assert all("already been covered" not in r for r in replies)
        engine.review_pr.assert_awaited_once()

    def test_engine_keys_every_progress_read_and_write_to_the_target(self) -> None:
        # Each engine call that reads or records review progress must pass
        # the current target branch, or a retarget reuses the old diff's state.
        import ast
        import inspect

        import mira.core.engine as engine_module

        names = {"get_last_reviewed_sha", "get_pr_review_progress", "set_last_reviewed_sha"}
        calls = [
            node
            for node in ast.walk(ast.parse(inspect.getsource(engine_module)))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in names
        ]
        assert len(calls) == 4
        for call in calls:
            assert "base_branch" in {kw.arg for kw in call.keywords}, call.func.attr

    @pytest.mark.asyncio
    async def test_other_provider_errors_still_fail(self, provider: AsyncMock) -> None:
        provider.get_pr_diff.side_effect = ProviderError("Failed to fetch complete MR diff: x")
        engine = _engine(provider)
        with pytest.raises(ProviderError):
            await engine.review_pr("https://github.com/o/r/pull/1")

    @pytest.mark.asyncio
    async def test_head_moved_during_diff_read_posts_nothing(self, provider: AsyncMock) -> None:
        import dataclasses

        first = provider.get_pr_info.return_value
        provider.get_pr_info.side_effect = [first, dataclasses.replace(first, head_sha="newsha")]
        provider.get_pr_diff.return_value = "diff --git a/x b/x" + chr(10)
        engine = _engine(provider)
        result = await engine.review_pr("https://github.com/o/r/pull/1")
        assert result.superseded
        provider.post_review.assert_not_awaited()
        # Not neutral: a superseded commit must not read as reviewed.
        assert _finish_args(provider)[0] == "cancelled"

    @pytest.mark.asyncio
    async def test_superseded_head_closes_the_check_of_the_old_commit(
        self, provider: AsyncMock
    ) -> None:
        # The held check is the old commit's; a status-based provider addresses
        # it by SHA, so closing it on the new head would mark the wrong commit.
        engine = _engine(provider, RetryAttempt(number=2, max_attempts=3, state=RetryState()))
        engine.retry_info.state.check_run_id = 5
        engine.expected_head_sha = "oldsha"
        await engine.review_pr("https://github.com/o/r/pull/1")
        closed_on = provider.finish_check_run.await_args.args[0]
        assert closed_on.head_sha == "oldsha"

    @pytest.mark.asyncio
    async def test_head_moved_resolves_no_threads(self, provider: AsyncMock) -> None:
        import dataclasses

        first = provider.get_pr_info.return_value
        provider.get_pr_info.side_effect = [first, dataclasses.replace(first, head_sha="newsha")]
        provider.get_pr_diff.return_value = "diff --git a/x b/x" + chr(10)
        engine = _engine(provider)
        engine.bot_name = "mira"
        with patch(
            "mira.core.engine.resolve_verified_threads", AsyncMock(return_value=(0, 0, [], []))
        ) as resolve:
            result = await engine.review_pr("https://github.com/o/r/pull/1")
        assert result.superseded
        resolve.assert_not_awaited()

    def test_failure_reply_recommends_review_unless_progress_is_saved(self) -> None:
        exc = RuntimeError("x")
        assert "`@mira review`" in _manual_failure_reply("a", "@mira", exc)
        assert "review-rest" in _manual_failure_reply("a", "@mira", exc, has_progress=True)

    @pytest.mark.asyncio
    async def test_review_rest_with_no_recorded_progress_runs_a_full_review(self) -> None:
        provider = AsyncMock()
        provider.get_pr_info.return_value = MagicMock()
        engine = MagicMock()
        engine.review_pr = AsyncMock(return_value=ReviewResult(reviewed_files=1))
        db = MagicMock()
        db.get_pr_review_progress.return_value = None
        with (
            patch("mira.platforms.handlers.load_config", return_value=MagicMock()),
            patch("mira.platforms.handlers.is_command_allowed", AsyncMock(return_value=True)),
            patch("mira.platforms.handlers.create_llm", MagicMock()),
            patch("mira.platforms.handlers.ReviewEngine", return_value=engine),
            patch("mira.dashboard.models_config.llm_config_for", MagicMock()),
            patch("mira.dashboard.api._app_db", db),
        ):
            await run_pr_command(
                provider,
                "o",
                "r",
                993,
                "https://github.com/o/r/pull/993",
                "review-rest",
                "a",
                "mira",
            )
        engine.review_pr.assert_awaited_once()
        assert "every file" not in provider.post_comment.await_args.args[1]

    @pytest.mark.asyncio
    async def test_partial_attempt_to_be_retried_sends_no_completed_event(self) -> None:
        with (
            patch("mira.platforms.handlers.load_config", return_value=MagicMock()),
            patch("mira.platforms.handlers.create_llm", MagicMock()),
            patch("mira.platforms.handlers.ReviewEngine") as eng,
            patch("mira.dashboard.models_config.llm_config_for", MagicMock()),
            patch("mira.dashboard.api._app_db", MagicMock()),
            patch("mira.outbound_webhooks.dispatch_event", new_callable=AsyncMock) as dispatch,
        ):
            eng.return_value.review_pr = AsyncMock(return_value=_incomplete(["a.py"]))
            await run_pr_review(
                AsyncMock(),
                "o",
                "r",
                994,
                "u",
                False,
                "mira",
                retry=RetryAttempt(1, 3, next_delay=1.0),
            )
            dispatch.assert_not_awaited()
            eng.return_value.review_pr = AsyncMock(return_value=ReviewResult())
            await run_pr_review(AsyncMock(), "o", "r", 995, "u", False, "mira")
            dispatch.assert_awaited()

    @pytest.mark.asyncio
    async def test_setup_failure_releases_the_pr_slot(self) -> None:
        from mira.platforms.handlers import review_tracker

        with (
            patch("mira.platforms.handlers.load_config", return_value=MagicMock()),
            patch("mira.platforms.handlers.create_llm", side_effect=RuntimeError("boom")),
            patch("mira.dashboard.models_config.llm_config_for", MagicMock()),
            patch.object(review_tracker, "try_start", return_value=True),
            patch.object(review_tracker, "fail") as fail,
            pytest.raises(RuntimeError),
        ):
            await run_pr_review(AsyncMock(), "o", "r", 996, "u", False, "mira")
        fail.assert_called_once()

    @pytest.mark.asyncio
    async def test_retries_do_not_replay_visibility_and_are_bound_to_head(
        self, app_auth: AsyncMock
    ) -> None:
        review = AsyncMock(side_effect=[TimeoutError(), ReviewResult(summary="ok")])
        gh = AsyncMock()
        gh.get_pr_info.return_value = PRInfo(
            "t", "", "main", "f", "u", 42, "o", "r", head_sha="sha-1"
        )
        with (
            patch("mira.platforms.github.webhook.run_pr_review", review),
            patch("mira.platforms.github.webhook.create_provider", return_value=gh),
            patch("mira.platforms.github.webhook.load_config", return_value=_fast_config()),
            patch("mira.outbound_webhooks.dispatch_event", new_callable=AsyncMock),
        ):
            await handle_pull_request(_payload(), app_auth, "mira")
        calls = review.await_args_list
        assert calls[0].args[5] is False and calls[1].args[5] is None
        assert all(c.kwargs["expected_head_sha"] == "sha-1" for c in calls)

    @pytest.mark.asyncio
    async def test_failed_pr_refresh_drops_the_retry(self, app_auth: AsyncMock) -> None:
        review = AsyncMock(side_effect=TimeoutError())
        gh = AsyncMock()
        gh.get_pr_info.side_effect = ProviderError(SECRET)
        with (
            patch("mira.platforms.github.webhook.run_pr_review", review),
            patch("mira.platforms.github.webhook.create_provider", return_value=gh),
            patch("mira.platforms.github.webhook.load_config", return_value=_fast_config()),
            patch("mira.outbound_webhooks.dispatch_event", new_callable=AsyncMock),
        ):
            await handle_pull_request(_payload(), app_auth, "mira")
        assert review.await_count == 1

    @pytest.mark.asyncio
    async def test_retry_dropped_when_base_branch_no_longer_eligible(
        self, app_auth: AsyncMock
    ) -> None:
        review = AsyncMock(side_effect=TimeoutError())
        gh = AsyncMock()
        gh.get_pr_info.return_value = PRInfo(
            "t", "", "main", "f", "u", 42, "o", "r", head_sha="sha-1"
        )
        with (
            patch("mira.platforms.github.webhook.run_pr_review", review),
            patch("mira.platforms.github.webhook.create_provider", return_value=gh),
            patch("mira.platforms.github.webhook.load_config", return_value=_fast_config()),
            # The retry re-reads the policy strictly (dashboard + per-repo).
            patch(
                "mira.platforms.github.webhook.base_branch_is_filtered",
                return_value=True,
            ),
            patch("mira.platforms.github.webhook.repo_policy_json_strict", return_value=""),
            patch("mira.outbound_webhooks.dispatch_event", new_callable=AsyncMock),
        ):
            await handle_pull_request(_payload(), app_auth, "mira")
        assert review.await_count == 1


# -- follow-up: cancelled conclusions, thread resolution, job ownership --------


class TestFollowups2:
    @pytest.mark.asyncio
    async def test_head_moved_during_verification_resolves_nothing(
        self, provider: AsyncMock
    ) -> None:
        import dataclasses

        first = provider.get_pr_info.return_value
        moved = dataclasses.replace(first, head_sha="newsha")
        provider.get_pr_info.side_effect = [first, first, moved]
        provider.get_pr_diff.return_value = "diff --git a/x b/x" + chr(10)
        engine = _engine(provider)
        engine.bot_name = "mira"
        calls: list[str] = []

        async def fake_resolve(*_a, before_resolve=None, **_k):
            await before_resolve()
            calls.append("resolved")
            return 0, 0, [], []

        with patch("mira.core.engine.resolve_verified_threads", side_effect=fake_resolve):
            result = await engine.review_pr("https://github.com/o/r/pull/1")
        assert result.superseded
        assert calls == []
        assert _finish_args(provider)[0] == "cancelled"

    @pytest.mark.asyncio
    async def test_threads_read_at_the_head_commit_and_recheck_before_resolving(self) -> None:
        from mira.core import threads as threads_mod
        from mira.models import UnresolvedThread

        prov = AsyncMock()
        prov.get_unresolved_bot_threads.return_value = [
            UnresolvedThread(thread_id="T1", path="a.py", line=1, body="b")
        ]
        prov.get_file_content.return_value = "x"
        info = PRInfo("t", "", "main", "feat", "u", 1, "o", "r", head_sha="abc")
        check = AsyncMock(side_effect=RuntimeError("moved"))
        with (
            patch.object(threads_mod, "verify_fixes", AsyncMock(return_value=["T1"])),
            pytest.raises(RuntimeError),
        ):
            await threads_mod.resolve_verified_threads(
                prov, MagicMock(), info, "mira", False, before_resolve=check
            )
        assert prov.get_file_content.await_args.args[2] == "abc"
        prov.resolve_threads.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_dropped_retry_cancels_the_held_check(self, app_auth: AsyncMock) -> None:
        # First attempt holds a check and fails transiently; the PR opts out
        # during the backoff. The check must not end as a pass.
        async def failing(*_a, retry, **_k):
            retry.state.check_run_id = 77
            raise TimeoutError()

        gh = AsyncMock()
        gh.get_pr_info.return_value = PRInfo(
            "t", "@mira ignore", "main", "f", "u", 42, "o", "r", head_sha="sha-1"
        )
        with (
            patch("mira.platforms.github.webhook.run_pr_review", side_effect=failing),
            patch("mira.platforms.github.webhook.create_provider", return_value=gh),
            patch("mira.platforms.github.webhook.load_config", return_value=_fast_config()),
            patch("mira.outbound_webhooks.dispatch_event", new_callable=AsyncMock),
        ):
            await handle_pull_request(_payload(), app_auth, "mira")
        assert gh.finish_check_run.await_args.args[1:3] == (77, "cancelled")

    @pytest.mark.asyncio
    async def test_duplicate_handler_does_not_close_the_shared_job(
        self, app_auth: AsyncMock
    ) -> None:
        from mira import review_jobs

        complete = MagicMock()
        with (
            patch.object(review_jobs, "start_from_payload", return_value=(5, review_jobs.SHARED)),
            patch.object(review_jobs, "complete_job", complete),
            patch("mira.platforms.github.webhook.run_with_retry", AsyncMock(return_value=None)),
            patch("mira.platforms.github.webhook.create_provider", return_value=AsyncMock()),
            patch("mira.platforms.github.webhook.load_config", return_value=_fast_config()),
        ):
            await handle_pull_request(_payload(), app_auth, "mira", job_id=5)
        complete.assert_not_called()

    @pytest.mark.asyncio
    async def test_closed_job_is_not_reviewed(self, app_auth: AsyncMock) -> None:
        from mira import review_jobs

        review = AsyncMock()
        with (
            patch.object(review_jobs, "start_from_payload", return_value=(5, review_jobs.CLOSED)),
            patch("mira.platforms.github.webhook.run_with_retry", review),
        ):
            await handle_pull_request(_payload(), app_auth, "mira", job_id=5)
        review.assert_not_awaited()


class TestReviewRound3:
    @pytest.mark.asyncio
    async def test_recheck_runs_when_nothing_was_verified(self) -> None:
        from mira.core import threads as threads_mod
        from mira.models import UnresolvedThread

        prov = AsyncMock()
        prov.get_unresolved_bot_threads.return_value = [
            UnresolvedThread(thread_id="T1", path="a.py", line=1, body="b")
        ]
        prov.get_file_content.return_value = "x"
        info = PRInfo("t", "", "main", "feat", "u", 1, "o", "r", head_sha="abc")
        check = AsyncMock(side_effect=RuntimeError("moved"))
        with (
            patch.object(threads_mod, "verify_fixes", AsyncMock(return_value=[])),
            pytest.raises(RuntimeError),
        ):
            await threads_mod.resolve_verified_threads(
                prov, MagicMock(), info, "mira", False, before_resolve=check
            )
        check.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_unknown_sender_cannot_authorize_a_retry(self, app_auth: AsyncMock) -> None:
        review = AsyncMock(side_effect=TimeoutError())
        gh = AsyncMock()
        gh.get_pr_info.return_value = PRInfo(
            "t", "", "main", "f", "u", 42, "o", "r", head_sha="sha-1"
        )
        cfg = _fast_config()
        cfg.filter.allowed_authors = ["dev"]
        payload = _payload()
        payload["sender"] = {"login": ""}
        with (
            patch("mira.platforms.github.webhook.run_pr_review", review),
            patch("mira.platforms.github.webhook.create_provider", return_value=gh),
            patch("mira.platforms.github.webhook.load_config", return_value=cfg),
            patch("mira.outbound_webhooks.dispatch_event", new_callable=AsyncMock),
        ):
            await handle_pull_request(payload, app_auth, "mira")
        assert review.await_count == 1
