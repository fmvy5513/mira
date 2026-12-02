"""GitLab automatic review: transient failures are retried, a final failure is reported."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from mira.exceptions import ProviderError
from mira.models import PRInfo
from mira.platforms.gitlab import webhook as gw
from mira.platforms.gitlab.auth import GitLabTokenAuth

HEAD = "a" * 40
URL = "https://gitlab.com/g/p/-/merge_requests/7"


@pytest.fixture
def auth():  # noqa: ANN201
    a = GitLabTokenAuth("tok")
    a.get_bot_identity = AsyncMock(return_value="mira-bot")  # type: ignore[method-assign]
    return a


def _payload() -> dict:
    return {
        "object_kind": "merge_request",
        "object_attributes": {
            "iid": 7,
            "action": "open",
            "target_branch": "main",
            "url": URL,
            "title": "t",
            "last_commit": {"id": HEAD},
        },
        "project": {"path_with_namespace": "g/p", "web_url": "https://gitlab.com/g/p"},
        "user": {"username": "alice"},
    }


def _info(state: str = "open", head: str = HEAD, description: str = "") -> PRInfo:
    return PRInfo(
        title="t",
        description=description,
        base_branch="main",
        head_branch="f",
        url=URL,
        number=7,
        owner="g",
        repo="p",
        head_sha=head,
        platform="gitlab",
        pr_state=state,
    )


def _provider(info: PRInfo | None = None) -> MagicMock:
    provider = MagicMock()
    provider.get_pr_info = AsyncMock(return_value=info or _info())
    provider.post_comment = AsyncMock()
    return provider


async def _run(auth, provider, review) -> AsyncMock:  # noqa: ANN001
    sleep = AsyncMock()
    with (
        patch("mira.platforms.index_handlers._get_app_db"),
        patch("mira.platforms.gitlab.webhook.create_provider", return_value=provider),
        patch("mira.platforms.handlers.run_pr_review", new=review),
        patch("mira.core.review_retry.asyncio.sleep", new=sleep),
    ):
        await gw.handle_merge_request(_payload(), auth, "mira-bot")
    return sleep


@pytest.mark.asyncio
async def test_connect_timeout_is_retried_then_succeeds(auth):
    provider = _provider()
    review = AsyncMock(side_effect=[httpx.ConnectTimeout(""), None])
    sleep = await _run(auth, provider, review)
    assert review.await_count == 2
    sleep.assert_awaited_once()
    # The retry is a normal re-run: no visibility replayed, attempt numbered.
    second = review.await_args_list[1]
    assert second.args[5] is None
    assert second.kwargs["retry"].number == 2
    provider.post_comment.assert_not_called()


@pytest.mark.asyncio
async def test_final_failure_posts_a_safe_note(auth):
    provider = _provider()
    secret = "Failed to fetch MR info: PRIVATE-TOKEN leaked body"
    review = AsyncMock(side_effect=ProviderError(secret))
    await _run(auth, provider, review)
    assert review.await_count == 3
    provider.post_comment.assert_awaited_once()
    body = provider.post_comment.await_args.args[1]
    assert "could not complete the automatic review" in body
    assert "`@mira-bot review`" in body
    assert "PRIVATE-TOKEN" not in body
    assert provider.post_comment.await_args.args[0].number == 7


@pytest.mark.asyncio
async def test_permanent_failure_is_not_retried(auth):
    provider = _provider()
    review = AsyncMock(side_effect=ProviderError("GitLab GET x → 404: nope"))
    await _run(auth, provider, review)
    assert review.await_count == 1
    provider.post_comment.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["merged", "closed"])
async def test_retry_dropped_when_mr_closed(auth, state):
    provider = _provider(_info(state=state))
    review = AsyncMock(side_effect=httpx.ConnectTimeout(""))
    await _run(auth, provider, review)
    assert review.await_count == 1
    provider.post_comment.assert_not_called()


@pytest.mark.asyncio
async def test_retry_dropped_when_ignore_added(auth):
    provider = _provider(_info(description="@mira-bot ignore"))
    review = AsyncMock(side_effect=httpx.ConnectTimeout(""))
    await _run(auth, provider, review)
    assert review.await_count == 1


@pytest.mark.asyncio
async def test_retry_dropped_when_mr_unreadable(auth):
    provider = _provider()
    provider.get_pr_info = AsyncMock(side_effect=ProviderError("Failed to fetch MR info: "))
    review = AsyncMock(side_effect=httpx.ConnectTimeout(""))
    await _run(auth, provider, review)
    assert review.await_count == 1
    provider.post_comment.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(("sync", "expected"), [(True, 1), (False, 2)])
async def test_moved_head_drops_retry_only_when_pushes_are_reviewed(auth, sync, expected):
    from mira.config import MiraConfig

    cfg = MiraConfig()
    cfg.review.review_on_synchronize = sync
    provider = _provider(_info(head="b" * 40))
    review = AsyncMock(side_effect=[httpx.ConnectTimeout(""), None])
    with patch("mira.platforms.gitlab.webhook.load_config", return_value=cfg):
        await _run(auth, provider, review)
    assert review.await_count == expected


@pytest.mark.asyncio
async def test_note_failure_is_swallowed(auth):
    provider = _provider()
    provider.post_comment = AsyncMock(side_effect=httpx.ConnectTimeout(""))
    review = AsyncMock(side_effect=ProviderError("GitLab GET x → 404: nope"))
    await _run(auth, provider, review)  # must not raise
    provider.post_comment.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw", "expected"),
    [("opened", "open"), ("merged", "merged"), ("closed", "closed"), ("locked", "closed")],
)
async def test_provider_maps_mr_state(raw, expected):
    from mira.providers.gitlab import GitLabProvider

    provider = GitLabProvider("tok")
    resp = MagicMock()
    resp.json.return_value = {"state": raw, "sha": HEAD, "target_branch": "main"}
    with patch.object(provider, "_request", new=AsyncMock(return_value=resp)):
        info = await provider.get_pr_info(URL)
    assert info.pr_state == expected
