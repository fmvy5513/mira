"""GitLab automatic review: transient failures are retried, a final failure is reported."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, call, patch

import httpx
import pytest

from mira.config import MiraConfig
from mira.exceptions import ProviderError
from mira.models import PRInfo
from mira.platforms.gitlab import webhook as gw
from mira.platforms.gitlab.auth import GitLabTokenAuth

HEAD = "a" * 40
NEW = "b" * 40
URL = "https://gitlab.com/g/p/-/merge_requests/7"
RR = "mira.platforms.gitlab.review_retry"


@pytest.fixture
def auth():  # noqa: ANN201
    a = GitLabTokenAuth("tok")
    a.get_bot_identity = AsyncMock(return_value="mira-bot")  # type: ignore[method-assign]
    return a


def _payload(
    actor: str = "alice", action: str = "open", head: str = HEAD, target: str = "main"
) -> dict:
    return {
        "object_kind": "merge_request",
        "object_attributes": {
            "iid": 7,
            "action": action,
            "target_branch": target,
            "url": URL,
            "title": "t",
            "last_commit": {"id": head} if head else {},
        },
        "project": {
            "path_with_namespace": "g/p",
            "web_url": "https://gitlab.com/g/p",
            "visibility": "private",
        },
        "user": {"username": actor},
    }


def _info(state="open", head=HEAD, description="", base="main") -> PRInfo:  # noqa: ANN001
    return PRInfo(
        title="t",
        description=description,
        base_branch=base,
        head_branch="f",
        url=URL,
        number=7,
        owner="g",
        repo="p",
        head_sha=head,
        platform="gitlab",
        pr_state=state,
    )


def _provider(info: PRInfo | None = None, labels: list[str] | None = None) -> MagicMock:
    provider = MagicMock()
    provider.get_pr_info = AsyncMock(return_value=info or _info())
    provider.get_pr_labels = AsyncMock(return_value=labels or [])
    # A delayed attempt reads visibility now; this project is still private.
    provider.get_project_private = AsyncMock(return_value=True)
    provider.post_comment = AsyncMock()
    return provider


def _cfg(sync: bool = True, allowed=None, blocked=None) -> MiraConfig:  # noqa: ANN001
    cfg = MiraConfig()
    cfg.review.review_on_synchronize = sync
    cfg.filter.allowed_authors = list(allowed or [])
    cfg.filter.blocked_authors = list(blocked or [])
    return cfg


async def _run(auth, provider, review, cfg=None, policy=None, actor="alice", **event) -> AsyncMock:  # noqa: ANN001
    sleep = AsyncMock()
    load = MagicMock(return_value=cfg or _cfg())
    strict = policy if policy is not None else MagicMock(return_value=None)
    with (
        patch("mira.platforms.index_handlers._get_app_db"),
        patch("mira.platforms.gitlab.webhook.create_provider", return_value=provider),
        patch("mira.platforms.handlers.run_pr_review", new=review),
        patch("mira.core.review_retry.asyncio.sleep", new=sleep),
        patch(f"{RR}.load_config", new=load),
        patch(f"{RR}.repo_policy_json_strict", new=strict),
    ):
        await gw.handle_merge_request(_payload(actor, **event), auth, "mira-bot")
    return sleep


def _note(provider: MagicMock) -> str:
    provider.post_comment.assert_awaited_once()
    return provider.post_comment.await_args.args[1]


@pytest.mark.asyncio
async def test_connect_timeout_is_retried_then_succeeds(auth):
    provider = _provider()
    review = AsyncMock(side_effect=[httpx.ConnectTimeout(""), None])
    sleep = await _run(auth, provider, review)
    assert review.await_count == 2
    sleep.assert_awaited_once()
    first, second = review.await_args_list
    assert first.args[5] is True
    # Read for every attempt: a "private" event flag may be stale.
    assert second.args[5] is True
    assert provider.get_project_private.await_count == 2
    assert second.kwargs["retry"].number == 2
    # Every attempt is bound to the head that passed the dispatcher.
    assert {c.kwargs["expected_head_sha"] for c in review.await_args_list} == {HEAD}
    provider.post_comment.assert_not_called()


@pytest.mark.asyncio
async def test_final_failure_posts_a_safe_note(auth):
    provider = _provider()
    review = AsyncMock(side_effect=ProviderError("Failed to fetch MR info: PRIVATE-TOKEN body"))
    await _run(auth, provider, review)
    assert review.await_count == 3
    body = _note(provider)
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
    _note(provider)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider",
    [
        _provider(_info(state="merged")),
        _provider(_info(state="closed")),
        _provider(_info(description="@mira-bot ignore")),
        _provider(labels=["mira-paused"]),
        _provider(_info(base="release")),
    ],
    ids=["merged", "closed", "ignore", "paused", "branch-moved"],
)
async def test_confirmed_ineligibility_drops_retry_silently(auth, provider):
    review = AsyncMock(side_effect=httpx.ConnectTimeout(""))
    policy = MagicMock(return_value='{"branches": ["main"]}')
    with patch(f"{RR}.base_branch_is_filtered", side_effect=lambda r, b, c, p: b != "main"):
        await _run(auth, provider, review, policy=policy)
    assert review.await_count == 1
    provider.post_comment.assert_not_called()


@pytest.mark.asyncio
async def test_retry_dropped_when_namespace_leaves_allowlist(auth):
    provider = _provider()
    review = AsyncMock(side_effect=httpx.ConnectTimeout(""))
    with patch(f"{RR}.namespace_allows_auto_review", return_value=False):
        await _run(auth, provider, review)
    assert review.await_count == 1
    provider.post_comment.assert_not_called()


@pytest.mark.asyncio
async def test_target_branch_change_is_reported(auth):
    provider = _provider(_info(base="develop"))
    review = AsyncMock(side_effect=httpx.ConnectTimeout(""))
    await _run(auth, provider, review)
    assert review.await_count == 1
    assert "target branch changed" in _note(provider)


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["info", "labels", "policy"])
async def test_unreadable_eligibility_is_reported_not_dropped(auth, where):
    provider = _provider()
    policy = None
    if where == "info":
        provider.get_pr_info = AsyncMock(side_effect=httpx.ConnectTimeout(""))
    elif where == "labels":
        provider.get_pr_labels = AsyncMock(side_effect=ProviderError("Failed to fetch MR labels"))
    else:
        policy = MagicMock(side_effect=ValueError("malformed base_branch_policy"))
    review = AsyncMock(side_effect=httpx.ConnectTimeout(""))
    await _run(auth, provider, review, policy=policy)
    assert review.await_count == 1
    _note(provider)


@pytest.mark.asyncio
async def test_unreadable_dashboard_is_reported(auth):
    provider = _provider()
    review = AsyncMock(side_effect=httpx.ConnectTimeout(""))
    sleep = AsyncMock()
    calls = {"n": 0}

    def load(**kw):  # noqa: ANN003, ANN202
        calls["n"] += 1
        if kw.get("require_dashboard"):
            raise RuntimeError("dashboard settings could not be read")
        return _cfg()

    with (
        patch("mira.platforms.index_handlers._get_app_db"),
        patch("mira.platforms.gitlab.webhook.create_provider", return_value=provider),
        patch("mira.platforms.handlers.run_pr_review", new=review),
        patch("mira.core.review_retry.asyncio.sleep", new=sleep),
        patch(f"{RR}.load_config", new=load),
    ):
        await gw.handle_merge_request(_payload(), auth, "mira-bot")
    assert review.await_count == 1
    _note(provider)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cfg", "actor"),
    [
        (_cfg(blocked=["alice"]), "alice"),
        (_cfg(allowed=["bob"]), "alice"),
        (_cfg(allowed=["bob"]), ""),
    ],
    ids=["blocked", "not-allowed", "unknown-actor"],
)
async def test_sender_rechecked_against_author_filters(auth, cfg, actor):
    provider = _provider()
    review = AsyncMock(side_effect=httpx.ConnectTimeout(""))
    await _run(auth, provider, review, cfg=cfg, actor=actor)
    assert review.await_count == 1
    provider.post_comment.assert_not_called()


@pytest.mark.asyncio
async def test_moved_head_with_push_reviews_starts_a_fresh_full_review(auth):
    provider = _provider(_info(head=NEW))
    review = AsyncMock(side_effect=[httpx.ConnectTimeout(""), None])
    await _run(auth, provider, review, cfg=_cfg(sync=True))
    assert review.await_count == 2
    second = review.await_args_list[1].kwargs
    # A new loop: attempt 1, no resume paths from the old head's diff.
    assert second["expected_head_sha"] == NEW
    assert second["retry"].number == 1
    assert second["retry"].resume_paths is None
    assert second["retry"].state.carried_failures == []
    assert second["full_diff"] is True
    assert second["expected_base_branch"] == "main"
    first = review.await_args_list[0].kwargs
    assert first["full_diff"] is False
    assert first["expected_base_branch"] == "main"
    assert review.await_args_list[1].args[5] is True
    provider.post_comment.assert_not_called()


@pytest.mark.asyncio
async def test_moved_head_restarts_are_bounded(auth):
    heads = iter(["c" * 40, "d" * 40, "e" * 40, "f" * 40])
    provider = _provider()
    provider.get_pr_info = AsyncMock(side_effect=lambda _u: _info(head=next(heads)))
    review = AsyncMock(side_effect=httpx.ConnectTimeout(""))
    await _run(auth, provider, review, cfg=_cfg(sync=True))
    assert review.await_count == 3
    assert "new commits" in _note(provider)


@pytest.mark.asyncio
@pytest.mark.parametrize("cfg", [_cfg(sync=False), _cfg(sync=True, blocked=["mallory"])])
async def test_moved_head_is_reported_when_the_push_is_not_ours(auth, cfg):
    provider = _provider(_info(head=NEW))
    review = AsyncMock(side_effect=httpx.ConnectTimeout(""))
    await _run(auth, provider, review, cfg=cfg)
    assert review.await_count == 1
    assert "new commits" in _note(provider)


def _superseded():  # noqa: ANN202
    from mira.models import ReviewResult

    return ReviewResult(summary="", skipped_reason="Superseded", superseded=True)


@pytest.mark.asyncio
async def test_engine_superseded_head_starts_a_fresh_review(auth):
    provider = _provider(_info(head=NEW))
    review = AsyncMock(side_effect=[_superseded(), None])
    await _run(auth, provider, review, cfg=_cfg(sync=True))
    assert review.await_count == 2
    second = review.await_args_list[1].kwargs
    assert second["expected_head_sha"] == NEW
    assert second["full_diff"] is True
    provider.post_comment.assert_not_called()


@pytest.mark.asyncio
async def test_engine_superseded_head_is_reported_without_push_reviews(auth):
    provider = _provider(_info(head=NEW))
    review = AsyncMock(return_value=_superseded())
    await _run(auth, provider, review, cfg=_cfg(sync=False))
    assert review.await_count == 1
    assert "new commits" in _note(provider)


@pytest.mark.asyncio
async def test_engine_superseded_retarget_is_reported(auth):
    provider = _provider(_info(base="release"))
    review = AsyncMock(return_value=_superseded())
    await _run(auth, provider, review)
    assert review.await_count == 1
    assert "target branch changed" in _note(provider)


@pytest.mark.asyncio
async def test_engine_superseded_then_closed_is_silent(auth):
    provider = _provider(_info(state="closed", head=NEW))
    review = AsyncMock(return_value=_superseded())
    await _run(auth, provider, review)
    assert review.await_count == 1
    provider.post_comment.assert_not_called()


@pytest.mark.asyncio
async def test_push_triggered_retry_respects_disabled_push_reviews(auth):
    provider = _provider()
    review = AsyncMock(side_effect=httpx.ConnectTimeout(""))
    await _run(auth, provider, review, cfg=_cfg(sync=False), action="update")
    assert review.await_count == 1
    provider.post_comment.assert_not_called()


@pytest.mark.asyncio
async def test_retry_without_event_head_is_reported_not_run_unbound(auth):
    provider = _provider()
    review = AsyncMock(side_effect=httpx.ConnectTimeout(""))
    await _run(auth, provider, review, head="")
    assert review.await_count == 1
    assert review.await_args.kwargs["expected_head_sha"] == ""
    assert "could not be verified" in _note(provider)


@pytest.mark.asyncio
async def test_retry_without_event_target_is_reported_not_resumed(auth):
    provider = _provider()
    review = AsyncMock(side_effect=httpx.ConnectTimeout(""))
    await _run(auth, provider, review, target="")
    assert review.await_count == 1
    assert "could not be verified" in _note(provider)


@pytest.mark.asyncio
async def test_restarted_head_is_not_vouched_for_by_the_event_actor(auth):
    # After adopting a pushed head, author filters enabled during a later
    # backoff must refuse: the original sender is not the pusher.
    cfg = _cfg(sync=True)
    provider = _provider(_info(head=NEW))
    calls = {"n": 0}

    async def review(*_a, **_k):  # noqa: ANN002, ANN003, ANN202
        calls["n"] += 1
        if calls["n"] == 2:
            cfg.filter.allowed_authors = ["alice"]
        raise httpx.ConnectTimeout("")

    await _run(auth, provider, AsyncMock(side_effect=review), cfg=cfg)
    assert calls["n"] == 2
    provider.post_comment.assert_not_called()


@pytest.mark.asyncio
async def test_project_made_public_during_backoff_is_reviewed_as_public(auth):
    provider = _provider()
    provider.get_project_private = AsyncMock(return_value=False)
    review = AsyncMock(side_effect=[httpx.ConnectTimeout(""), None])
    await _run(auth, provider, review)
    assert review.await_args_list[1].args[5] is False


@pytest.mark.asyncio
async def test_unreadable_visibility_fails_the_attempt_and_is_reported(auth):
    provider = _provider()
    provider.get_project_private = AsyncMock(
        side_effect=ProviderError("Failed to fetch project visibility: x")
    )
    review = AsyncMock(side_effect=httpx.ConnectTimeout(""))
    await _run(auth, provider, review)
    # A "private" event flag is not trusted, so no attempt ran with a guess:
    # each failed on the visibility read.
    assert review.await_count == 0
    _note(provider)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("visibility", "private"), [("public", False), ("internal", None), ("private", True)]
)
async def test_provider_reads_project_visibility(visibility, private):
    from mira.providers.gitlab import GitLabProvider

    provider = GitLabProvider("tok")
    resp = MagicMock()
    resp.json.return_value = {"visibility": visibility}
    with patch.object(provider, "_request", new=AsyncMock(return_value=resp)):
        assert await provider.get_project_private("g", "p") is private


@pytest.mark.asyncio
async def test_provider_rejects_unknown_visibility():
    from mira.providers.gitlab import GitLabProvider

    provider = GitLabProvider("tok")
    resp = MagicMock()
    resp.json.return_value = {}
    with (
        patch.object(provider, "_request", new=AsyncMock(return_value=resp)),
        pytest.raises(ProviderError),
    ):
        await provider.get_project_private("g", "p")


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


@pytest.mark.asyncio
async def test_provider_reads_label_names():
    from mira.providers.gitlab import GitLabProvider

    provider = GitLabProvider("tok")
    resp = MagicMock()
    resp.json.return_value = {"labels": ["mira-paused", {"name": "x"}, {"title": "y"}]}
    with patch.object(provider, "_request", new=AsyncMock(return_value=resp)):
        assert await provider.get_pr_labels(URL) == ["mira-paused", "x", "y"]


@pytest.mark.asyncio
async def test_exhausted_partial_review_posts_a_failure_note(auth):
    from mira.models import ChunkFailure, ReviewResult

    provider = _provider()
    partial = ReviewResult(
        failed_paths=["a.py"],
        failed_chunks=[ChunkFailure(chunk_index=0, paths=["a.py"], reason="timeout")],
    )
    review = AsyncMock(return_value=partial)
    await _run(auth, provider, review)
    body = _note(provider)
    assert "could not be reviewed" in body


@pytest.mark.asyncio
async def test_security_only_failure_posts_a_failure_note(auth):
    from mira.models import ChunkFailure, ReviewResult

    provider = _provider()
    partial = ReviewResult(
        security_failures=[ChunkFailure(chunk_index=0, paths=["a.py"], reason="timeout")]
    )
    await _run(auth, provider, AsyncMock(return_value=partial))
    assert "could not be reviewed" in _note(provider)


@pytest.mark.asyncio
async def test_confirmed_internal_project_is_cached_as_not_public(auth):
    provider = _provider()
    provider.get_project_private = AsyncMock(return_value=None)
    review = AsyncMock(side_effect=[httpx.ConnectTimeout(""), None])
    with patch("mira.platforms.gitlab.review_retry.mark_not_public") as mark:
        await _run(auth, provider, review)
    assert mark.call_args_list == [call("g", "p")] * 2
    # The MR itself is reviewed with unknown visibility (known-public only).
    assert review.await_args_list[1].args[5] is None


def test_mark_not_public_writes_private_to_the_cache(monkeypatch):
    from mira.dashboard import api
    from mira.platforms.gitlab.review_retry import mark_not_public

    db = MagicMock()
    monkeypatch.setattr(api, "_app_db", db)
    mark_not_public("g", "p")
    db.set_repo_visibility.assert_called_once_with("g", "p", True, platform="gitlab")
