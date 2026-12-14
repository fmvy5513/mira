"""Automatic GitLab MR review with retry of transient failures.

A review that hits a transient error (connect timeout, 5xx, rate limit) is
retried through the shared :func:`run_with_retry` loop. Before each retry the
MR is read again and the dispatcher's gates are re-applied, strictly
(:func:`_gate`):

* confirmed ineligibility (closed/merged, ``mira-paused``, ``@bot ignore``,
  a filtered sender, a filtered target branch, push reviews switched off for a
  push-triggered review) drops the retry silently;
* an eligibility read that fails is *not* ineligibility: it propagates, so the
  caller reports the failure on the MR instead of silently abandoning it;
* every attempt is bound to the head SHA and target branch that passed the
  dispatcher, and the engine re-checks both after taking the review slot. A
  retry without a verifiable event head is reported, never run unbound;
* when the head moves (seen by the gate or by the engine, which then returns a
  superseded result) the old head's loop ends. With push reviews on, the newer
  push may have lost the review slot to this attempt, so a fresh full review
  of the new head runs (bounded). Otherwise the change is reported;
* a changed target branch is reported: resume state from the old diff must not
  be applied to a different diff.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from mira.config import load_config
from mira.core.review_retry import RetryAttempt, RetryPolicy, run_with_retry
from mira.platforms.base_branch_policy import (
    base_branch_is_filtered,
    namespace_allows_auto_review,
    repo_policy_json_strict,
)
from mira.platforms.mentions import author_is_filtered

logger = logging.getLogger(__name__)

# Fresh full reviews started because the head moved.
MAX_HEAD_RESTARTS = 2

_CHANGED = "The merge request got new commits while the review was pending."
_RETARGETED = "The target branch changed while the review was pending."
_UNVERIFIED = "The commit under review could not be verified, so it was not retried."
_INCOMPLETE = "Some files could not be reviewed after every retry."


class RetryAbandoned(Exception):
    """A pending review ended for a reason the MR author should hear about.

    ``safe_reason`` is fixed wording, safe to post on the MR.
    """

    def __init__(self, safe_reason: str) -> None:
        super().__init__(safe_reason)
        self.safe_reason = safe_reason


def _ignored(description: str, names: list[str]) -> bool:
    return any(
        re.search(rf"@{re.escape(n)}[ \t]+ignore\b", description, re.IGNORECASE) for n in names
    )


async def run_gitlab_mr_review(
    provider: Any,
    *,
    owner: str,
    repo: str,
    iid: int,
    mr_url: str,
    is_private: bool | None,
    bot_name: str,
    names: list[str],
    title: str,
    head_sha: str,
    target_branch: str,
    actor: str,
    push_triggered: bool = False,
) -> None:
    """Review the MR, retrying transient failures. Raises on a final failure."""
    from mira.platforms.handlers import PAUSE_LABEL, run_pr_review

    async def _gate(bound: str, push: bool, who: str) -> str | None:
        """``None`` = confirmed ineligible; otherwise the MR's current head SHA.

        Read failures propagate: an unreadable MR or policy is unknown, not
        ineligible.
        """
        info = await provider.get_pr_info(mr_url)
        if info.pr_state in {"closed", "merged"}:
            return None
        if PAUSE_LABEL in await provider.get_pr_labels(mr_url):
            return None
        if _ignored(info.description or "", names):
            return None
        cfg = load_config(require_dashboard=True)
        if push and not cfg.review.review_on_synchronize:
            return None
        # Only automatic reviews come through here: re-check the namespace
        # allowlist in case it changed during backoff.
        if not namespace_allows_auto_review(f"{owner}/{repo}", cfg):
            return None
        filters = (cfg.filter.allowed_authors, cfg.filter.blocked_authors)
        if any(filters) and (not who or author_is_filtered(who, *filters)):
            return None
        if base_branch_is_filtered(
            f"{owner}/{repo}",
            info.base_branch,
            cfg,
            repo_policy_json_strict(owner, repo, "gitlab"),
        ):
            return None
        if target_branch and info.base_branch != target_branch:
            raise RetryAbandoned(_RETARGETED)
        # Without the event's head and target the retry cannot be bound to
        # what the dispatcher vetted: report it rather than run it unbound.
        if not bound or not target_branch or not info.head_sha:
            raise RetryAbandoned(_UNVERIFIED)
        return info.head_sha

    head = head_sha
    visibility = is_private
    push = push_triggered
    # Who the bound head is vouched for by: the event actor, then nobody once
    # a pushed head is adopted (its pusher is unknown here).
    who = actor
    restarts = 0
    while True:
        moved: list[str] = []

        async def _attempt(
            retry: RetryAttempt,
            bound: str = head,
            first_visibility: bool | None = visibility,
            full: bool = restarts > 0,
            sender: str = who,
            push_flag: bool = push,
        ) -> Any:
            # A delayed attempt does not replay the event's visibility: a
            # project made public during the backoff must not get a review
            # that names private dependents. A failed read fails the attempt
            # (retried, then reported); a guess is never stored.
            if retry.number == 1 and first_visibility is not None:
                private = first_visibility
            else:
                private = await provider.get_project_private(owner, repo)
                if private is None:
                    # Confirmed "internal": a stale "public" cache entry
                    # must not let it be named on public MRs as a dependent.
                    mark_not_public(owner, repo)
            return await run_pr_review(
                provider,
                owner,
                repo,
                iid,
                mr_url,
                private,
                bot_name,
                platform="gitlab",
                pr_title=title,
                retry=retry,
                # The engine re-checks both after taking the review slot.
                expected_head_sha=bound,
                expected_base_branch=target_branch,
                # A restart on a new head reviews the whole MR, not a compare.
                full_diff=full,
                # Kept with a parked review: its replay re-checks author filters.
                sender=sender,
                push_triggered=push_flag,
            )

        async def _still_current(
            bound: str = head, out: list[str] = moved, p: bool = push, w: str = who
        ) -> bool:
            current = await _gate(bound, p, w)
            if current is None:
                return False
            if current != bound:
                out.append(current)
                return False
            return True

        result = await run_with_retry(
            _attempt,
            policy=RetryPolicy.from_config(load_config().review),
            still_current=_still_current,
            label=mr_url,
        )
        if not moved:
            if result is None:
                return
            if not getattr(result, "superseded", False):
                if (
                    getattr(result, "failed_paths", None)
                    or getattr(result, "failed_chunks", None)
                    or getattr(result, "security_failures", None)
                ):
                    # The last attempt still left files unreviewed: say so on
                    # the MR even when no walkthrough reports it.
                    raise RetryAbandoned(_INCOMPLETE)
                return
            # The engine saw the head or target move after the gate passed.
            current = await _gate(head, push, who)
            if current is None:
                return
            if current == head:
                raise RetryAbandoned(_CHANGED)
            moved.append(current)
        _check_restart_allowed(restarts)
        restarts += 1
        head = moved[0]
        visibility = None
        # The new head came from a push: push-review policy now applies, and
        # the original event actor does not vouch for its pusher.
        push = True
        who = ""
        logger.info("Head of %s moved; reviewing %s afresh", mr_url, head[:7])


def mark_not_public(owner: str, repo: str) -> None:
    """Record a GitLab ``internal`` project as not public in the repo cache.

    The cache is what decides whether a project may be named as a dependent
    on another, public MR; ``internal`` is readable only by instance users.
    """
    try:
        from mira.dashboard.api import _app_db

        _app_db.set_repo_visibility(owner, repo, True, platform="gitlab")
    except Exception as exc:  # noqa: BLE001 — best effort, never fails a review
        logger.warning("Could not record %s/%s as not public: %s", owner, repo, type(exc).__name__)


def _check_restart_allowed(restarts: int) -> None:
    """Raise unless a fresh review of a moved head may run."""
    cfg = load_config(require_dashboard=True)
    # Pushes not reviewed automatically leave the new head unowned; an author
    # filter cannot vouch for an unknown pusher; restarts are bounded.
    if (
        not cfg.review.review_on_synchronize
        or any((cfg.filter.allowed_authors, cfg.filter.blocked_authors))
        or restarts >= MAX_HEAD_RESTARTS
    ):
        raise RetryAbandoned(_CHANGED)
