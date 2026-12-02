"""Automatic GitLab MR review with retry of transient failures.

A review that hits a transient error (connect timeout, 5xx, rate limit) is
retried through the shared :func:`run_with_retry` loop. Before each retry the
MR is read again and the same gates the webhook dispatcher applied are
re-applied, strictly:

* confirmed ineligibility (closed/merged, ``mira-paused``, ``@bot ignore``,
  a filtered sender, a filtered target branch) drops the retry silently;
* an eligibility read that fails is *not* ineligibility: it propagates, so the
  caller reports the failure on the MR instead of silently abandoning it;
* every attempt is bound to the head SHA that passed the dispatcher. When the
  head moves during the backoff, the old head's retry ends. With push reviews
  on, the newer push may have lost the review slot to this attempt, so a fresh
  full review of the new head runs (bounded). With push reviews off (or author
  filters that cannot vouch for the pusher) the change is reported instead;
* a changed target branch is reported: resume state from the old diff must
  not be applied to a different diff.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from mira.config import load_config
from mira.core.review_retry import RetryAttempt, RetryPolicy, run_with_retry
from mira.platforms.base_branch_policy import base_branch_is_filtered, repo_policy_json_strict
from mira.platforms.mentions import author_is_filtered

logger = logging.getLogger(__name__)

# Fresh full reviews started because the head moved during a backoff.
MAX_HEAD_RESTARTS = 2


class RetryAbandoned(Exception):
    """A pending retry ended for a reason the MR author should hear about.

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
) -> None:
    """Review the MR, retrying transient failures. Raises on a final failure."""
    from mira.platforms.handlers import PAUSE_LABEL, run_pr_review

    head = head_sha
    visibility = is_private
    restarts = 0
    while True:
        moved_to: list[str] = []

        async def _attempt(
            retry: RetryAttempt, bound: str = head, first_visibility: bool | None = visibility
        ) -> Any:
            return await run_pr_review(
                provider,
                owner,
                repo,
                iid,
                mr_url,
                # A retry does not replay the original event's visibility.
                first_visibility if retry.number == 1 else None,
                bot_name,
                platform="gitlab",
                pr_title=title,
                retry=retry,
                # The engine re-checks this after taking the review slot.
                expected_head_sha=bound,
            )

        async def _still_current(bound: str = head, moved: list[str] = moved_to) -> bool:
            # Read failures propagate: an unreadable MR or policy is unknown,
            # not ineligible.
            info = await provider.get_pr_info(mr_url)
            if info.pr_state in {"closed", "merged"}:
                return False
            if PAUSE_LABEL in await provider.get_pr_labels(mr_url):
                return False
            if _ignored(info.description or "", names):
                return False
            cfg = load_config(require_dashboard=True)
            filters = (cfg.filter.allowed_authors, cfg.filter.blocked_authors)
            if any(filters) and (not actor or author_is_filtered(actor, *filters)):
                return False
            if base_branch_is_filtered(
                f"{owner}/{repo}",
                info.base_branch,
                cfg,
                repo_policy_json_strict(owner, repo, "gitlab"),
            ):
                return False
            if target_branch and info.base_branch != target_branch:
                raise RetryAbandoned("The target branch changed while a retry was waiting.")
            if bound and info.head_sha and info.head_sha != bound:
                moved.append(info.head_sha)
                return False
            return True

        await run_with_retry(
            _attempt,
            policy=RetryPolicy.from_config(load_config().review),
            still_current=_still_current,
            label=mr_url,
        )
        if not moved_to:
            return
        await _check_restart_allowed(restarts)
        restarts += 1
        head = moved_to[0]
        visibility = None
        logger.info("Head of %s moved during a retry; reviewing %s afresh", mr_url, head[:7])


async def _check_restart_allowed(restarts: int) -> None:
    """Raise unless a fresh review of a moved head may run."""
    changed = "The merge request got new commits while a retry was waiting."
    cfg = load_config(require_dashboard=True)
    if not cfg.review.review_on_synchronize:
        # Pushes are not reviewed automatically: the new head is not ours.
        raise RetryAbandoned(changed)
    if any((cfg.filter.allowed_authors, cfg.filter.blocked_authors)):
        # The pusher is unknown here, so the author filters cannot vouch for it.
        raise RetryAbandoned(changed)
    if restarts >= MAX_HEAD_RESTARTS:
        raise RetryAbandoned(changed)
