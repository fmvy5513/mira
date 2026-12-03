"""Platform-neutral webhook handlers — shared by the GitHub and GitLab
webhook layers. Each takes a provider/auth and operates through the engine;
none is tied to a specific platform's payload shape."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

from mira import llm_outage, review_jobs
from mira.config import load_config
from mira.core.engine import ReviewEngine
from mira.core.review_retry import RetryAttempt, result_needs_retry, safe_failure_reason
from mira.core.review_status import tracker as review_tracker
from mira.dashboard.models_config import llm_config_for
from mira.index.store import IndexStore
from mira.llm import create_llm
from mira.llm.prompts.review import build_conversation_prompt
from mira.llm.tool_schemas import SUBMIT_THREAD_REPLY_TOOL
from mira.llm.utils import strip_code_fences, strip_think_blocks
from mira.models import ReviewResult
from mira.platforms.command_policy import is_command_allowed
from mira.platforms.mentions import strip_mentions

logger = logging.getLogger(__name__)

_REVIEW_KEYWORDS = {"review", "review this", "review this pr"}

_REJECT_KEYWORDS = {"reject", "dismiss", "resolve", "ignore"}

_REVIEW_REST_KEYWORDS = {"review-rest", "review rest", "rest", "continue"}

_HELP_KEYWORDS = {"help", "?", "commands"}

_THREAD_REPLY_ENV = Environment(
    loader=FileSystemLoader(
        str(Path(__file__).resolve().parents[1] / "llm" / "prompts" / "templates")
    ),
    trim_blocks=True,
    lstrip_blocks=True,
)

_THREAD_REPLY_TEMPLATE = _THREAD_REPLY_ENV.get_template("thread_reply.jinja2")

PAUSE_LABEL = "mira-paused"

_PAUSE_KEYWORDS = {"pause"}

_RESUME_KEYWORDS = {"resume"}


def classify_command(text: str, names: list[str], *, inline: bool = False) -> str:
    """Map a comment body to the command key used by command authorization."""
    normalized = strip_mentions(text, names).lower().strip()
    first_word = normalized.split()[0] if normalized.split() else ""
    if inline:
        return "reject" if first_word in _REJECT_KEYWORDS else "ask"
    if normalized in _REVIEW_KEYWORDS:
        return "review"
    if normalized in _REVIEW_REST_KEYWORDS:
        return "review_rest"
    if normalized in _HELP_KEYWORDS:
        return "help"
    if first_word in _PAUSE_KEYWORDS:
        return "pause"
    if first_word in _RESUME_KEYWORDS:
        return "resume"
    return "ask"


def _open_store(owner: str, repo: str, platform: str = "github") -> IndexStore:
    """Open an IndexStore for the given owner/repo."""
    return IndexStore.open(owner, repo, platform=platform)


def _help_message(bot_name: str) -> str:
    """Markdown help comment listing every command Mira understands."""
    return (
        f"### Mira commands\n\n"
        f"Mention `@{bot_name}` in a PR comment followed by one of these verbs:\n\n"
        f"| Command | What it does |\n"
        f"|---|---|\n"
        f"| `@{bot_name} review` | Re-run the full review on this PR. Useful after force-pushes or when you want a fresh pass. |\n"
        f"| `@{bot_name} review-rest` | Review files that were skipped or not reviewed because a chunk failed. Aliases: `rest`, `continue`. |\n"
        f"| `@{bot_name} pause` | Pause Mira on this PR. No more reviews until you resume. Adds a `mira-paused` label. |\n"
        f"| `@{bot_name} resume` | Resume Mira on a paused PR and re-review the latest diff. |\n"
        f"| `@{bot_name} help` | Show this message. Aliases: `?`, `commands`. |\n"
        f"| `@{bot_name} <anything else>` | Ask a free-form question about the PR. Mira will reply inline using the PR diff as context. |\n\n"
        f"On an inline review comment Mira posted, reply with `@{bot_name} reject` "
        f"(aliases: `dismiss`, `resolve`, `ignore`) to mark the thread resolved and "
        f"teach Mira not to make similar suggestions in the future.\n\n"
        f"To skip a PR entirely, include `@{bot_name} ignore` in the PR body.\n\n"
        f"Full docs: https://docs.miracode.ai/commands"
    )


def _reviewed_head(engine: Any) -> str:
    """The head SHA the engine actually reviewed (read when the review began)."""
    head = getattr(getattr(engine, "_pr_info", None), "head_sha", "")
    return head if isinstance(head, str) else ""


async def run_pr_review(
    provider: Any,
    owner: str,
    repo: str,
    number: int,
    pr_url: str,
    is_private: bool | None,
    bot_name: str,
    platform: str = "github",
    pr_title: str = "",
    retry: RetryAttempt | None = None,
    expected_head_sha: str = "",
    full_diff: bool = False,
    installation_id: int = 0,
    expected_base_branch: str = "",
    sender: str = "",
    push_triggered: bool = False,
) -> ReviewResult | None:
    """Platform-neutral review core: review a PR/MR and post the result.

    Shared by the GitHub and GitLab webhook handlers — everything here goes
    through the ``provider`` abstraction and the engine, so it's the same for
    every platform.

    ``retry`` is set by the automatic retry loop: it lets the engine word the
    check run ("retrying, attempt 2 of 3") and, after a partly failed review,
    resumes only the failed paths exactly like ``review-rest``.

    ``full_diff`` skips the round-2 narrowing to the commits since the last
    reviewed head (used when the PR's base branch changed).

    Returns the review result, or ``None`` when another review already holds
    the PR's slot.
    """
    repo_full = f"{owner}/{repo}"

    # Atomically claim the slot — avoids stacking redundant runs when
    # two concurrent webhooks arrive. Returns False if already reviewing.
    if not review_tracker.try_start(repo_full, number, pr_title, pr_url):
        logger.info("Review already in progress for %s, skipping", pr_url)
        return None

    # Any failure after the claim (setup included) must release the slot.
    engine = None
    try:
        config = load_config()
        from mira.dashboard.models_config import llm_config_for

        llm = create_llm(llm_config_for("review", config.llm))
        indexing_llm = create_llm(llm_config_for("indexing", config.llm))
        security_llm = create_llm(llm_config_for("security", config.llm))
        engine = ReviewEngine(
            config=config,
            llm=llm,
            provider=provider,
            bot_name=bot_name,
            indexing_llm=indexing_llm,
            security_llm=security_llm,
        )
        engine.expected_head_sha = expected_head_sha
        engine.expected_base_branch = expected_base_branch
        # Use this attempt's verified visibility even if caching it fails.
        engine.repo_private = is_private
        if full_diff:
            engine._force_full_diff = True  # type: ignore[attr-defined]
        if retry is not None:
            engine.retry_info = retry
            if retry.resume_paths:
                engine._review_only_paths = set(retry.resume_paths)  # type: ignore[attr-defined]

        from mira.dashboard.api import _app_db

        # Keep visibility current — the blast-radius filter relies on it to avoid
        # naming private repos in a public repo's review. ``None`` = unknown (a
        # retry does not replay the original event's value).
        if is_private is not None:
            try:
                _app_db.set_repo_visibility(owner, repo, is_private, platform=platform)
            except sqlite3.OperationalError as exc:
                logger.debug("set_repo_visibility failed (ignored): %s", exc)

        repo_record = _app_db.get_repo(owner, repo, platform=platform)
        is_indexed = bool(repo_record and repo_record.status == "ready")

        logger.info("Reviewing %s (indexed=%s)", pr_url, is_indexed)
        result = await engine.review_pr(pr_url)
        # A partly failed review that will be retried is not "completed".
        will_retry = bool(retry is not None and retry.will_retry and result_needs_retry(result))
        if will_retry:
            review_tracker.fail(repo_full, number, "incomplete; retrying")
        else:
            review_tracker.complete(repo_full, number)
    except Exception as exc:
        review_tracker.fail(repo_full, number, str(exc))
        # Every model endpoint failed and no retry is left: park the review.
        outage = llm_outage.exception_outage_class(exc)
        if outage and not (retry is not None and retry.will_retry):
            parked_exc = await llm_outage.on_review_outage(
                provider,
                platform=platform,
                owner=owner,
                repo=repo,
                number=number,
                pr_url=pr_url,
                pr_title=pr_title,
                head_sha=expected_head_sha or _reviewed_head(engine),
                installation_id=installation_id,
                error_class=outage,
                full_diff=full_diff,
                sender=sender or review_jobs.attempt_sender(),
                push_triggered=push_triggered,
            )
            if parked_exc:
                # Recovery is pending: the failure is not final.
                llm_outage.mark_parked(exc)
        raise

    # The walkthrough comment already carries the "more accurate after indexing"
    # nudge for unindexed repos, so we don't post a separate note here — that
    # would repeat on every push.

    logger.info("Review complete for %s", pr_url)

    # Model-service health: a review in which every chunk failed on the model
    # is parked for a later retry (unless an attempt is still to come); one the
    # model answered ends any outage.
    result_outage = llm_outage.result_outage_class(result)
    parked = False
    if result_outage and not will_retry:
        parked = await llm_outage.on_review_outage(
            provider,
            platform=platform,
            owner=owner,
            repo=repo,
            number=number,
            pr_url=pr_url,
            pr_title=pr_title,
            head_sha=expected_head_sha or _reviewed_head(engine),
            installation_id=installation_id,
            error_class=result_outage,
            full_diff=full_diff,
            sender=sender or review_jobs.attempt_sender(),
            push_triggered=push_triggered,
        )
    elif llm_outage.result_proves_model_up(result):
        # A partial review ends the outage but leaves the parked review be, and
        # one still to be retried is not finished either.
        await llm_outage.on_review_ok(
            platform,
            owner,
            repo,
            number,
            complete=not will_retry and not result.failed_chunks and not result.superseded,
        )

    # Outbound events describe the FINAL outcome: a partial attempt that will
    # be retried, one superseded by a newer push, or one parked for a retry
    # after a model outage reports nothing here.
    if will_retry or result.superseded or parked:
        return result

    if result_outage:
        # Every chunk failed on the model and nothing is stored for a retry
        # (outage handling off, or it could not be stored): not a completed
        # review, so say it failed.
        from mira.outbound_webhooks import REVIEW_FAILED, dispatch_event

        await dispatch_event(
            REVIEW_FAILED,
            {
                "repo": repo_full,
                "pr_url": pr_url,
                "number": number,
                "error": "The model service was unavailable for every review chunk",
            },
        )
        return result

    from mira.models import Severity, build_review_stats
    from mira.outbound_webhooks import (
        REVIEW_COMPLETED,
        REVIEW_HIGH_SEVERITY,
        dispatch_event,
    )

    stats = build_review_stats(result.comments)
    event_data = {
        "repo": repo_full,
        "pr_url": pr_url,
        "number": number,
        "comments": len(result.comments),
        "key_issues": len(result.key_issues),
        "severities": {sev.name.lower(): n for sev, n in stats.items()},
    }
    await dispatch_event(REVIEW_COMPLETED, event_data)
    if any(sev >= Severity.WARNING for sev in stats):
        await dispatch_event(REVIEW_HIGH_SEVERITY, event_data)
    return result


def _manual_review_reply(result: Any, actor: str, mention: str) -> str:
    """Short reply to a manual ``review`` / ``review-rest`` command.

    The check run is the passive signal, but someone who typed the command
    expects an answer in the thread even when the run changed nothing.
    """
    if result is None:
        return f"> @{actor}: a review is already running on this PR. It will report when done."
    if getattr(result, "already_reviewed_sha", ""):
        sha = result.already_reviewed_sha[:7]
        return (
            f"> @{actor}: nothing new to review. Commit `{sha}` was already reviewed and "
            "nothing has changed since. Push a new commit to get a new review."
        )
    if getattr(result, "superseded", False):
        # Nothing was reviewed; with push reviews off nothing replaces it.
        return (
            f"> @{actor}: the review stopped because the PR changed (new commits or a new "
            f"target branch) while it was running. Comment `{mention} review` to review it again."
        )
    failed = len(getattr(result, "failed_chunks", []) or [])
    if failed:
        return (
            f"> @{actor}: the review is incomplete: {failed} part(s) could not be reviewed. "
            f"Comment `{mention} review-rest` to retry the failed files."
        )
    if getattr(result, "skipped_reason", None):
        reason = str(result.skipped_reason).rstrip(".")
        return f"> @{actor}: no review was needed. {reason}."
    files = getattr(result, "reviewed_files", 0) or 0
    count = len(getattr(result, "comments", []) or [])
    what = f"{files} file{'s' if files != 1 else ''}" if files else "the diff"
    if count:
        return (
            f"> @{actor}: review done. Reviewed {what} and posted "
            f"{count} comment{'s' if count != 1 else ''}."
        )
    return f"> @{actor}: review done. Reviewed {what} and found no issues."


def _manual_failure_reply(
    actor: str, mention: str, exc: BaseException, *, has_progress: bool = False
) -> str:
    """Reply for a manual review that raised. Safe reason only, never ``str(exc)``.

    ``review-rest`` resumes saved progress; with none saved it would claim every
    file is covered, so a full ``review`` is recommended instead.
    """
    cmd = "review-rest" if has_progress else "review"
    return (
        f"> @{actor}: the review failed. {safe_failure_reason(exc)} "
        f"Comment `{mention} {cmd}` to retry."
    )


def _has_resumable_progress(owner: str, repo: str, number: int, platform: str) -> bool:
    try:
        from mira.dashboard.api import _app_db

        progress = _app_db.get_pr_review_progress(owner, repo, number, platform=platform)
        return bool(progress and progress.skipped_paths)
    except Exception as exc:
        logger.debug("Could not read review progress: %s", exc)
        return False


async def _reply_to_command(provider: Any, pr_url: str, text: str) -> None:
    """Best-effort reply on the PR; a failure to reply never fails the command."""
    try:
        pr_info = await provider.get_pr_info(pr_url)
        await provider.post_comment(pr_info, text)
    except Exception as exc:
        logger.warning("Could not post command reply on %s: %s", pr_url, type(exc).__name__)


async def run_pr_command(
    provider: Any,
    owner: str,
    repo: str,
    number: int,
    pr_url: str,
    question: str,
    actor: str,
    bot_name: str,
    platform: str = "github",
    pr_title: str = "",
    user_id: int | str | None = None,
) -> None:
    """Platform-neutral handler for an @-mention command on a PR/MR.

    Dispatches help / review / review-rest / free-form Q&A through the provider
    and engine. Shared by the GitHub and GitLab comment handlers.
    """
    repo_full = f"{owner}/{repo}"
    config = load_config()

    command = classify_command(question, [])
    if not await is_command_allowed(
        config,
        command,
        actor,
        provider=provider,
        owner=owner,
        repo=repo,
        user_id=user_id,
    ):
        return

    # Pause/resume/reject have dedicated handlers; never fall through to a
    # paid free-form answer if one is misrouted here.
    if command not in {"review", "review_rest", "help", "ask"}:
        logger.warning("Command %r cannot run through run_pr_command", command)
        return

    from mira.dashboard.models_config import llm_config_for

    llm = create_llm(llm_config_for("review", config.llm))
    indexing_llm = create_llm(llm_config_for("indexing", config.llm))
    security_llm = create_llm(llm_config_for("security", config.llm))

    is_review = command == "review"
    is_review_rest = command == "review_rest"
    is_help = command == "help"

    if is_help:
        pr_info_for_help = await provider.get_pr_info(pr_url)
        await provider.post_comment(pr_info_for_help, _help_message(bot_name))
        logger.info("Help requested on %s by @%s", pr_url, actor)
        return

    progress = None
    # Set when review-rest cannot resume and a full review must run instead.
    rest_fallback = False
    pr_info_now = None
    if is_review_rest:
        from mira.dashboard.api import _app_db

        try:
            # Progress recorded against another target branch describes a
            # different diff; resuming it would skip files the new diff has.
            pr_info_now = await provider.get_pr_info(pr_url)
            progress = _app_db.get_pr_review_progress(
                owner, repo, number, platform=platform, base_branch=pr_info_now.base_branch
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "review-rest on %s: progress unverifiable: %s", pr_url, type(exc).__name__
            )
            progress = None
        if not progress or pr_info_now is None:
            # Nothing recorded for this target (e.g. the earlier attempt raised
            # before saving progress, or the PR was retargeted): there is
            # nothing to resume, so run a full review.
            logger.info("review-rest on %s has no recorded progress; full review", pr_url)
            rest_fallback = True
        elif (
            pr_info_now.base_branch != progress.base_branch
            or not progress.head_sha
            or pr_info_now.head_sha != progress.head_sha
        ):
            # Retargeted or pushed since the progress was recorded (or its head
            # is unknown): both its coverage and its path list are of another
            # diff, so review the current one.
            logger.info("review-rest on %s: PR changed since progress; full review", pr_url)
            rest_fallback = True
        if rest_fallback:
            is_review_rest = False
            progress = None

    if is_review_rest and progress is not None and not progress.skipped_paths:
        # Re-read just before claiming coverage: the PR may have moved since
        # the progress was looked up.
        try:
            fresh = await provider.get_pr_info(pr_url)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "review-rest on %s: coverage recheck failed: %s", pr_url, type(exc).__name__
            )
            fresh = None
        if (
            fresh is not None
            and fresh.head_sha
            and fresh.head_sha == progress.head_sha
            and fresh.base_branch == progress.base_branch
        ):
            await provider.post_comment(
                fresh,
                f"> @{actor}: nothing left to review — every file in this "
                f"PR at commit `{fresh.head_sha[:12]}` has already been covered. 🎉",
            )
            return
        logger.info("review-rest on %s: PR changed before reply; full review", pr_url)
        is_review_rest = False
        progress = None
        rest_fallback = True

    if is_review_rest and progress is not None:
        engine = ReviewEngine(
            config=config,
            llm=llm,
            provider=provider,
            bot_name=bot_name,
            indexing_llm=indexing_llm,
            security_llm=security_llm,
        )
        engine._review_only_paths = set(progress.skipped_paths)  # type: ignore[attr-defined]
        # The path list belongs to this target: a retarget makes the engine
        # return superseded instead of reviewing the new diff through it.
        engine.expected_base_branch = progress.base_branch
        # ... and to the head it was recorded at: a push after the check above
        # also returns superseded.
        engine.expected_head_sha = progress.head_sha
        if not review_tracker.try_start(repo_full, number, pr_title, pr_url):
            logger.info("Review already in progress for %s, skipping", pr_url)
            await _reply_to_command(provider, pr_url, _manual_review_reply(None, actor, ""))
            return
        logger.info(
            "review-rest on %s by @%s — %d file(s)", pr_url, actor, len(progress.skipped_paths)
        )
        try:
            result = await engine.review_pr(pr_url)
            review_tracker.complete(repo_full, number)
            # A review the model answered ends an outage and clears a parked retry.
            if llm_outage.result_proves_model_up(result):
                await llm_outage.on_review_ok(
                    platform,
                    owner,
                    repo,
                    number,
                    complete=not result.failed_chunks and not result.superseded,
                )
        except Exception as exc:
            review_tracker.fail(repo_full, number, str(exc))
            await _reply_to_command(
                provider,
                pr_url,
                _manual_failure_reply(
                    actor,
                    f"@{bot_name}",
                    exc,
                    has_progress=_has_resumable_progress(owner, repo, number, platform),
                ),
            )
            raise
        if getattr(result, "superseded", False):
            # Retargeted or pushed after the progress was read: drop the stale
            # path list and review the current diff in full.
            logger.info("review-rest on %s: PR changed mid-review; full review", pr_url)
            rest_fallback = True
        else:
            await _reply_to_command(
                provider, pr_url, _manual_review_reply(result, actor, f"@{bot_name}")
            )
    if rest_fallback:
        # A full review is its own command: allowed to resume is not allowed
        # to review everything.
        if not await is_command_allowed(
            config,
            "review",
            actor,
            provider=provider,
            owner=owner,
            repo=repo,
            user_id=user_id,
        ):
            logger.info("review-rest on %s: full review not allowed for @%s", pr_url, actor)
            await _reply_to_command(
                provider,
                pr_url,
                f"> @{actor}: there is nothing to resume for the current revision, and a "
                "full review needs the `review` command, which you are not allowed to run.",
            )
            return
        is_review = True
    if is_review:
        engine = ReviewEngine(
            config=config,
            llm=llm,
            provider=provider,
            bot_name=bot_name,
            indexing_llm=indexing_llm,
            security_llm=security_llm,
        )
        if rest_fallback:
            # Nothing was resumed: an incremental compare from an older
            # baseline would skip files that were never reviewed.
            engine._force_full_diff = True  # type: ignore[attr-defined]
        if not review_tracker.try_start(repo_full, number, pr_title, pr_url):
            logger.info("Review already in progress for %s, skipping", pr_url)
            await _reply_to_command(provider, pr_url, _manual_review_reply(None, actor, ""))
            return
        logger.info("Re-review triggered for %s by @%s", pr_url, actor)
        try:
            result = await engine.review_pr(pr_url)
            review_tracker.complete(repo_full, number)
            # A review the model answered ends an outage and clears a parked retry.
            if llm_outage.result_proves_model_up(result):
                await llm_outage.on_review_ok(
                    platform,
                    owner,
                    repo,
                    number,
                    complete=not result.failed_chunks and not result.superseded,
                )
        except Exception as exc:
            review_tracker.fail(repo_full, number, str(exc))
            await _reply_to_command(
                provider,
                pr_url,
                _manual_failure_reply(
                    actor,
                    f"@{bot_name}",
                    exc,
                    has_progress=_has_resumable_progress(owner, repo, number, platform),
                ),
            )
            raise
        await _reply_to_command(
            provider, pr_url, _manual_review_reply(result, actor, f"@{bot_name}")
        )
    elif not is_review_rest:
        pr_info = await provider.get_pr_info(pr_url)
        diff_text = await provider.get_pr_diff(pr_info)
        messages = build_conversation_prompt(
            question=question,
            diff_text=diff_text,
            pr_title=pr_info.title,
            pr_description=pr_info.description,
        )
        response = await llm.complete(messages, json_mode=False)
        await provider.post_comment(pr_info, f"> @{actor} asked: {question}\n\n{response}")
        logger.info("Replied to comment on %s", pr_url)


async def run_thread_reply(
    provider: Any,
    pr_info: Any,
    human_reply: str,
    comment_id: int,
    *,
    original_suggestion: str = "",
    thread_id: str | None = None,
    comment_node_id: str | None = None,
    comment_path: str = "",
    comment_line: int = 0,
    actor: str = "",
    bot_name: str = "miracodeai",
    platform: str = "github",
    user_id: int | str | None = None,
) -> None:
    """Platform-neutral free-form thread reply with intent classification.

    The LLM classifies the human's message and we respond accordingly:
    ``disagreement`` → reply + resolve the thread + record a ``rejected``
    feedback signal (same learning signal as an explicit reject); ``question``
    → answer, leave open; ``agreement`` / ``other`` → acknowledge, leave open.
    """
    config = load_config()
    if not await is_command_allowed(
        config,
        "ask",
        actor,
        provider=provider,
        owner=pr_info.owner,
        repo=pr_info.repo,
        user_id=user_id,
    ):
        return
    llm = create_llm(llm_config_for("indexing", config.llm))
    prompt = _THREAD_REPLY_TEMPLATE.render(
        user_reply=human_reply or "(empty)",
        original_suggestion=original_suggestion,
    )
    # Tool calling forces a schema-valid result — more reliable than parsing
    # free-form JSON. The provider's tenacity decorator retries transient fails.
    try:
        raw = await llm.complete_with_tools(
            messages=[{"role": "user", "content": prompt}],
            tools=[SUBMIT_THREAD_REPLY_TOOL],
            temperature=0.0,
        )
        data = json.loads(strip_think_blocks(strip_code_fences(raw))) if raw else {}
    except Exception as exc:
        logger.warning("Free-form thread reply LLM call failed: %s", exc)
        return

    intent = str(data.get("intent", "other")).lower()
    reply_text = str(data.get("reply", "")).strip()
    if not reply_text:
        logger.warning("Free-form thread reply: empty reply (intent=%s). Skipping.", intent)
        return

    try:
        await provider.reply_to_review_comment(pr_info, comment_id, reply_text)
    except Exception as exc:
        logger.warning("Failed to post thread reply: %s", exc)
        return

    # A free-form disagreement is an implicit ``reject``: resolving the thread
    # and recording feedback must honour the reject policy, not just ``ask``.
    if intent == "disagreement" and await is_command_allowed(
        config,
        "reject",
        actor,
        provider=provider,
        owner=pr_info.owner,
        repo=pr_info.repo,
        user_id=user_id,
    ):
        try:
            tid = thread_id
            if tid is None and comment_node_id:
                tid = await provider.get_thread_id_for_comment(comment_node_id, pr_info)
            if tid:
                await provider.resolve_threads(pr_info, [tid])
        except Exception as exc:
            logger.warning("Failed to resolve disagreement thread: %s", exc)
        try:
            store = _open_store(pr_info.owner, pr_info.repo, platform)
            try:
                store.record_feedback(
                    pr_number=pr_info.number,
                    pr_url=pr_info.url,
                    comment_path=comment_path,
                    comment_line=comment_line,
                    comment_category="",
                    comment_severity="",
                    comment_title="",
                    signal="rejected",
                    actor=actor,
                )
            finally:
                store.close()
        except Exception as fb_err:
            logger.debug("Failed to record disagreement feedback: %s", fb_err)

    logger.info("Thread reply (%s) on %s: %s", intent, pr_info.url, reply_text[:80])


async def run_pr_merged_learning(
    provider: Any,
    pr_info: Any,
    bot_name: str,
    merged_by: str,
    platform: str = "github",
) -> None:
    """Platform-neutral merge-time learning: record accept/reject + human-review
    signals and synthesize rules. Shared by GitHub and GitLab."""
    from mira.providers.formatting import parse_bot_comment_metadata

    owner, repo, number, pr_url = pr_info.owner, pr_info.repo, pr_info.number, pr_info.url
    store = _open_store(owner, repo, platform)
    accepted = 0
    human_recorded = 0
    deterministic_rules = 0
    llm_rules = 0
    try:
        existing = store.list_feedback(limit=2000)
        if any(
            e.signal in ("accepted", "human_review") and e.pr_number == number for e in existing
        ):
            logger.info("PR %s already processed for merge-time learning", pr_url)
            return
        rejected_locations = {
            (e.comment_path, e.comment_line)
            for e in existing
            if e.signal == "rejected" and e.pr_number == number
        }

        try:
            bot_threads = await provider.get_all_bot_threads(pr_info)
        except Exception as exc:
            logger.warning("Failed to fetch bot threads for %s: %s", pr_url, exc)
            bot_threads = []

        bot_events: list[dict] = []
        for thread in bot_threads:
            if (thread.path, thread.line) in rejected_locations:
                continue
            meta = parse_bot_comment_metadata(thread.body)
            if not meta["category"]:
                continue
            bot_events.append(
                {
                    "pr_number": number,
                    "pr_url": pr_url,
                    "comment_path": thread.path,
                    "comment_line": thread.line,
                    "comment_category": meta["category"],
                    "comment_severity": meta["severity"],
                    "comment_title": meta["title"],
                    "signal": "accepted",
                    "actor": merged_by,
                    "pr_author": pr_info.author,
                }
            )

        try:
            human_comments = await provider.get_human_review_comments(pr_info, bot_name)
        except Exception as exc:
            logger.warning("Failed to fetch human review comments for %s: %s", pr_url, exc)
            human_comments = []

        human_events: list[dict] = []
        for hc in human_comments:
            body = (hc.body or "").strip()
            if not body:
                continue
            human_events.append(
                {
                    "pr_number": number,
                    "pr_url": pr_url,
                    "comment_path": hc.path,
                    "comment_line": hc.line,
                    "comment_category": "human_review",
                    "comment_severity": "",
                    "comment_title": body[:2000],
                    "signal": "human_review",
                    "actor": hc.author,
                    "pr_author": pr_info.author,
                }
            )

        if bot_events:
            store.record_bulk_feedback(bot_events)
            accepted = len(bot_events)
        if human_events:
            store.record_bulk_feedback(human_events)
            human_recorded = len(human_events)

        from mira.analysis.feedback import synthesize_from_human_reviews, synthesize_rules

        deterministic_rules = synthesize_rules(store)

        if human_recorded > 0:
            try:
                config = load_config()
                from mira.dashboard.models_config import llm_config_for

                indexing_llm = create_llm(llm_config_for("indexing", config.llm))
                llm_rules = await synthesize_from_human_reviews(store, indexing_llm)
            except Exception as exc:
                logger.warning("LLM rule synthesis failed for %s: %s", pr_url, exc)
    finally:
        store.close()

    logger.info(
        "PR merged %s: recorded %d accepted + %d human review events; "
        "upserted %d deterministic + %d LLM rules",
        pr_url,
        accepted,
        human_recorded,
        deterministic_rules,
        llm_rules,
    )
