"""Dashboard admin routes"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from contextlib import nullcontext

from fastapi import HTTPException, Request
from pydantic import BaseModel, Field

from mira.config import FallbackModelConfig
from mira.dashboard import api as _api
from mira.dashboard.api import (
    _ALLOWED_OVERRIDE_SECTIONS,
    ApprovedEndpointView,
    BitbucketRepoRegister,
    FallbackModelView,
    ForgejoRepoRegister,
    GitLabRepoRegister,
    GlobalSettingsResponse,
    GlobalSettingsUpdate,
    ModelOption,
    ModelsResponse,
    ModelsUpdate,
    PendingUninstallModel,
    SetupRequest,
    WebhookCreate,
    WebhookUpdate,
    _humanize_pydantic_message,
    _require_admin,
    _run_initial_indexing,
    _webhook_public,
    logger,
    router,
)
from mira.index.store import IndexingSuperseded, IndexStore


async def _sync_platform_repos(
    platform: str, env_token: str, auth_class, backfill_fn, default_base_url: str, env_api_url: str
) -> dict:
    token = os.environ.get(env_token, "")
    if not token:
        raise HTTPException(status_code=400, detail=f"{env_token} is not configured")
    base_url = os.environ.get(env_api_url, default_base_url)
    count = await backfill_fn(auth_class(token, base_url))
    return {"registered": count}


async def _register_and_index_repo(platform: str, env_token: str, body: BaseModel) -> dict:
    token = os.environ.get(env_token, "")
    if not token:
        raise HTTPException(status_code=400, detail=f"{env_token} is not configured")
    owner, _, repo = body.project.strip("/").rpartition("/")
    if not owner or not repo:
        raise HTTPException(status_code=400, detail="project must be 'owner/repo'")

    _api._app_db.register_repo(owner, repo, platform=platform)

    async def _index() -> None:
        from mira.index.indexer import IndexingRecoveryPending, index_repo
        from mira.platforms.fetch import EmptyRepoError, make_fetcher

        store = None
        run = None
        try:
            store = IndexStore.open(owner, repo, platform=platform, allow_fallback=False)
            run = store.claim_index_run()
            with store.index_write(run):
                _api._app_db.set_repo_status(owner, repo, "indexing", platform=platform)
            await index_repo(
                owner=owner,
                repo=repo,
                store=store,
                fetcher=make_fetcher(platform, token),
                run=run,
                platform=platform,
            )
            with store.index_write(run):
                _api._app_db.set_repo_status(
                    owner,
                    repo,
                    "ready",
                    files_indexed=len(store.all_paths()),
                    bump_last_indexed=True,
                    platform=platform,
                )
        except IndexingSuperseded:
            logger.info("Indexing superseded for %s/%s", owner, repo)
        except Exception as exc:
            try:
                with store.index_write(run) if store is not None and run else nullcontext():
                    error = str(exc)
                    if isinstance(exc, IndexingRecoveryPending):
                        # This task ends here and nothing retries it, so the
                        # repository is not "indexing". Report a retryable
                        # failure; the store keeps its pending marker, so the
                        # retry still reconciles the unfinished index.
                        status = "failed"
                        error = f"Indexing stopped before the index was reconciled. Retry. {exc}"
                    else:
                        status = "empty" if isinstance(exc, EmptyRepoError) else "failed"
                    _api._app_db.set_repo_status(
                        owner, repo, status, error=error, platform=platform
                    )
                    if isinstance(exc, IndexingRecoveryPending):
                        logger.warning(
                            "%s index recovery for %s/%s ended unfinished: %s",
                            platform.title(),
                            owner,
                            repo,
                            exc,
                        )
                    elif status == "failed":
                        logger.exception(
                            "%s indexing failed for %s/%s", platform.title(), owner, repo
                        )
            except IndexingSuperseded:
                logger.info("Indexing superseded for %s/%s", owner, repo)
        finally:
            if store is not None:
                store.close()

    asyncio.create_task(_index())
    return {"status": "indexing", "owner": owner, "repo": repo, "platform": platform}


@router.post("/api/gitlab/sync")
async def sync_gitlab_projects(request: Request) -> dict:
    """Discover every GitLab project the configured token can access and
    register them (status pending), so they appear ready-to-index without
    waiting for a webhook. Idempotent."""
    _require_admin(request)
    from mira.platforms.gitlab.auth import GitLabTokenAuth
    from mira.platforms.gitlab.webhook import backfill_gitlab_projects

    return await _sync_platform_repos(
        "gitlab",
        "MIRA_GITLAB_TOKEN",
        GitLabTokenAuth,
        backfill_gitlab_projects,
        "https://gitlab.com/api/v4",
        "MIRA_GITLAB_API_URL",
    )


@router.post("/api/gitlab/repos")
async def register_gitlab_repo(body: GitLabRepoRegister, request: Request) -> dict:
    """Register a GitLab project and index it in the background.

    GitLab has no installation webhook, so repos are added explicitly. The
    access token comes from MIRA_GITLAB_TOKEN; add a project webhook pointing
    at ``/gitlab/webhook`` to get auto-review on new MRs.
    """
    _require_admin(request)
    return await _register_and_index_repo("gitlab", "MIRA_GITLAB_TOKEN", body)


@router.post("/api/forgejo/sync")
async def sync_forgejo_repos(request: Request) -> dict:
    """Discover every Forgejo repo the configured token can access and
    register them (status pending), so they appear ready-to-index without
    waiting for a webhook. Idempotent."""
    _require_admin(request)
    from mira.platforms.forgejo.auth import ForgejoTokenAuth
    from mira.platforms.forgejo.webhook import backfill_forgejo_repos

    return await _sync_platform_repos(
        "forgejo",
        "MIRA_FORGEJO_TOKEN",
        ForgejoTokenAuth,
        backfill_forgejo_repos,
        "https://codeberg.org/api/v1",
        "MIRA_FORGEJO_API_URL",
    )


@router.post("/api/forgejo/repos")
async def register_forgejo_repo(body: ForgejoRepoRegister, request: Request) -> dict:
    """Register a Forgejo repo and index it in the background.

    Forgejo has no installation webhook, so repos are added explicitly. The
    access token comes from MIRA_FORGEJO_TOKEN; add a repo webhook pointing
    at ``/forgejo/webhook`` to get auto-review on new PRs.
    """
    _require_admin(request)
    return await _register_and_index_repo("forgejo", "MIRA_FORGEJO_TOKEN", body)


@router.post("/api/bitbucket/sync")
async def sync_bitbucket_repos(request: Request) -> dict:
    """Discover every Bitbucket repo the configured credential can access (all
    of ``MIRA_BITBUCKET_WORKSPACE`` when set) and register them (status
    pending), so they appear ready-to-index without waiting for a webhook.
    Idempotent."""
    _require_admin(request)
    from mira.platforms.bitbucket.auth import BitbucketTokenAuth
    from mira.platforms.bitbucket.webhook import backfill_bitbucket_repos

    return await _sync_platform_repos(
        "bitbucket",
        "MIRA_BITBUCKET_TOKEN",
        BitbucketTokenAuth,
        backfill_bitbucket_repos,
        "https://api.bitbucket.org/2.0",
        "MIRA_BITBUCKET_API_URL",
    )


@router.post("/api/bitbucket/repos")
async def register_bitbucket_repo(body: BitbucketRepoRegister, request: Request) -> dict:
    """Register a Bitbucket repo and index it in the background.

    The credential comes from MIRA_BITBUCKET_TOKEN; add a repository (or
    workspace) webhook pointing at ``/bitbucket/webhook`` to get auto-review
    on new PRs.
    """
    _require_admin(request)
    return await _register_and_index_repo("bitbucket", "MIRA_BITBUCKET_TOKEN", body)


@router.get("/api/settings/models", response_model=ModelsResponse)
async def get_models(request: Request) -> ModelsResponse:
    from mira.config import MAX_LLM_FALLBACKS, load_config
    from mira.dashboard.backup_probe import probe_token
    from mira.dashboard.model_catalog import active_backend, build_options, fetch_catalog
    from mira.dashboard.models_config import (
        API_STYLES,
        FALLBACK_API_STYLES,
        FALLBACK_KEYS_SETTING,
        FALLBACK_REV_SETTING,
        THINKING_MODES,
        approved_fallback_endpoints,
        get_indexing_model,
        get_review_model,
        get_review_thinking_mode,
        get_security_model,
        read_fallback_keys,
        resolve_api_style,
        resolve_fallbacks,
        resolve_indexing_temperature,
    )

    config = load_config()
    indexing_temperature, temperature_source = resolve_indexing_temperature(
        config.llm, _api._app_db.get_setting("indexing_temperature")
    )
    db_indexing = _api._app_db.get_setting("indexing_model")
    db_review = _api._app_db.get_setting("review_model")
    db_security = _api._app_db.get_setting("security_model")
    indexing = get_indexing_model(config.llm, db_indexing)
    review = get_review_model(config.llm, db_review)
    security = get_security_model(config.llm, db_security, db_review)
    thinking = get_review_thinking_mode(
        config.llm, _api._app_db.get_setting("review_thinking_mode")
    )
    api_style = resolve_api_style(config.llm, _api._app_db.get_setting("api_style"))
    # One read, so the list, its keys and its revision belong together.
    snap = _api._app_db.get_settings_many(
        ["fallback_models", FALLBACK_KEYS_SETTING, FALLBACK_REV_SETTING]
    )
    fallbacks, fallbacks_source = resolve_fallbacks(
        config.llm, snap["fallback_models"], snap[FALLBACK_KEYS_SETTING]
    )
    user = getattr(request.state, "user", None)
    show_hint = bool(user and user.is_admin)

    backend = active_backend(config.llm)
    catalog = await fetch_catalog(config.llm)

    return ModelsResponse(
        indexing_model=indexing,
        indexing_temperature=indexing_temperature,
        indexing_temperature_source=temperature_source,
        config_indexing_temperature=config.llm.indexing_temperature,
        review_model=review,
        security_model=security,
        backend=backend,
        indexing_source="dashboard" if db_indexing else "config",
        review_source="dashboard" if db_review else "config",
        security_source="dashboard" if db_security else "config",
        config_indexing_model=get_indexing_model(config.llm),
        config_review_model=get_review_model(config.llm),
        config_security_model=get_security_model(config.llm),
        indexing_options=[ModelOption(**m) for m in build_options(backend, catalog, "indexing")],
        review_options=[ModelOption(**m) for m in build_options(backend, catalog, "review")],
        security_options=[ModelOption(**m) for m in build_options(backend, catalog, "review")],
        review_thinking_mode=thinking or "off",
        thinking_options=[ModelOption(**m) for m in THINKING_MODES],
        api_style=api_style,
        api_style_options=[ModelOption(**m) for m in API_STYLES],
        fallbacks=[_fallback_view(b, show_hint=show_hint) for b in fallbacks],
        fallbacks_source=fallbacks_source,
        config_fallbacks=[_fallback_view(b, show_hint=show_hint) for b in config.llm.fallbacks],
        fallback_api_style_options=[ModelOption(**m) for m in FALLBACK_API_STYLES],
        max_fallbacks=MAX_LLM_FALLBACKS,
        approved_fallback_endpoints=[
            ApprovedEndpointView(url=a.url, api_key_env=a.api_key_env, any_path=a.any_path)
            for a in approved_fallback_endpoints()
        ],
        fallbacks_rev=snap[FALLBACK_REV_SETTING] or "0",
        fallback_keys_unreadable=read_fallback_keys(snap[FALLBACK_KEYS_SETTING]).unreadable,
        fallbacks_probe_token=probe_token(
            fallbacks_source, fallbacks, snap[FALLBACK_REV_SETTING] or "0"
        ),
    )


def _fallback_view(backup: FallbackModelConfig, *, show_hint: bool = False) -> FallbackModelView:
    """A backup endpoint for the Models page: whether its key is set, never the key.

    The last four characters (``key_hint``) are shown to admins only.
    """
    if backup.api_key is not None:
        key = backup.api_key.get_secret_value()
        return FallbackModelView(
            model=backup.model,
            api_style=backup.api_style,
            base_url=backup.base_url,
            api_key_env="",
            key_set=True,
            key_source="stored",
            # Only for keys long enough that four characters reveal little.
            key_hint=f"…{key[-4:]}" if show_hint and len(key) >= 16 else "",
        )
    return FallbackModelView(
        model=backup.model,
        api_style=backup.api_style,
        base_url=backup.base_url,
        api_key_env=backup.api_key_env,
        key_set=not backup.api_key_env or bool(os.environ.get(backup.api_key_env)),
        key_source="env" if backup.api_key_env else "none",
    )


def _saved_key_urls(saved_list_value: str | None) -> set[str] | None:
    """Base URLs of the saved dashboard backups that carry a typed key.

    None when the saved list cannot be read.
    """
    from mira.dashboard.models_config import normalize_endpoint

    if not saved_list_value:
        return set()
    try:
        rows = json.loads(saved_list_value)
    except ValueError:
        return None
    if not isinstance(rows, list):
        return None
    return {
        normalize_endpoint(str(r.get("base_url", ""))) or ""
        for r in rows
        if isinstance(r, dict) and not r.get("api_key_env")
    }


def _checked_fallbacks(
    raw: object, saved_keys_value: str | None, saved_list_value: str | None = None
) -> tuple[str, str]:
    """Check a submitted backup list; return (fallback_models, fallback_keys) to store.

    Raises HTTPException(400) naming the backup at fault. Nothing a user
    typed (URL credentials, an API key) is echoed back.
    """
    from pydantic import ValidationError

    from mira.config import MAX_LLM_FALLBACKS, FallbackModelConfig
    from mira.dashboard.models_config import (
        approved_fallback_endpoints,
        can_store_fallback_keys,
        dashboard_endpoint_allowed,
        dump_fallback_keys,
        dump_fallbacks,
        fallback_approved,
        key_transport_ok,
        normalize_endpoint,
        read_fallback_keys,
    )

    read = read_fallback_keys(saved_keys_value)
    if raw is None:
        return "", ""
    if not isinstance(raw, list) or not all(isinstance(r, dict) for r in raw):
        raise HTTPException(status_code=400, detail="Backup models must be a list of backups.")
    if len(raw) > MAX_LLM_FALLBACKS:
        raise HTTPException(
            status_code=400,
            detail=f"At most {MAX_LLM_FALLBACKS} backup models are allowed.",
        )
    saved_keys = read.keys
    approved = approved_fallback_endpoints()
    backups: list[FallbackModelConfig] = []
    # Per base URL: the first backup that names it, and what the backups ask
    # for its key. A blank key field asks for nothing (keep what is saved).
    first_row: dict[str, int] = {}
    actions: dict[str, set[tuple[str, str]]] = {}
    for number, raw_row in enumerate(raw, start=1):
        row = dict(raw_row)
        # Write-only: never validated into the model, never echoed.
        typed = row.pop("api_key", None)
        clear = row.pop("clear_key", False) is True
        for display_only in ("key_set", "key_source", "key_hint"):
            row.pop(display_only, None)
        try:
            backup = FallbackModelConfig.model_validate(row)
        except ValidationError as exc:
            first = exc.errors(include_input=False, include_url=False)[0]
            raise HTTPException(
                status_code=400,
                detail=f"Backup {number}: {_humanize_pydantic_message(first)}",
            ) from None
        typed = typed.strip() if isinstance(typed, str) else ""
        if typed and not _usable_api_key(typed):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Backup {number}: the API key must be 1 to 1000 printable "
                    "characters with no spaces."
                ),
            )
        if backup.api_key_env:
            if typed:
                raise HTTPException(
                    status_code=400,
                    detail=f"Backup {number}: enter an API key or name a server variable, not both.",
                )
            if not fallback_approved(backup, approved):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Backup {number}: this server variable is not approved for this "
                        "base URL. Enter the API key on this page instead."
                    ),
                )
        elif not dashboard_endpoint_allowed(backup.base_url):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Backup {number}: this base URL is not allowed "
                    "(a link-local or cloud metadata address)."
                ),
            )
        else:
            url = normalize_endpoint(backup.base_url) or ""
            first_row.setdefault(url, number)
            wanted = actions.setdefault(url, set())
            if typed:
                wanted.add(("key", typed))
            elif clear:
                wanted.add(("clear", ""))
            if len(wanted) > 1:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Backup {number}: another backup uses this base URL with a "
                        "different key change. Backups with one base URL share one key: "
                        "change it on one of them only."
                    ),
                )
        backups.append(backup)

    if read.unreadable and actions:
        # The saved keys cannot be read with this server's secret, so they
        # cannot be pruned or merged one by one. Keep them only when the
        # key-bearing base URLs are unchanged and no key is changed, so that
        # restoring the secret brings them back. Replacing every key is a
        # fresh start. Anything in between is refused: it would either keep
        # a removed backup's key or lose another backup's key.
        unchanged = not any(actions.values()) and set(actions) == _saved_key_urls(saved_list_value)
        if unchanged:
            return dump_fallbacks(backups), saved_keys_value or ""
        if not all(actions.values()):
            raise HTTPException(
                status_code=400,
                detail=(
                    "The saved API keys cannot be read with this server's secret. "
                    "Restore the secret, or enter or remove the key of every backup "
                    "that uses one, then save."
                ),
            )
    # With no key-bearing backup left, unreadable keys are dropped with the rest.
    new_keys: dict[str, str] = {}
    for url, wanted in actions.items():
        if wanted:
            kind, value = next(iter(wanted))
            key = value if kind == "key" else ""
        else:
            key = saved_keys.get(url, "")
        if not key:
            continue
        if not key_transport_ok(url):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Backup {first_row[url]}: an API key is sent only over https "
                    "(or to this machine). Use an https base URL."
                ),
            )
        new_keys[url] = key
    if new_keys and not can_store_fallback_keys():
        raise HTTPException(
            status_code=400,
            detail=(
                "This server has no secret to encrypt API keys with. "
                "Set MIRA_SECRET_KEY on the server, then save again."
            ),
        )
    # Only keys for base URLs still in the list are kept.
    return dump_fallbacks(backups), dump_fallback_keys(new_keys)


def _usable_api_key(key: str) -> bool:
    """1 to 1000 printable ASCII characters, no spaces: safe in a header."""
    return 0 < len(key) <= 1000 and all(33 <= ord(c) <= 126 for c in key)


@router.get("/api/admin/settings", response_model=GlobalSettingsResponse)
def get_global_settings(request: Request) -> GlobalSettingsResponse:
    """Return the admin override blob + the effective config."""
    user = getattr(request.state, "user", None)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")

    from mira.config import load_config

    overrides = _api._app_db.get_global_review_overrides()
    effective = load_config().model_dump()
    return GlobalSettingsResponse(overrides=overrides, effective=effective)


@router.put("/api/admin/settings")
def set_global_settings(body: GlobalSettingsUpdate, request: Request) -> dict:
    """Replace the admin override blob. Pass `{"overrides": {}}` to clear."""
    user = getattr(request.state, "user", None)
    if not user or not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")

    bad = set(body.overrides.keys()) - _ALLOWED_OVERRIDE_SECTIONS
    if bad:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Override sections not allowed: {sorted(bad)}. "
                f"Permitted: {sorted(_ALLOWED_OVERRIDE_SECTIONS)}."
            ),
        )

    # Validate before persisting so a typo or wrong type fails the PUT
    # rather than the next PR review. Return a structured error so the
    # UI can render it inline under the offending input rather than as a
    # raw banner.
    from pydantic import ValidationError

    from mira.config import MiraConfig, _deep_merge, _global_defaults

    merged = _deep_merge(_global_defaults, body.overrides)
    try:
        MiraConfig.model_validate(merged)
    except ValidationError as exc:
        first = exc.errors()[0]
        raise HTTPException(
            status_code=400,
            detail={
                "field": ".".join(str(p) for p in first.get("loc", ())),
                "message": _humanize_pydantic_message(first),
            },
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail={"message": f"Invalid overrides: {exc}"}
        ) from exc

    _api._app_db.set_global_review_overrides(body.overrides)
    return {"ok": True}


@router.put("/api/settings/models")
async def put_models(request: Request) -> dict:
    """Save the Models settings.

    The body is parsed here, not by FastAPI: its validation errors repeat the
    rejected input, and this body can carry API keys an admin typed. A
    rejected body is answered with field names and messages only.
    """
    from fastapi.concurrency import run_in_threadpool
    from pydantic import ValidationError

    _require_admin(request)
    media = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media != "application/json" and not media.endswith("+json"):
        raise HTTPException(status_code=415, detail="Send the settings as JSON.")
    try:
        payload = json.loads(await request.body())
    except ValueError:
        raise HTTPException(status_code=400, detail="Send the settings as JSON.") from None
    try:
        body = ModelsUpdate.model_validate(payload)
    except ValidationError as exc:
        detail = [
            {"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]}
            for e in exc.errors(include_input=False, include_url=False, include_context=False)
        ]
        raise HTTPException(status_code=422, detail=detail) from None
    return await run_in_threadpool(set_models, body, request)


class BackupTestRequest(BaseModel):
    index: int
    # The list the page shows (fallbacks_probe_token): a test of "backup 2"
    # must not reach a different backup saved, or configured, since.
    token: str


@router.post("/api/settings/models/test-fallback")
async def test_fallback(body: BackupTestRequest, request: Request) -> dict:
    """Send a tiny prompt to one saved backup model, the way a review would.

    Tests the SAVED backup (list and keys as stored), never values typed on
    the page, so a key is only ever sent to the address it was saved for.
    The answer is a result code and a sentence, never the provider's text.
    """
    from mira.config import load_config
    from mira.dashboard.backup_probe import probe_backup, probe_token
    from mira.dashboard.models_config import (
        FALLBACK_KEYS_SETTING,
        FALLBACK_REV_SETTING,
        resolve_fallbacks,
    )

    _require_admin(request)
    config = load_config()
    snap = _api._app_db.get_settings_many(
        ["fallback_models", FALLBACK_KEYS_SETTING, FALLBACK_REV_SETTING]
    )
    fallbacks, source = resolve_fallbacks(
        config.llm, snap["fallback_models"], snap[FALLBACK_KEYS_SETTING]
    )
    if probe_token(source, fallbacks, snap[FALLBACK_REV_SETTING] or "0") != body.token:
        raise HTTPException(
            status_code=409,
            detail="The backup list changed since this page loaded. Reload the page.",
        )
    if not 0 <= body.index < len(fallbacks):
        raise HTTPException(status_code=404, detail="No saved backup with that number.")
    result = await probe_backup(config.llm, fallbacks[body.index])
    logger.info("Backup %d test: %s (%d ms)", body.index + 1, result.result, result.latency_ms)
    return {
        "ok": result.ok,
        "result": result.result,
        "message": result.message,
        "latency_ms": result.latency_ms,
        "http_status": result.http_status,
        "detail": result.detail,
    }


class BackupListModelsRequest(BaseModel):
    api_style: str
    base_url: str = Field(max_length=2000)
    # Write-only. Blank: the key saved for this base URL (unless use_saved_key
    # is false, e.g. "Remove saved key" is pending on the page).
    api_key: str = Field(default="", max_length=1000)
    api_key_env: str = Field(default="", max_length=200)
    use_saved_key: bool = True


@router.post("/api/settings/models/list-fallback-models")
async def list_fallback_models(request: Request) -> dict:
    """The model ids one backup endpoint offers, for the model dropdown.

    A typed key goes only to the typed base URL; a saved key only to the base
    URL it was saved for. The answer is model ids and a result code, never
    the provider's text.
    """
    from pydantic import ValidationError

    from mira.config import FALLBACK_API_STYLES
    from mira.dashboard.backup_models_list import list_models, resolve_list_key
    from mira.dashboard.models_config import FALLBACK_KEYS_SETTING, read_fallback_keys

    _require_admin(request)
    media = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media != "application/json" and not media.endswith("+json"):
        # A form post cannot make the server call an endpoint.
        raise HTTPException(status_code=415, detail="Send the request as JSON.")
    try:
        body = BackupListModelsRequest.model_validate(json.loads(await request.body()))
    except ValueError as exc:
        # Never FastAPI's default 422: it echoes the rejected input, and that
        # input can be an API key. ValidationError is a ValueError.
        detail = (
            [
                {"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]}
                for e in exc.errors(include_input=False, include_url=False, include_context=False)
            ]
            if isinstance(exc, ValidationError)
            else "Send the request as JSON."
        )
        raise HTTPException(status_code=422, detail=detail) from None
    if body.api_style not in FALLBACK_API_STYLES:
        raise HTTPException(status_code=400, detail="Choose an API style.")
    typed = body.api_key.strip()
    if typed and not _usable_api_key(typed):
        raise HTTPException(
            status_code=400,
            detail="The API key must be 1 to 1000 printable characters with no spaces.",
        )
    saved = read_fallback_keys(
        _api._app_db.get_settings_many([FALLBACK_KEYS_SETTING])[FALLBACK_KEYS_SETTING]
    ).keys
    resolved = resolve_list_key(
        api_style=body.api_style,
        base_url=body.base_url,
        typed_key=typed,
        api_key_env=body.api_key_env.strip(),
        use_saved_key=body.use_saved_key,
        saved_keys=saved,
    )
    if isinstance(resolved, str):
        raise HTTPException(status_code=400, detail=resolved)
    key, direct = resolved
    result = await list_models(body.api_style, body.base_url, key, direct=direct)
    logger.info("Backup model list: %s, %d models", result.result, len(result.models))
    return {
        "ok": result.ok,
        "result": result.result,
        "message": result.message,
        "http_status": result.http_status,
        "detail": result.detail,
        "models": result.models,
    }


def set_models(body: ModelsUpdate, request: Request) -> dict:
    _require_admin(request)
    from mira.dashboard.models_config import API_STYLE_VALUES, THINKING_MODE_VALUES

    if body.indexing_model is None or body.review_model is None:
        raise HTTPException(status_code=400, detail="indexing_model and review_model are required.")
    if body.review_thinking_mode not in THINKING_MODE_VALUES:
        raise HTTPException(
            status_code=400,
            detail=f"{body.review_thinking_mode!r} is not a valid thinking mode.",
        )
    if body.api_style not in API_STYLE_VALUES:
        raise HTTPException(
            status_code=400,
            detail=f"{body.api_style!r} is not a valid API style.",
        )
    # Backups are checked before anything is written, so a refused list
    # leaves every other setting as it was.
    fallbacks_value: str | None = None
    fallback_keys_value = ""
    fallbacks_rev: str | None = None
    new_rev = uuid.uuid4().hex
    if "fallbacks" in body.model_fields_set:
        from mira.dashboard.models_config import FALLBACK_KEYS_SETTING, FALLBACK_REV_SETTING

        snap = _api._app_db.get_settings_many(
            ["fallback_models", FALLBACK_KEYS_SETTING, FALLBACK_REV_SETTING]
        )
        fallbacks_rev = body.fallbacks_rev or snap[FALLBACK_REV_SETTING] or "0"
        fallbacks_value, fallback_keys_value = _checked_fallbacks(
            body.fallbacks, snap[FALLBACK_KEYS_SETTING], snap["fallback_models"]
        )
    # "" clears the override so mira.yaml is authoritative again. Any other id
    # is stored as-is — the dashboard accepts the same free-form model ids as
    # mira.yaml (the dropdown still guides toward registry models), and the
    # registry falls back gracefully for pricing/limits of unknown ids.
    # Written in one statement: a failure leaves every setting as it was.
    settings: dict[str, str] = {
        "indexing_model": body.indexing_model.strip(),
        "review_model": body.review_model.strip(),
        "security_model": body.security_model.strip(),
    }
    # Older clients omit this field; null explicitly clears the override.
    if "indexing_temperature" in body.model_fields_set:
        settings["indexing_temperature"] = (
            "" if body.indexing_temperature is None else json.dumps(body.indexing_temperature)
        )
    # Stored as chosen, "off" included: the form shows the resolved mode, so
    # whatever comes back is the admin's decision and must win over the
    # config default ("medium"). "" (not None — the column is NOT NULL) clears
    # the override so the config fallback chain applies again.
    settings["review_thinking_mode"] = body.review_thinking_mode or ""
    if fallbacks_value is not None:
        settings["fallback_models"] = fallbacks_value
        settings[FALLBACK_KEYS_SETTING] = fallback_keys_value
    # Clear "chat" (default) to "" so a stored value never shadows mira.yaml config overrides.
    settings["api_style"] = body.api_style if body.api_style != "chat" else ""
    if fallbacks_rev is None:
        _api._app_db.set_settings(settings)
    elif not _api._app_db.set_settings_if(FALLBACK_REV_SETTING, fallbacks_rev, new_rev, settings):
        raise HTTPException(
            status_code=409,
            detail=(
                "Someone else changed the backup models. Reload the page "
                "and make your change again."
            ),
        )

    _api._app_db.mark_setup_complete()
    if fallbacks_rev is None:
        return {"ok": True}
    # The revision this save committed: the page's next save names it.
    return {"ok": True, "fallbacks_rev": new_rev}


@router.get("/api/admin/webhooks")
def list_webhooks(request: Request) -> dict:
    _require_admin(request)
    from mira.outbound_webhooks import AVAILABLE_EVENTS

    webhooks = [_webhook_public(w) for w in _api._app_db.get_webhooks()]
    return {"webhooks": webhooks, "available_events": AVAILABLE_EVENTS}


@router.get("/api/admin/webhooks/{webhook_id}")
def get_webhook(webhook_id: str, request: Request) -> dict:
    """Full webhook incl. the unmasked URL — for the edit form (admin only).

    The list endpoint masks URLs to avoid leaking secrets at a glance, but
    editing a webhook needs the real value populated in the form.
    """
    _require_admin(request)
    from mira.outbound_webhooks import detect_format

    w = next((x for x in _api._app_db.get_webhooks() if x.get("id") == webhook_id), None)
    if w is None:
        raise HTTPException(status_code=404, detail="Webhook not found")
    return {
        "id": w.get("id", ""),
        "name": w.get("name", ""),
        "url": w.get("url", ""),
        "events": w.get("events", []),
        "enabled": w.get("enabled", True),
        "format": detect_format(w.get("url", "")),
    }


@router.post("/api/admin/webhooks")
def create_webhook(body: WebhookCreate, request: Request) -> dict:
    _require_admin(request)
    import uuid

    from pydantic import ValidationError

    from mira.outbound_webhooks import WebhookConfig

    try:
        cfg = WebhookConfig(
            id=uuid.uuid4().hex,
            name=body.name,
            url=body.url,
            events=body.events,
            enabled=body.enabled,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc.errors()[0].get("msg"))) from exc

    webhooks = _api._app_db.get_webhooks()
    webhooks.append(cfg.model_dump())
    _api._app_db.set_webhooks(webhooks)
    return _webhook_public(cfg.model_dump())


@router.put("/api/admin/webhooks/{webhook_id}")
def update_webhook(webhook_id: str, body: WebhookUpdate, request: Request) -> dict:
    _require_admin(request)
    from pydantic import ValidationError

    from mira.outbound_webhooks import WebhookConfig

    webhooks = _api._app_db.get_webhooks()
    existing = next((w for w in webhooks if w.get("id") == webhook_id), None)
    if existing is None:
        raise HTTPException(status_code=404, detail="Webhook not found")

    merged = dict(existing)
    if body.name is not None:
        merged["name"] = body.name
    if body.url:  # blank → keep stored URL
        merged["url"] = body.url
    if body.events is not None:
        merged["events"] = body.events
    if body.enabled is not None:
        merged["enabled"] = body.enabled

    try:
        cfg = WebhookConfig(**merged)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc.errors()[0].get("msg"))) from exc

    webhooks = [cfg.model_dump() if w.get("id") == webhook_id else w for w in webhooks]
    _api._app_db.set_webhooks(webhooks)
    return _webhook_public(cfg.model_dump())


@router.delete("/api/admin/webhooks/{webhook_id}")
def delete_webhook(webhook_id: str, request: Request) -> dict:
    _require_admin(request)
    webhooks = _api._app_db.get_webhooks()
    remaining = [w for w in webhooks if w.get("id") != webhook_id]
    if len(remaining) == len(webhooks):
        raise HTTPException(status_code=404, detail="Webhook not found")
    _api._app_db.set_webhooks(remaining)
    return {"ok": True}


@router.post("/api/admin/webhooks/{webhook_id}/test")
async def test_webhook(webhook_id: str, request: Request) -> dict:
    _require_admin(request)
    from mira.outbound_webhooks import REVIEW_COMPLETED, deliver_one, sample_data

    webhook = next((w for w in _api._app_db.get_webhooks() if w.get("id") == webhook_id), None)
    if webhook is None:
        raise HTTPException(status_code=404, detail="Webhook not found")

    ok, detail = await deliver_one(webhook, REVIEW_COMPLETED, sample_data(REVIEW_COMPLETED))
    return {"ok": ok, "detail": detail}


@router.get("/api/uninstalls/pending", response_model=list[PendingUninstallModel])
def list_pending_uninstalls() -> list[PendingUninstallModel]:
    return [
        PendingUninstallModel(installation_id=iid, owner=owner)
        for iid, owner in _api._app_db.list_pending_uninstalls()
    ]


@router.post("/api/uninstalls/{installation_id}/keep")
def keep_uninstall_data(installation_id: int, request: Request) -> dict:
    """User chose to keep data after uninstall — just dismiss the popup."""
    _require_admin(request)
    _api._app_db.remove_pending_uninstall(installation_id)
    return {"ok": True}


@router.post("/api/uninstalls/{installation_id}/delete")
def delete_uninstall_data(installation_id: int, request: Request) -> dict:
    """User chose to delete all data for this installation."""
    _require_admin(request)
    removed = _api._app_db.delete_repos_by_installation(installation_id)
    _api._app_db.remove_pending_uninstall(installation_id)
    return {"ok": True, "removed": removed}


@router.get("/api/setup/status")
async def get_setup_status() -> dict:
    """Check if initial setup has been completed. Auto-syncs repos from GitHub if none registered."""
    repo_count = len(_api._app_db.list_repos())

    # If no repos registered, try to sync from GitHub App
    if repo_count == 0:
        try:
            app_id = os.environ.get("MIRA_GITHUB_APP_ID", "")
            private_key = os.environ.get("MIRA_GITHUB_PRIVATE_KEY", "")
            if app_id and private_key:
                import asyncio as _asyncio

                from mira.platforms.github.auth import GitHubAppAuth
                from mira.platforms.github.webhook import _count_files_for_repos

                auth = GitHubAppAuth(app_id=app_id, private_key=private_key)
                installations = await auth.list_installations()
                for inst in installations:
                    inst_id = int(str(inst.get("id", "0")))
                    if not inst_id:
                        continue
                    repos_list = await auth.list_installation_repos(inst_id)
                    for r in repos_list:
                        full_name = str(r.get("full_name", ""))
                        if "/" in full_name:
                            owner, repo = full_name.split("/", 1)
                            _api._app_db.register_repo(owner, repo, inst_id)
                            _api._app_db.set_repo_visibility(
                                owner, repo, bool(r.get("private", False))
                            )
                            repo_count += 1
                    # Count files in background
                    _asyncio.create_task(_count_files_for_repos(auth, inst_id, repos_list))
                logger.info("Synced %d repos from GitHub App", repo_count)
        except Exception as exc:
            logger.warning("Failed to sync repos from GitHub: %s", exc)

    return {"setup_complete": _api._app_db.setup_complete, "repo_count": repo_count}


@router.post("/api/setup/complete")
async def complete_setup(body: SetupRequest, request: Request) -> dict:
    """Save setup choices and start indexing selected repos."""
    _require_admin(request)
    enabled_count = 0
    for r in body.repos:
        owner, repo = r["owner"], r["repo"]
        platform = r.get("platform", "github")
        enabled = r.get("enabled", True)
        mode = body.index_mode if enabled else "none"
        _api._app_db.set_repo_index_mode(owner, repo, mode, platform=platform)
        if enabled:
            _api._app_db.set_repo_status(owner, repo, "indexing", platform=platform)
            enabled_count += 1

    _api._app_db.mark_setup_complete()

    # Only fire the background indexer if this request actually enabled repos.
    # Otherwise (Skip for now / all-disabled), don't start anything — the
    # indexer reads ALL repos from the DB and would race with sibling requests
    # that haven't yet set their repos to mode='none'.
    if enabled_count > 0:
        import asyncio

        asyncio.create_task(_run_initial_indexing(body.index_mode))

    return {"status": "indexing" if enabled_count else "skipped", "repos": enabled_count}
