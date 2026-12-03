"""Scheduled liveness probe for every configured model endpoint.

A real review only finds out an endpoint is dead when it needs it. This sends
one tiny request to the primary and to each backup once a day (configurable),
so a revoked key, an exhausted quota or a gateway that has been returning 500
shows up in the log and in ``GET /api/llm-health`` before a review is lost to
it. It only records (see ``mira.llm.health``); alerting belongs to the caller
that reads the registry.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Callable
from datetime import timedelta

from mira.config import LLMConfig
from mira.exceptions import LLMError
from mira.llm.base import LLMProviderProtocol
from mira.llm.health import (
    endpoint_key,
    failure_summary,
    ok_outcome,
    outcome_from_exception,
    registry,
)

logger = logging.getLogger(__name__)

PROBE_PROMPT = "ping"
# Small, but room for a reasoning model's hidden tokens.
PROBE_MAX_TOKENS = 256
PROBE_TIMEOUT_SECONDS = 30
PROBE_DEADLINE_SECONDS = 45
DEFAULT_INTERVAL_HOURS = 24.0
FIRST_PROBE_DELAY_SECONDS = 60.0
# These providers ignore ``fallback_model``: nothing would ever fail over to it.
_NO_FALLBACK_MODEL_PROVIDERS = {"codex-cli", "codex_cli", "codex"}
INTERVAL_ENV = "MIRA_LLM_HEALTH_PROBE_HOURS"
# An endpoint nobody configures or calls for this long leaves the report.
STALE_AFTER = timedelta(days=7)


def probe_interval_hours() -> float:
    """Hours between probes; 0 (or a bad value of 0 or less) turns them off."""
    raw = os.environ.get(INTERVAL_ENV, "").strip()
    if not raw:
        return DEFAULT_INTERVAL_HOURS
    try:
        return max(0.0, float(raw))
    except ValueError:
        logger.warning("%s is not a number; using %s hours", INTERVAL_ENV, DEFAULT_INTERVAL_HOURS)
        return DEFAULT_INTERVAL_HOURS


def _probe_config(config: LLMConfig) -> LLMConfig:
    return config.model_copy(
        update={
            "max_retries": 1,
            "request_timeout": PROBE_TIMEOUT_SECONDS,
            "reasoning_effort": None,
            "fallback_model": None,
            "fallbacks": [],
        }
    )


async def _ping(provider: LLMProviderProtocol) -> None:
    try:
        await asyncio.wait_for(
            provider.complete(
                [{"role": "user", "content": PROBE_PROMPT}],
                json_mode=False,
                max_tokens=PROBE_MAX_TOKENS,
            ),
            timeout=PROBE_DEADLINE_SECONDS,
        )
    except LLMError as exc:
        # A reply with no text still proves the endpoint answered.
        if exc.code != "empty_response":
            raise


async def probe_all(config: LLMConfig) -> None:
    """Probe the primary and every backup of ``config`` and record each result."""
    from mira.llm import _create_single
    from mira.llm.fallback_chain import build_or_unavailable, create_backup

    base = _probe_config(config)
    targets: list[tuple[str, str, str, str, str | None, Callable[[], LLMProviderProtocol], str]] = [
        (
            endpoint_key("primary", config.api_style, config.model, config.base_url),
            "primary",
            config.model,
            config.api_style,
            config.base_url,
            lambda: build_or_unavailable(base, lambda: _create_single(base)),
            "",
        )
    ]
    if (
        config.fallback_model
        and config.fallback_model != config.model
        and config.provider not in _NO_FALLBACK_MODEL_PROVIDERS
    ):
        # The single legacy fallback_model: same connection, other model. The
        # provider fails over to it by itself, so it needs its own probe.
        legacy = base.model_copy(update={"model": config.fallback_model})
        targets.append(
            (
                endpoint_key("backup", config.api_style, config.fallback_model, config.base_url),
                "backup",
                config.fallback_model,
                config.api_style,
                config.base_url,
                lambda: build_or_unavailable(legacy, lambda: _create_single(legacy)),
                "",
            )
        )
    for b in config.fallbacks:
        targets.append(
            (
                endpoint_key("backup", b.api_style, b.model, b.base_url),
                "backup",
                b.model,
                b.api_style,
                b.base_url,
                lambda b=b: create_backup(base, b),
                b.api_key_env if b.api_key is None else "",
            )
        )
    registry.prune({t[0] for t in targets}, STALE_AFTER)
    for key, role, model, api_style, base_url, build, key_env in targets:
        started = time.monotonic()
        try:
            if key_env and not os.environ.get(key_env):
                raise LLMError("fallback_key_missing", model=model, api_key_env=key_env)
            await _ping(build())
        except Exception as exc:
            outcome = outcome_from_exception(exc, int((time.monotonic() - started) * 1000))
            logger.warning("LLM probe failed: %s %s (%s)", role, model, failure_summary(exc))
        else:
            outcome = ok_outcome(int((time.monotonic() - started) * 1000))
        registry.record(
            "probe",
            key,
            role=role,
            model=model,
            api_style=api_style,
            base_url=base_url,
            outcome=outcome,
        )


async def run_forever(
    resolve_config: Callable[[], LLMConfig],
    *,
    interval_hours: float | None = None,
    first_delay: float = FIRST_PROBE_DELAY_SECONDS,
) -> None:
    """Probe on a schedule. ``resolve_config`` is read each round, so a model
    or backup changed on the dashboard is probed without a restart."""
    hours = probe_interval_hours() if interval_hours is None else interval_hours
    if hours <= 0:
        logger.info("LLM health probe is off (%s=0)", INTERVAL_ENV)
        return
    await asyncio.sleep(first_delay)
    while True:
        try:
            # Config and dashboard-settings reads are synchronous: keep them
            # off the event loop that serves webhooks and /health.
            config = await asyncio.to_thread(resolve_config)
            await probe_all(config)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # The type only: a config error's text can quote the file.
            logger.warning("LLM health probe round failed (%s)", type(exc).__name__)
        await asyncio.sleep(hours * 3600)
