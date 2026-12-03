"""Backup-model chain: try the primary endpoint, then each ``llm.fallbacks`` entry.

The primary provider keeps its own retries and its single ``fallback_model``;
this layer starts only when that whole attempt has failed. Each backup is a
complete endpoint of its own (protocol, URL, key env, model), so an outage,
an exhausted quota or a revoked key at the primary gateway does not stop a
review.

An endpoint that failed is skipped for the rest of this provider's life (one
review or one indexing run): retrying a dead gateway on every call would add
its full retry ladder to every step, and keeping one endpoint per run keeps
an agentic transcript from switching protocol back and forth. When every
endpoint has failed, the next call tries them all again.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from mira.config import FallbackModelConfig, LLMConfig
from mira.exceptions import LLMError, StructuredOutputError
from mira.llm.base import LLMProviderProtocol
from mira.llm.health import (
    FailoverLedger,
    failure_summary,
    record_provider_call,
    track_call,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")


def backup_llm_config(base: LLMConfig, backup: FallbackModelConfig) -> LLMConfig:
    """The LLMConfig a backup endpoint runs with.

    Tuning (temperature, budgets, thinking effort, retries, timeouts) is
    inherited from the purpose config; the endpoint fields come from the
    backup entry alone, so nothing of the primary endpoint's (its key env,
    its own fallback model) reaches the backup host.
    """
    return base.model_copy(
        update={
            "model": backup.model,
            "fallback_model": None,
            "fallbacks": [],
            "indexing_model": None,
            "review_model": None,
            "security_model": None,
            "provider": "anthropic" if backup.api_style == "anthropic" else "openai",
            "api_style": "chat" if backup.api_style == "anthropic" else backup.api_style,
            "base_url": backup.base_url,
            "api_key_env": backup.api_key_env,
            # Only the backup's own stored key, never the primary's.
            "api_key": backup.api_key,
            "direct_connect": backup.direct_connect,
        }
    )


def backup_key_missing(backup: FallbackModelConfig) -> bool:
    """True when a backup names a key environment variable that is not set.

    The OpenAI-compatible key lookup falls back to other key variables, which
    must never be sent to a backup host, so such a backup is not used at all.
    Every caller that would contact a backup (the chain, the outage probe)
    asks this first.
    """
    return bool(
        backup.api_key is None and backup.api_key_env and not os.environ.get(backup.api_key_env)
    )


class UnavailableProvider:
    """Stands in for an endpoint whose provider could not be built.

    Every call raises the construction error, so the chain moves on to the
    next endpoint instead of the whole review failing before any is tried.
    """

    supports_json_mode = False
    supports_tool_calling = True
    total_prompt_tokens = 0
    total_completion_tokens = 0

    def __init__(self, config: LLMConfig, error: Exception) -> None:
        self.config = config
        self._error = error

    def count_tokens(self, text: str) -> int:
        return len(text) // 4

    async def _fail(self, *args: Any, **kwargs: Any) -> Any:
        raise self._error

    complete = complete_with_tools = complete_agentic = review = walkthrough = _fail


def build_or_unavailable(
    config: LLMConfig, build: Callable[[], LLMProviderProtocol]
) -> LLMProviderProtocol:
    try:
        return build()
    except Exception as exc:
        logger.warning(
            "LLM endpoint %s could not be set up (%s)", config.model, failure_summary(exc)
        )
        return UnavailableProvider(config, exc)  # type: ignore[return-value]


def create_backup(base: LLMConfig, backup: FallbackModelConfig) -> LLMProviderProtocol:
    config = backup_llm_config(base, backup)
    return build_or_unavailable(config, lambda: _build_backup(config, backup))


def _build_backup(config: LLMConfig, backup: FallbackModelConfig) -> LLMProviderProtocol:
    if backup.api_style == "anthropic":
        from mira.llm.anthropic import AnthropicProvider

        return AnthropicProvider(config)
    if backup.api_style == "responses":
        from mira.llm.responses import ResponsesProvider

        return ResponsesProvider(config)
    from mira.llm.provider import LLMProvider

    return LLMProvider(config)


class FallbackChainProvider:
    """Satisfies ``LLMProviderProtocol`` by delegating down a list of endpoints."""

    def __init__(
        self,
        primary: LLMProviderProtocol,
        backups: list[tuple[FallbackModelConfig, LLMProviderProtocol]],
    ) -> None:
        self.primary = primary
        self._backups = backups
        self._entries: list[tuple[str, FallbackModelConfig | None, LLMProviderProtocol]] = [
            (str(getattr(getattr(primary, "config", None), "model", "primary")), None, primary),
            *[(f"{b.api_style}:{b.model}", b, p) for b, p in backups],
        ]
        self._failed: set[int] = set()
        self.supports_json_mode = getattr(primary, "supports_json_mode", False)
        self.supports_tool_calling = True

    def _note_call(self, index: int, ledger: FailoverLedger, exc: BaseException | None) -> None:
        """File the outcome of one call to endpoint ``index``."""
        _label, backup, provider = self._entries[index]
        if backup is None:
            config = getattr(provider, "config", None)
            record_provider_call(
                role="primary",
                model=str(getattr(config, "model", "primary")),
                api_style=str(getattr(config, "api_style", "") or ""),
                base_url=getattr(config, "base_url", None),
                fallback_model=getattr(config, "fallback_model", None),
                ledger=ledger,
                exc=exc,
            )
        else:
            record_provider_call(
                role="backup",
                model=backup.model,
                api_style=backup.api_style,
                base_url=backup.base_url,
                fallback_model=None,
                ledger=ledger,
                exc=exc,
            )

    # Attributes callers read off a provider (``config`` for the indexer) come
    # from the primary: it is the configured model of record.
    def __getattr__(self, name: str) -> Any:
        return getattr(self.primary, name)

    @property
    def total_prompt_tokens(self) -> int:
        return sum(int(getattr(p, "total_prompt_tokens", 0)) for _, _, p in self._entries)

    @property
    def total_completion_tokens(self) -> int:
        return sum(int(getattr(p, "total_completion_tokens", 0)) for _, _, p in self._entries)

    @property
    def usage(self) -> dict[str, int]:
        prompt, completion = self.total_prompt_tokens, self.total_completion_tokens
        return {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }

    def count_tokens(self, text: str) -> int:
        return self.primary.count_tokens(text)

    def _order(self) -> list[int]:
        live = [i for i in range(len(self._entries)) if i not in self._failed]
        if not live:
            self._failed.clear()
            live = list(range(len(self._entries)))
        return live

    async def _run(self, call: Callable[[LLMProviderProtocol], Awaitable[T]]) -> T:
        order = self._order()
        last: Exception | None = None
        structured: StructuredOutputError | None = None
        for position, index in enumerate(order):
            label, backup, provider = self._entries[index]
            ledger = FailoverLedger()
            try:
                if backup is not None and backup_key_missing(backup):
                    # Checked here rather than left to the provider (see
                    # ``backup_key_missing``).
                    raise LLMError(
                        "fallback_key_missing", model=backup.model, api_key_env=backup.api_key_env
                    )
                with track_call() as ledger:
                    result = await call(provider)
                    self._note_call(index, ledger, None)
                    return result
            except Exception as exc:
                # A content-policy refusal is the answer to this request: a
                # backup must not answer what the primary's policy denied,
                # and the endpoint stays usable for the next call.
                if getattr(exc, "code", None) == "completion_blocked":
                    # Recorded as it happened (a refusal), without failover.
                    self._note_call(index, ledger, exc)
                    raise
                last = exc
                self._note_call(index, ledger, exc)
                # Prose instead of a tool call is about this request, not an
                # outage: the endpoint stays usable for the next call.
                if isinstance(exc, StructuredOutputError):
                    structured = structured or exc
                else:
                    self._failed.add(index)
                if position + 1 < len(order):
                    logger.warning(
                        "LLM endpoint %s failed (%s); trying backup %s",
                        label,
                        failure_summary(exc),
                        self._entries[order[position + 1]][0],
                    )
                elif not isinstance(exc, StructuredOutputError):
                    logger.warning(
                        "LLM endpoint %s failed (%s); no endpoint left to try",
                        label,
                        failure_summary(exc),
                    )
        assert last is not None
        # A model that answered in prose says more than a later backup that
        # was down or had no key: the caller can retry with a correction.
        if structured is not None:
            raise structured
        raise LLMError(
            "all_models_failed",
            primary_model=self._entries[0][0],
            count=len(self._backups),
            error=failure_summary(last),
        ) from last

    async def complete(
        self,
        messages: list[dict[str, str]],
        json_mode: bool = True,
        temperature: float | None = None,
        max_tokens: int | None = None,
        *,
        omit_temperature: bool = False,
    ) -> str:
        return await self._run(
            lambda p: p.complete(
                messages,
                json_mode=json_mode,
                temperature=temperature,
                max_tokens=max_tokens,
                omit_temperature=omit_temperature,
            )
        )

    async def complete_with_tools(
        self,
        messages: list[dict[str, str]],
        tools: list[dict],
        temperature: float | None = None,
        force_tool: str | None = None,
    ) -> str:
        return await self._run(
            lambda p: p.complete_with_tools(
                messages, tools, temperature=temperature, force_tool=force_tool
            )
        )

    async def complete_agentic(
        self,
        messages: list,
        tools: list[dict],
        temperature: float | None = None,
    ) -> dict:
        return await self._run(
            lambda p: p.complete_agentic(messages, tools, temperature=temperature)
        )

    async def review(self, messages: list[dict[str, str]], temperature: float | None = None) -> str:
        from mira.llm.tool_schemas import SUBMIT_REVIEW_TOOL

        return await self.complete_with_tools(
            messages, tools=[SUBMIT_REVIEW_TOOL], temperature=temperature
        )

    async def walkthrough(self, messages: list[dict[str, str]]) -> str:
        from mira.llm.tool_schemas import SUBMIT_WALKTHROUGH_TOOL

        return await self.complete_with_tools(messages, tools=[SUBMIT_WALKTHROUGH_TOOL])
