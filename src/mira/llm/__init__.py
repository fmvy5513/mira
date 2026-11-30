"""LLM provider package — factory entry point."""

from __future__ import annotations

from mira.config import LLMConfig
from mira.llm.base import LLMProviderProtocol


def create_llm(config: LLMConfig) -> LLMProviderProtocol:
    """Create the appropriate LLM provider based on config.provider.

    With ``llm.fallbacks`` set, the provider is wrapped in a chain that tries
    each backup endpoint in order when the primary fails.
    Returns an instance satisfying LLMProviderProtocol.
    """
    primary = _create_single(config)
    if not config.fallbacks:
        return primary
    from mira.llm.fallback_chain import FallbackChainProvider, create_backup

    return FallbackChainProvider(primary, [(b, create_backup(config, b)) for b in config.fallbacks])


def _create_single(config: LLMConfig) -> LLMProviderProtocol:
    if config.provider == "bedrock":
        from mira.llm.bedrock import BedrockProvider

        return BedrockProvider(config)

    if config.provider in {"codex-cli", "codex_cli", "codex"}:
        from mira.llm.codex_cli import CodexCLIProvider

        return CodexCLIProvider(config)

    if config.api_style == "responses":
        from mira.llm.responses import ResponsesProvider

        return ResponsesProvider(config)

    # Default: OpenAI-compatible endpoint (OpenRouter, vLLM, Ollama, etc.)
    from mira.llm.provider import LLMProvider

    return LLMProvider(config)
