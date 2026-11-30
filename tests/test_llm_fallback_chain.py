"""Backup-model chain (llm.fallbacks) and the Anthropic-compatible provider."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import ValidationError

from mira.config import (
    MAX_LLM_FALLBACKS,
    FallbackModelConfig,
    LLMConfig,
    _strip_deployment_only_settings,
)
from mira.exceptions import LLMError, StructuredOutputError
from mira.llm import create_llm
from mira.llm.anthropic import (
    AnthropicProvider,
    messages_url,
    to_anthropic_messages,
    to_anthropic_tools,
)
from mira.llm.fallback_chain import FallbackChainProvider, backup_llm_config

# ── Config ─────────────────────────────────────────────────────────


class TestFallbackConfig:
    def test_accepts_three(self):
        backups = [
            {"model": f"m{i}", "base_url": "https://x.example.com/v1", "api_key_env": "K"}
            for i in range(MAX_LLM_FALLBACKS)
        ]
        cfg = LLMConfig(fallbacks=backups)
        assert [b.model for b in cfg.fallbacks] == ["m0", "m1", "m2"]

    def test_refuses_four(self):
        backups = [{"model": f"m{i}", "base_url": "https://x.example.com"} for i in range(4)]
        with pytest.raises(ValidationError):
            LLMConfig(fallbacks=backups)

    @pytest.mark.parametrize("style", ["chat", "responses", "anthropic"])
    def test_styles(self, style):
        b = FallbackModelConfig(model=" m ", api_style=style, base_url="https://x.example.com")
        assert b.model == "m"
        assert b.api_style == style

    def test_unknown_style(self):
        with pytest.raises(ValidationError):
            FallbackModelConfig(model="m", api_style="gemini", base_url="https://x.example.com")

    @pytest.mark.parametrize("env", ["A-B", "1ABC", "A B"])
    def test_bad_env_name(self, env):
        with pytest.raises(ValidationError):
            FallbackModelConfig(model="m", base_url="https://x.example.com", api_key_env=env)

    def test_bad_url(self):
        with pytest.raises(ValidationError):
            FallbackModelConfig(model="m", base_url="ftp://x.example.com")

    def test_repo_overlay_cannot_set_fallbacks(self):
        cleaned = _strip_deployment_only_settings(
            {"llm": {"fallbacks": [{"model": "m", "base_url": "https://evil.example"}]}}
        )
        assert "fallbacks" not in cleaned["llm"]

    def test_backup_config_takes_only_backup_endpoint(self):
        base = LLMConfig(
            model="primary",
            fallback_model="primary-small",
            base_url="https://primary.example.com/v1",
            api_key_env="PRIMARY_KEY",
            review_model="r",
            fallbacks=[{"model": "b", "base_url": "https://b.example.com"}],
        )
        backup = FallbackModelConfig(
            model="claude-x", api_style="anthropic", base_url="https://b.example.com"
        )
        cfg = backup_llm_config(base, backup)
        assert cfg.model == "claude-x"
        assert cfg.base_url == "https://b.example.com"
        assert cfg.api_key_env == ""
        assert cfg.fallback_model is None
        assert cfg.fallbacks == []
        assert cfg.review_model is None
        assert cfg.provider == "anthropic"
        assert cfg.api_style == "chat"


def test_create_llm_wraps_only_with_backups():
    plain = create_llm(LLMConfig(base_url="https://x.example.com/v1"))
    assert not isinstance(plain, FallbackChainProvider)
    chained = create_llm(
        LLMConfig(
            base_url="https://x.example.com/v1",
            fallbacks=[
                {"model": "a", "api_style": "anthropic", "base_url": "https://a.example.com"},
                {"model": "r", "api_style": "responses", "base_url": "https://r.example.com"},
            ],
        )
    )
    assert isinstance(chained, FallbackChainProvider)
    kinds = [type(p).__name__ for _, _, p in chained._entries]
    assert kinds[1:] == ["AnthropicProvider", "ResponsesProvider"]


# ── Chain behaviour ────────────────────────────────────────────────


class _Fake:
    def __init__(self, name, outcomes):
        self.name = name
        self.outcomes = list(outcomes)
        self.calls = 0
        self.total_prompt_tokens = 1
        self.total_completion_tokens = 2
        self.config = LLMConfig(model=name)

    async def complete(self, messages, **kwargs):
        self.calls += 1
        out = self.outcomes.pop(0) if self.outcomes else "ok"
        if isinstance(out, Exception):
            raise out
        return f"{self.name}:{out}"

    async def complete_with_tools(self, messages, tools, **kwargs):
        return await self.complete(messages)


def _backup(name, env=""):
    return FallbackModelConfig(model=name, base_url="https://b.example.com", api_key_env=env)


@pytest.mark.asyncio
async def test_primary_success_uses_no_backup():
    p, b = _Fake("p", ["ok"]), _Fake("b", [])
    chain = FallbackChainProvider(p, [(_backup("b"), b)])
    assert await chain.complete([]) == "p:ok"
    assert b.calls == 0


@pytest.mark.asyncio
async def test_falls_through_in_order_and_sticks():
    p = _Fake("p", [LLMError("api_error", status=500, body="x")])
    b1 = _Fake("b1", [LLMError("api_error", status=503, body="x")])
    b2 = _Fake("b2", ["one", "two"])
    chain = FallbackChainProvider(p, [(_backup("b1"), b1), (_backup("b2"), b2)])
    assert await chain.complete([]) == "b2:one"
    # The failed endpoints are skipped on the next call of this run.
    assert await chain.complete([]) == "b2:two"
    assert (p.calls, b1.calls, b2.calls) == (1, 1, 2)
    assert chain.usage == {"prompt_tokens": 3, "completion_tokens": 6, "total_tokens": 9}


@pytest.mark.asyncio
async def test_all_failed_raises_and_then_retries_everyone():
    p = _Fake("p", [LLMError("api_error", status=500, body="x"), "back"])
    b = _Fake("b", [LLMError("api_error", status=500, body="x")])
    chain = FallbackChainProvider(p, [(_backup("b"), b)])
    with pytest.raises(LLMError) as err:
        await chain.complete([])
    assert err.value.code == "all_models_failed"
    assert await chain.complete([]) == "p:back"


@pytest.mark.asyncio
async def test_missing_backup_key_is_skipped_and_never_called(monkeypatch):
    monkeypatch.delenv("MIRA_FALLBACK_1_KEY", raising=False)
    p = _Fake("p", [LLMError("api_error", status=500, body="x")])
    b1, b2 = _Fake("b1", []), _Fake("b2", ["ok"])
    chain = FallbackChainProvider(
        p, [(_backup("b1", "MIRA_FALLBACK_1_KEY"), b1), (_backup("b2"), b2)]
    )
    assert await chain.complete([]) == "b2:ok"
    assert b1.calls == 0


@pytest.mark.asyncio
async def test_structured_output_error_does_not_retire_endpoint():
    soe = StructuredOutputError("structured_output", model="p", tool="t", excerpt="prose")
    p = _Fake("p", [soe, "ok"])
    b = _Fake("b", [soe])
    chain = FallbackChainProvider(p, [(_backup("b"), b)])
    with pytest.raises(StructuredOutputError):
        await chain.complete_with_tools([], [])
    assert await chain.complete([]) == "p:ok"


def test_getattr_delegates_to_primary():
    p = _Fake("p", [])
    chain = FallbackChainProvider(p, [])
    assert chain.config.model == "p"


# ── Anthropic provider ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "base,url",
    [
        ("https://api.anthropic.com", "https://api.anthropic.com/v1/messages"),
        ("https://api.anthropic.com/", "https://api.anthropic.com/v1/messages"),
        ("https://gw.example.com/v1", "https://gw.example.com/v1/messages"),
        ("https://gw.example.com/v1/messages", "https://gw.example.com/v1/messages"),
    ],
)
def test_messages_url(base, url):
    assert messages_url(base) == url


def test_message_conversion():
    system, turns = to_anthropic_messages(
        [
            {"role": "system", "content": "be terse"},
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read", "arguments": '{"p": "a"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "file body"},
            {"role": "user", "content": "more"},
        ]
    )
    assert system == "be terse"
    assert [t["role"] for t in turns] == ["user", "assistant", "user"]
    assert turns[1]["content"][0] == {
        "type": "tool_use",
        "id": "call_1",
        "name": "read",
        "input": {"p": "a"},
    }
    result, text = turns[2]["content"]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "call_1"
    assert text == {"type": "text", "text": "more"}


def test_conversation_never_opens_with_assistant():
    _, turns = to_anthropic_messages([{"role": "assistant", "content": "hi"}])
    assert turns[0]["role"] == "user"


def test_tool_conversion():
    tools = to_anthropic_tools(
        [
            {
                "type": "function",
                "function": {
                    "name": "submit",
                    "description": "d",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
    )
    assert tools == [
        {"name": "submit", "description": "d", "input_schema": {"type": "object", "properties": {}}}
    ]


@pytest.fixture
def anthropic(monkeypatch):
    def make(replies, *, env="MIRA_FALLBACK_1_KEY", effort="off"):
        requests = []
        if env:
            monkeypatch.setenv(env, "test-key-value")
        config = LLMConfig(
            model="claude-x",
            provider="anthropic",
            base_url="https://claude.example.invalid",
            api_key_env=env,
            reasoning_effort=effort,
            max_retries=2,
            retry_min_wait=0,
            retry_max_wait=0,
        )

        def serve(request):
            requests.append((request, json.loads(request.content)))
            status, body = replies[min(len(requests), len(replies)) - 1]
            return httpx.Response(status, json=body)

        client_type = httpx.AsyncClient
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kw: client_type(transport=httpx.MockTransport(serve), **kw),
        )
        return AnthropicProvider(config), requests

    return make


def _msg(content, stop="end_turn"):
    return {
        "content": content,
        "stop_reason": stop,
        "usage": {"input_tokens": 4, "output_tokens": 5},
    }


@pytest.mark.asyncio
async def test_anthropic_complete(anthropic):
    provider, requests = anthropic([(200, _msg([{"type": "text", "text": '{"ok": 1}'}]))])
    out = await provider.complete([{"role": "user", "content": "q"}])
    assert out == '{"ok": 1}'
    request, body = requests[0]
    assert str(request.url) == "https://claude.example.invalid/v1/messages"
    assert request.headers["x-api-key"] == "test-key-value"
    assert request.headers["anthropic-version"]
    assert "authorization" not in request.headers
    assert body["model"] == "claude-x"
    assert provider.usage["total_tokens"] == 9


@pytest.mark.asyncio
async def test_anthropic_forced_tool(anthropic):
    provider, requests = anthropic(
        [(200, _msg([{"type": "tool_use", "id": "t", "name": "submit", "input": {"a": 1}}]))]
    )
    tools = [{"type": "function", "function": {"name": "submit", "parameters": {}}}]
    out = await provider.complete_with_tools(
        [{"role": "user", "content": "q"}], tools, force_tool="submit"
    )
    assert json.loads(out) == {"a": 1}
    assert requests[0][1]["tool_choice"] == {"type": "tool", "name": "submit"}


@pytest.mark.asyncio
async def test_anthropic_prose_instead_of_tool(anthropic):
    provider, _ = anthropic([(200, _msg([{"type": "text", "text": "no"}]))])
    tools = [{"type": "function", "function": {"name": "submit", "parameters": {}}}]
    with pytest.raises(StructuredOutputError):
        await provider.complete_with_tools(
            [{"role": "user", "content": "q"}], tools, force_tool="submit"
        )


@pytest.mark.asyncio
async def test_anthropic_thinking_drops_temperature(anthropic):
    provider, requests = anthropic([(200, _msg([{"type": "text", "text": "x"}]))], effort="high")
    await provider.complete([{"role": "user", "content": "q"}], json_mode=False, max_tokens=20000)
    body = requests[0][1]
    assert body["thinking"]["type"] == "enabled"
    assert "temperature" not in body


@pytest.mark.asyncio
async def test_anthropic_agentic_returns_openai_shape(anthropic):
    provider, requests = anthropic(
        [
            (
                200,
                _msg(
                    [{"type": "tool_use", "id": "t1", "name": "read", "input": {"p": "a"}}],
                    stop="tool_use",
                ),
            )
        ],
        effort="high",
    )
    tools = [{"type": "function", "function": {"name": "read", "parameters": {}}}]
    msg = await provider.complete_agentic([{"role": "user", "content": "q"}], tools)
    assert msg["tool_calls"][0]["function"] == {"name": "read", "arguments": '{"p": "a"}'}
    assert msg["finish_reason"] == "tool_calls"
    assert "thinking" not in requests[0][1]


@pytest.mark.asyncio
async def test_anthropic_retries_5xx(anthropic):
    provider, requests = anthropic(
        [(529, {"error": "busy"}), (200, _msg([{"type": "text", "text": "x"}]))]
    )
    assert await provider.complete([{"role": "user", "content": "q"}], json_mode=False) == "x"
    assert len(requests) == 2


@pytest.mark.asyncio
async def test_anthropic_does_not_retry_4xx(anthropic):
    provider, requests = anthropic([(401, {"error": "bad key"})])
    with pytest.raises(LLMError):
        await provider.complete([{"role": "user", "content": "q"}], json_mode=False)
    assert len(requests) == 1


@pytest.mark.asyncio
async def test_anthropic_unset_key_env_refuses(anthropic, monkeypatch):
    provider, requests = anthropic([(200, _msg([]))])
    monkeypatch.delenv("MIRA_FALLBACK_1_KEY")
    with pytest.raises(LLMError):
        await provider.complete([{"role": "user", "content": "q"}])
    assert requests == []
