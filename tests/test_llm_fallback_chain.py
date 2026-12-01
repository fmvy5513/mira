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


@pytest.mark.asyncio
async def test_content_refusal_does_not_retire_endpoint():
    blocked = LLMError("completion_blocked", protocol="chat")
    p = _Fake("p", [blocked, "ok"])
    b = _Fake("b", ["b-ok"])
    chain = FallbackChainProvider(p, [(_backup("b"), b)])
    with pytest.raises(LLMError):
        await chain.complete([])
    assert b.calls == 0
    assert await chain.complete([]) == "p:ok"


@pytest.mark.asyncio
async def test_structured_error_kept_when_later_backup_has_no_key(monkeypatch):
    monkeypatch.delenv("MIRA_FALLBACK_1_KEY", raising=False)
    soe = StructuredOutputError("structured_output", model="p", tool="t", excerpt="prose")
    p = _Fake("p", [soe])
    chain = FallbackChainProvider(p, [(_backup("b", "MIRA_FALLBACK_1_KEY"), _Fake("b", []))])
    with pytest.raises(StructuredOutputError):
        await chain.complete_with_tools([], [])


@pytest.mark.asyncio
async def test_failover_log_carries_no_error_body(caplog):
    import logging

    p = _Fake("p", [LLMError("api_error", status=500, body="SECRET-DIFF-LINE")])
    chain = FallbackChainProvider(p, [(_backup("b"), _Fake("b", ["ok"]))])
    with caplog.at_level(logging.WARNING):
        assert await chain.complete([]) == "b:ok"
    assert "SECRET-DIFF-LINE" not in caplog.text
    assert "LLMError(api_error)" in caplog.text


@pytest.mark.asyncio
async def test_primary_that_cannot_be_built_still_tries_backups(monkeypatch):
    import mira.llm as llm_pkg
    from mira.llm.fallback_chain import UnavailableProvider

    def broken(config):
        raise RuntimeError("boto3 missing")

    monkeypatch.setattr(llm_pkg, "_create_single", broken)
    chain = create_llm(
        LLMConfig(model="p", fallbacks=[{"model": "b", "base_url": "https://b.example.com"}])
    )
    assert isinstance(chain.primary, UnavailableProvider)
    backup = _Fake("b", ["ok"])
    chain._entries[1] = (chain._entries[1][0], chain._entries[1][1], backup)
    assert await chain.complete([]) == "b:ok"
    with pytest.raises(RuntimeError):
        create_llm(LLMConfig(model="p"))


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


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ['{"ok": 1}', 'Sure:\n```json\n{"ok": 1}\n```'])
async def test_anthropic_json_mode_accepts_json(anthropic, text):
    provider, _ = anthropic([(200, _msg([{"type": "text", "text": text}]))])
    # The validated body is returned, fences and preamble removed.
    assert await provider.complete([{"role": "user", "content": "q"}]) == '{"ok": 1}'


@pytest.mark.asyncio
async def test_anthropic_json_mode_keeps_repairable_summary(anthropic):
    # A lone backslash (PHP namespace) is repaired by the indexer: not a failure.
    text = '{"files": [{"path": "a.php", "summary": "uses App' + chr(92) + 'Models"}]}'
    provider, _ = anthropic([(200, _msg([{"type": "text", "text": text}]))])
    reply = await provider.complete([{"role": "user", "content": "q"}])
    # Returned repaired, so a strict reader (directory summaries) accepts it.
    import json

    assert json.loads(reply)["files"][0]["summary"] == "uses App" + chr(92) + "Models"


@pytest.mark.asyncio
@pytest.mark.parametrize("fenced", [False, True])
async def test_anthropic_json_mode_keeps_strict_json_untouched(anthropic, fenced):
    body = '{"existing_code": "<think>x</think>"}'
    text = f"Result:\n```json\n{body}\n```" if fenced else body
    provider, _ = anthropic([(200, _msg([{"type": "text", "text": text}]))])
    assert await provider.complete([{"role": "user", "content": "q"}]) == body


@pytest.mark.asyncio
@pytest.mark.parametrize("fenced", [False, True])
async def test_anthropic_json_mode_keeps_literal_tags_after_leading_reasoning(anthropic, fenced):
    import json

    body = '{"files": [{"path": "parser.py", "summary": "Parses <think>x</think> blocks."}]}'
    if fenced:
        body = "```json" + chr(10) + body + chr(10) + "```"
    provider, _ = anthropic([(200, _msg([{"type": "text", "text": "<think>plan</think>" + body}]))])
    out = await provider.complete([{"role": "user", "content": "q"}])
    assert json.loads(out)["files"][0]["summary"] == "Parses <think>x</think> blocks."


@pytest.mark.asyncio
async def test_anthropic_json_mode_ignores_a_fenced_draft_in_reasoning(anthropic):
    import json

    nl = chr(10)
    draft = "<think>Draft:" + nl + "```json" + nl + '{"files": []}' + nl + "```</think>"
    final = '{"files": [{"path": "a.py", "summary": "Final."}]}'
    provider, _ = anthropic([(200, _msg([{"type": "text", "text": draft + final}]))])
    out = json.loads(await provider.complete([{"role": "user", "content": "q"}]))
    assert out["files"][0]["summary"] == "Final."


@pytest.mark.asyncio
async def test_anthropic_json_mode_repair_keeps_literal_tags(anthropic):
    import json

    bs = chr(92)
    body = (
        '{"files": [{"path": "parser.py", "summary": "Parses <think>x</think> blocks."}, '
        '{"path": "m.php", "summary": "Uses ' + bs + "App" + bs + 'Models."}]}'
    )
    provider, _ = anthropic([(200, _msg([{"type": "text", "text": "<think>plan</think>" + body}]))])
    files = json.loads(await provider.complete([{"role": "user", "content": "q"}]))["files"]
    assert files[0]["summary"] == "Parses <think>x</think> blocks."
    assert files[1]["summary"] == "Uses " + bs + "App" + bs + "Models."


@pytest.mark.asyncio
async def test_anthropic_json_mode_refuses_a_draft_in_unfinished_reasoning(anthropic):
    from mira.exceptions import LLMError

    nl = chr(10)
    text = (
        "<think>Draft:" + nl + "```json" + nl + '{"files": []}' + nl + "```" + nl + "still thinking"
    )
    provider, _ = anthropic([(200, _msg([{"type": "text", "text": text}]))])
    with pytest.raises(LLMError):
        await provider.complete([{"role": "user", "content": "q"}])


def test_indexer_repairs_a_prose_prefixed_fence_and_keeps_literal_tags():
    from mira.index.indexer import _parse_summarize_response

    bs = chr(92)
    nl = chr(10)
    body = (
        '{"files": [{"path": "parser.py", "summary": "Parses <think>x</think> blocks."}, '
        '{"path": "m.php", "summary": "Uses ' + bs + "App" + bs + 'Models."}]}'
    )
    for raw in ("Sure:" + nl + "```json" + nl + body + nl + "```", "```json" + nl + body):
        files = _parse_summarize_response(raw)
        assert files[0]["summary"] == "Parses <think>x</think> blocks."
        assert files[1]["summary"] == "Uses " + bs + "App" + bs + "Models."


def test_fenced_json_keeps_literal_backticks_in_strings():
    import json

    from mira.index.indexer import _parse_summarize_response
    from mira.llm.utils import strip_code_fences

    nl = chr(10)
    summary = "Parses ```python blocks``` in Markdown."
    body = json.dumps({"files": [{"path": "md.py", "summary": summary}]})
    for raw in (
        "```json" + nl + body + nl + "```",
        "Sure:" + nl + "```json" + nl + body + nl + "```",
        "```json " + body + nl + "```",
    ):
        assert json.loads(strip_code_fences(raw))["files"][0]["summary"] == summary
        assert _parse_summarize_response(raw)[0]["summary"] == summary
    assert strip_code_fences('```json {"a": 1}```') == '{"a": 1}'
    # A one-line block stops at its own close, not the next block's.
    assert (
        strip_code_fences('```json {"a": 1}```' + nl + "```python" + nl + "x = 1" + nl + "```")
        == '{"a": 1}'
    )
    # A missing closing fence leaves the indexer's own recovery to run.
    assert _parse_summarize_response("```json" + nl + body)[0]["summary"] == summary


def test_fenced_json_repair_cases_stay_inside_the_fence():
    from mira.index.indexer import _parse_summarize_response
    from mira.llm.utils import strip_code_fences

    bs = chr(92)
    nl = chr(10)
    # Repairable (lone backslash) JSON in a one-line fence is still unfenced.
    body = '{"files": [{"path": "m.php", "summary": "Uses ' + bs + 'App."}]}'
    assert strip_code_fences("```json " + body + "```") == body
    assert (
        _parse_summarize_response("```json " + body + "```")[0]["summary"] == "Uses " + bs + "App."
    )
    # A JSON line after the closing fence is never taken for the block.
    later = "```json" + nl + "not json" + nl + "```" + nl + '{"files": []}'
    assert strip_code_fences(later) == "not json"
    # A one-line repairable reply does not absorb a later fenced example.
    nxt = "```json " + body + "```" + nl + "Example:" + nl + "```python" + nl + "x = 1" + nl + "```"
    assert strip_code_fences(nxt) == body
    assert _parse_summarize_response(nxt)[0]["summary"] == "Uses " + bs + "App."
    # Backticks inside a string on the opening line do not close a
    # repairable multi-line block.
    multi = (
        '```json {"files": [{"path": "m.php", "summary": "Uses ```x``` and '
        + bs
        + 'App.",'
        + nl
        + '"extra": 1}]}'
        + nl
        + "```"
    )
    files = _parse_summarize_response(multi)
    assert files[0]["summary"] == "Uses ```x``` and " + bs + "App."
    # Prose with a quote after the closing fence does not reopen the block.
    quoted = "```json " + body + '``` Note: "summary" is short.'
    assert strip_code_fences(quoted) == body
    assert _parse_summarize_response(quoted)[0]["summary"] == "Uses " + bs + "App."
    # Deep nesting does not crash the fence scan.
    deep = "```json" + nl + "[" * 100000 + nl + "```"
    assert strip_code_fences(deep) == "[" * 100000


def test_fence_marker_in_a_string_and_unicode_repair():
    import json

    from mira.index.indexer import _parse_summarize_response
    from mira.llm.utils import strip_code_fences

    bs = chr(92)
    nl = chr(10)
    body = json.dumps(
        {"files": [{"path": "a.md", "summary": "Open a block with ```json then close."}]}
    )
    text = "```" + nl + body + nl + "```"
    assert strip_code_fences(text) == body
    # Prose before the bare fence does not let the quoted marker win.
    assert strip_code_fences("Here is the result:" + nl + text) == body
    # A JSON-like Python example does not hide the later tagged result.
    real = '{"files": [{"path": "b.py", "summary": "Real."}]}'
    draft = (
        "```python" + nl + '{"files": []}' + nl + "```" + nl + "```json" + nl + real + nl + "```"
    )
    assert strip_code_fences(draft) == real
    untagged = "```" + nl + '{"files": []}' + nl + "```" + nl + "```json" + nl + real + nl + "```"
    assert strip_code_fences(untagged) == real
    assert _parse_summarize_response(text)[0]["summary"].startswith("Open a block")
    path = (
        '{"files": [{"path": "w.py", "summary": "Reads C:'
        + bs
        + "users"
        + bs
        + "alice and "
        + bs
        + 'u0041."}]}'
    )
    files = _parse_summarize_response(path)
    assert files[0]["summary"] == "Reads C:" + bs + "users" + bs + "alice and A."


def test_deeply_nested_replies_fail_as_bad_json():
    import pytest as _pytest

    from mira.index.indexer import _load_reply_json, _parse_summarize_response
    from mira.llm.utils import strict_json_payload

    deep = "[" * 100000 + "]" * 100000
    assert strict_json_payload(deep) is None
    assert _parse_summarize_response(deep) == []
    with _pytest.raises(ValueError):
        _load_reply_json(deep)


def test_strip_code_fences_is_linear_on_unclosed_fences():
    import time

    from mira.llm.utils import strict_json_payload, strip_code_fences

    text = "```json" + " " * 50000 + "x"
    started = time.perf_counter()
    assert strip_code_fences(text) == text
    assert strict_json_payload(text) is None
    assert time.perf_counter() - started < 1


@pytest.mark.asyncio
async def test_anthropic_json_mode_reads_past_an_inline_marker_in_a_preamble(anthropic):
    import json

    nl = chr(10)
    text = (
        "```json"
        + nl
        + "Here is the result; no ```python blocks were needed."
        + nl
        + '{"files": []}'
        + nl
        + "```"
    )
    provider, _ = anthropic([(200, _msg([{"type": "text", "text": text}]))])
    assert json.loads(await provider.complete([{"role": "user", "content": "q"}])) == {"files": []}


@pytest.mark.asyncio
@pytest.mark.parametrize("opening", ["```json", "```"])
async def test_anthropic_json_mode_skips_an_inline_example_in_a_preamble(anthropic, opening):
    import json

    nl = chr(10)
    real = '{"files": [{"path": "a.py", "summary": "Real."}]}'
    text = (
        opening
        + nl
        + 'The empty result would be ```{"files": []}```, but here are the files:'
        + nl
        + real
        + nl
        + "```"
    )
    provider, _ = anthropic([(200, _msg([{"type": "text", "text": text}]))])
    out = json.loads(await provider.complete([{"role": "user", "content": "q"}]))
    assert out["files"][0]["summary"] == "Real."


def test_strict_json_rejects_nan_and_infinity():
    from mira.index.indexer import _parse_summarize_response
    from mira.llm.anthropic import _usable_json
    from mira.llm.utils import strict_json_payload, strip_code_fences

    nl = chr(10)
    for constant in ("NaN", "Infinity", "-Infinity"):
        body = '{"files": [{"path": "a.py", "score": ' + constant + "}]}"
        assert strict_json_payload(body) is None
        assert _usable_json(body) is None
        assert _parse_summarize_response(body) == []
        fenced = "```json" + nl + body + nl + "```"
        assert strict_json_payload(fenced) is None
        assert strip_code_fences(fenced) == body


def test_many_malformed_blocks_parse_in_linear_time():
    import time

    from mira.llm.utils import strip_code_fences

    nl = chr(10)
    block = "```json" + nl + "not json at all" + nl + "still not```" + nl
    text = block * 4000
    started = time.perf_counter()
    strip_code_fences(text)
    assert time.perf_counter() - started < 1


def test_a_later_block_never_replaces_a_one_line_block():
    from mira.llm.utils import strip_code_fences

    bs = chr(92)
    nl = chr(10)
    answer = '{"files": [{"path": "m.php", "summary": "Uses ' + bs + 'App."}]}'
    example = '{"files": [{"path": "example.py", "summary": "Example."}]}'
    text = "```json " + answer + "```" + nl + "Example:" + nl + "```" + nl + example + nl + "```"
    assert strip_code_fences(text) == answer


def test_fence_cases_that_must_not_cut_the_answer():
    import json

    from mira.llm.utils import strict_json_payload, strip_code_fences

    nl = chr(10)
    for value in ("true", "1", "null", '"a```b"'):
        assert strip_code_fences("```json " + value + "```") == value
        assert json.loads(strict_json_payload("```json " + value + "```")) == json.loads(value)
    real = '{"files": []}'
    labelled = "```json" + nl + "See [example] ```python marker." + nl + real + nl + "```"
    assert strip_code_fences(labelled) == real
    # A fence attached to the last brace of multi-line JSON closes the block.
    assert (
        strip_code_fences("```json" + nl + "{" + nl + '"a": 1' + nl + "}```")
        == "{" + nl + '"a": 1' + nl + "}"
    )


@pytest.mark.asyncio
async def test_anthropic_json_mode_returns_the_validated_body(anthropic):
    import json

    text = 'Here it is, with {placeholder} in prose.\n```json\n{"files": []}\n```'
    provider, _ = anthropic([(200, _msg([{"type": "text", "text": text}]))])
    assert json.loads(await provider.complete([{"role": "user", "content": "q"}])) == {"files": []}


@pytest.mark.asyncio
async def test_anthropic_json_mode_refuses_prose(anthropic):
    provider, _ = anthropic([(200, _msg([{"type": "text", "text": "I cannot do that."}]))])
    with pytest.raises(LLMError) as err:
        await provider.complete([{"role": "user", "content": "q"}])
    assert err.value.code == "empty_response"


class TestEndpointUrl:
    @pytest.mark.parametrize("url", ["http://[2606:4700::1]:8080"])
    def test_public_ipv6_needs_https(self, url):
        with pytest.raises(ValidationError):
            FallbackModelConfig(model="m", base_url=url)

    def test_local_ipv6_http_ok(self):
        assert FallbackModelConfig(model="m", base_url="http://[::1]:8000").base_url

    @pytest.mark.parametrize("host", ["3232235777", "0x7f000001"])
    def test_dotless_numeric_host_needs_https(self, host):
        with pytest.raises(ValidationError):
            FallbackModelConfig(model="m", base_url=f"http://{host}:8000")

    @pytest.mark.parametrize("suffix", ["?api_key=topsecret", "#topsecret"])
    def test_query_and_fragment_refused_without_echo(self, suffix):
        with pytest.raises(ValidationError) as err:
            FallbackModelConfig(model="m", base_url=f"https://x.example.com/v1{suffix}")
        assert "topsecret" not in str(err.value)

    def test_load_config_error_hides_bad_key_variable(self, tmp_path):
        from mira.config import load_config
        from mira.exceptions import ConfigError

        path = tmp_path / "mira.yaml"
        path.write_text(
            "llm:\n  fallbacks:\n    - model: m\n      base_url: https://x.example.com\n"
            "      api_key_env: sk-live-AbC.123\n",
            encoding="utf-8",
        )
        with pytest.raises(ConfigError) as err:
            load_config(path, trust_execution_settings=True, use_dashboard=False)
        assert "sk-live" not in str(err.value)
        assert "api_key_env" in str(err.value)

    @pytest.mark.parametrize("key", ["base_url", "api_key_env"])
    def test_untrusted_endpoint_fails_closed_without_deployment(self, tmp_path, monkeypatch, key):
        import mira.config as mira_config
        from mira.config import load_config
        from mira.exceptions import ConfigError

        monkeypatch.setattr(mira_config, "_global_defaults", {})
        value = "http://llm-gateway:4000/v1" if key == "base_url" else "GW_KEY"
        path = tmp_path / "mira.yaml"
        path.write_text(f"llm:\n  {key}: {value}\n", encoding="utf-8")
        with pytest.raises(ConfigError) as err:
            load_config(path, use_dashboard=False)
        assert "--trust-execution-settings" in str(err.value)
        assert "--config <that file>" in str(err.value)
        assert value not in str(err.value)
        # Trusted, the same file loads.
        assert (
            getattr(load_config(path, trust_execution_settings=True, use_dashboard=False).llm, key)
            == value
        )
        # A deployment that names only a model chose no destination: refused.
        monkeypatch.setattr(mira_config, "_global_defaults", {"llm": {"model": "m"}})
        with pytest.raises(ConfigError):
            load_config(path, use_dashboard=False)
        # A deployment endpoint wins and the repository's is dropped.
        monkeypatch.setattr(
            mira_config, "_global_defaults", {"llm": {"base_url": "https://gw.example.com/v1"}}
        )
        assert load_config(path, use_dashboard=False).llm.base_url == "https://gw.example.com/v1"

    @pytest.mark.parametrize("provider", ["bedrock", "codex"])
    def test_self_routed_deployment_provider_is_a_destination(
        self, tmp_path, monkeypatch, provider
    ):
        import mira.config as mira_config
        from mira.config import load_config
        from mira.exceptions import ConfigError

        path = tmp_path / "mira.yaml"
        path.write_text("llm:\n  base_url: http://llm-gateway:4000/v1\n", encoding="utf-8")
        for not_routed in ("openai", provider.capitalize()):
            monkeypatch.setattr(mira_config, "_global_defaults", {"llm": {"provider": not_routed}})
            with pytest.raises(ConfigError):
                load_config(path, use_dashboard=False)
        monkeypatch.setattr(mira_config, "_global_defaults", {"llm": {"provider": provider}})
        load_config(path, use_dashboard=False)

    @pytest.mark.parametrize(
        "llm_yaml",
        [
            "  provider: bedrock\n",
            "  api_key_env: ''\n",
            "  fallbacks:\n    - model: m\n      base_url: https://b.example.com\n",
        ],
    )
    def test_untrusted_keyless_or_backups_fail_closed(self, tmp_path, monkeypatch, llm_yaml):
        import mira.config as mira_config
        from mira.config import load_config
        from mira.exceptions import ConfigError

        monkeypatch.setattr(mira_config, "_global_defaults", {})
        path = tmp_path / "mira.yaml"
        path.write_text("llm:\n" + llm_yaml, encoding="utf-8")
        with pytest.raises(ConfigError):
            load_config(path, use_dashboard=False)
        trusted = load_config(path, trust_execution_settings=True, use_dashboard=False).llm
        if "fallbacks" in llm_yaml:
            assert trusted.fallbacks[0].base_url == "https://b.example.com"
        elif "provider" in llm_yaml:
            assert trusted.provider == "bedrock"
        else:
            assert trusted.api_key_env == ""

    @pytest.mark.parametrize("where", ["primary", "backup"])
    def test_load_config_error_hides_rejected_url(self, tmp_path, where):
        from mira.config import load_config
        from mira.exceptions import ConfigError

        url = "https://u:topsecret@x.example.com"
        llm = (
            f"  base_url: {url}\n"
            if where == "primary"
            else f"  fallbacks:\n    - model: m\n      base_url: {url}\n"
        )
        path = tmp_path / "mira.yaml"
        path.write_text("llm:\n" + llm, encoding="utf-8")
        with pytest.raises(ConfigError) as err:
            load_config(path, trust_execution_settings=True, use_dashboard=False)
        assert "topsecret" not in str(err.value)
        assert "base_url" in str(err.value)

    def test_userinfo_refused_without_echo(self):
        with pytest.raises(ValidationError) as err:
            FallbackModelConfig(model="m", base_url="https://u:topsecret@x.example.com")
        assert "topsecret" not in str(err.value)


def test_json_repair_never_writes_infinity():
    from mira.llm.anthropic import _usable_json

    nl = chr(10)
    body = '{"score": 1e400, "summary": "line one' + nl + 'line two"}'
    result = _usable_json(body)
    assert result is None or "Infinity" not in result


# ── Keys typed on the dashboard (no environment variable) ───────────────────


def test_stored_key_is_the_only_key_sent(monkeypatch):
    from pydantic import SecretStr

    from mira.llm.base import _get_api_key
    from mira.llm.fallback_chain import backup_llm_config

    monkeypatch.setenv("OPENROUTER_API_KEY", "server-key")
    monkeypatch.setenv("OPENAI_API_KEY", "server-key")
    backup = FallbackModelConfig(
        model="m", base_url="https://b.example.com/v1", api_key=SecretStr("typed-key")
    )
    cfg = backup_llm_config(LLMConfig(api_key_env="OPENROUTER_API_KEY"), backup)
    assert _get_api_key(cfg) == "typed-key"
    # Without a stored key the backup sends none, never a server key.
    no_key = backup_llm_config(LLMConfig(), backup.model_copy(update={"api_key": None}))
    assert _get_api_key(no_key) == ""


def test_stored_key_never_leaves_in_a_dump_or_repr():
    from pydantic import SecretStr

    backup = FallbackModelConfig(
        model="m", base_url="https://b.example.com/v1", api_key=SecretStr("typed-key")
    )
    cfg = LLMConfig(fallbacks=[backup], api_key=SecretStr("typed-key"))
    assert "typed-key" not in json.dumps(cfg.model_dump())
    assert "typed-key" not in repr(cfg)


@pytest.mark.asyncio
async def test_backup_with_stored_key_is_not_skipped(monkeypatch):
    from pydantic import SecretStr

    p = _Fake("p", [LLMError("api_error", status=500, body="x")])
    b = _Fake("b", ["ok"])
    backup = _backup("b").model_copy(update={"api_key": SecretStr("typed-key")})
    chain = FallbackChainProvider(p, [(backup, b)])
    assert await chain.complete([]) == "b:ok"


@pytest.mark.asyncio
async def test_anthropic_sends_the_stored_key(anthropic, monkeypatch):
    from pydantic import SecretStr

    provider, requests = anthropic([(200, _msg([{"type": "text", "text": '{"ok": 1}'}]))], env="")
    provider.config = provider.config.model_copy(update={"api_key": SecretStr("typed-key")})
    await provider.complete([{"role": "user", "content": "q"}])
    assert requests[0][0].headers["x-api-key"] == "typed-key"


def test_repo_overlay_cannot_set_an_api_key(tmp_path, monkeypatch):
    import mira.config as mira_config
    from mira.config import load_config

    monkeypatch.setattr(
        mira_config, "_global_defaults", {"llm": {"base_url": "https://gw.example.com/v1"}}
    )
    (tmp_path / ".mira.yml").write_text("llm:\n  api_key: repo-chosen\n", encoding="utf-8")
    cfg = load_config(tmp_path / ".mira.yml")
    assert cfg.llm.api_key is None
