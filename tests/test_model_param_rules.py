"""Request shapes the newest models accept: no set temperature on reasoning
models, adaptive thinking on new Claude models, and the safe error field the
backup "Test connection" button reports."""

from __future__ import annotations

import json

import httpx
import pytest

from mira.config import LLMConfig
from mira.exceptions import NonRetriableLLMError
from mira.llm.anthropic import AnthropicProvider, claude_rules
from mira.llm.provider import LLMProvider

_MSGS = [{"role": "user", "content": "Reply with OK."}]
_TOOL = {
    "type": "function",
    "function": {"name": "submit", "parameters": {"type": "object", "properties": {}}},
}


class TestClaudeRules:
    @pytest.mark.parametrize(
        ("model", "adaptive", "thinks", "no_forced"),
        [
            ("claude-opus-5-5", True, True, True),
            ("claude-opus-5", True, True, False),
            ("claude-opus-4-8", True, False, False),
            ("claude-opus-4-7-20260101", True, False, False),
            ("claude-opus-4-6", False, False, False),
            ("claude-opus-4-20250514", False, False, False),
            ("claude-sonnet-5-5", True, True, True),
            ("claude-sonnet-5", True, False, False),
            ("claude-sonnet-4-5", False, False, False),
            ("claude-haiku-5-5", True, True, False),
            ("claude-haiku-4-5", False, False, False),
            ("claude-fable-5-2", True, True, True),
            ("claude-fable-5", True, True, False),
            ("anthropic/claude-opus-5-5", True, True, True),
            ("us.anthropic.claude-opus-4-7-v1:0", True, False, False),
            ("claude-3-5-sonnet-20241022", False, False, False),
            ("MiniMax-M2", False, False, False),
        ],
    )
    def test_reads_the_model_name(self, model, adaptive, thinks, no_forced):
        rules = claude_rules(model)
        assert rules == {
            "adaptive": adaptive,
            "thinks_by_default": thinks,
            "no_forced_tool": no_forced,
        }


def _anthropic(model: str, effort: str | None = None) -> AnthropicProvider:
    return AnthropicProvider(
        LLMConfig(
            model=model,
            base_url="https://api.anthropic.com",
            api_key="k",
            reasoning_effort=effort,
            temperature=0.2,
        )
    )


class TestAnthropicBody:
    def test_opus_5_5_without_effort_sends_no_temperature_and_no_thinking(self):
        body = _anthropic("claude-opus-5-5")._body(_MSGS, temperature=None, max_tokens=1024)
        assert "temperature" not in body
        assert "thinking" not in body
        assert body["output_config"] == {"effort": "low"}

    def test_opus_5_5_with_effort_uses_adaptive_thinking(self):
        body = _anthropic("claude-opus-5-5", "high")._body(
            _MSGS, temperature=0.3, max_tokens=4096, tools=[_TOOL], force_tool="submit"
        )
        assert body["thinking"] == {"type": "adaptive"}
        assert body["output_config"] == {"effort": "high"}
        assert "temperature" not in body
        assert body["tool_choice"] == {"type": "auto"}

    def test_unknown_effort_falls_back_to_high(self):
        body = _anthropic("claude-opus-4-8", "ultra")._body(
            _MSGS, temperature=None, max_tokens=4096
        )
        assert body["output_config"] == {"effort": "high"}

    def test_opus_4_8_without_thinking_may_force_a_tool(self):
        body = _anthropic("claude-opus-4-8")._body(
            _MSGS, temperature=None, max_tokens=4096, tools=[_TOOL], force_tool="submit"
        )
        assert "temperature" not in body and "thinking" not in body
        assert "output_config" not in body
        assert body["tool_choice"] == {"type": "tool", "name": "submit"}

    def test_older_claude_keeps_the_budget_shape(self):
        provider = _anthropic("claude-sonnet-4-5", "medium")
        body = provider._body(_MSGS, temperature=None, max_tokens=16000)
        assert body["thinking"] == {"type": "enabled", "budget_tokens": 8192}
        assert "temperature" not in body
        plain = _anthropic("claude-sonnet-4-5")._body(_MSGS, temperature=None, max_tokens=1024)
        assert plain["temperature"] == 0.2 and "thinking" not in plain


class TestTemperatureRefused:
    @pytest.mark.asyncio
    async def test_chat_resends_without_temperature_and_remembers(self, monkeypatch):
        sent: list[dict] = []

        def respond(request):
            body = json.loads(request.content)
            sent.append(body)
            if "temperature" in body:
                return httpx.Response(
                    400,
                    json={
                        "error": {
                            "message": "Unsupported value: 'temperature'.",
                            "type": "invalid_request_error",
                            "param": "temperature",
                            "code": "unsupported_value",
                        }
                    },
                )
            return httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": "OK"}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                },
            )

        client_class = httpx.AsyncClient
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kw: client_class(transport=httpx.MockTransport(respond), **kw),
        )
        provider = LLMProvider(
            LLMConfig(
                model="gpt-6.2-sol",
                base_url="https://api.openai.com/v1",
                api_key="k",
                max_retries=1,
            )
        )
        assert await provider.complete(_MSGS, json_mode=False, max_tokens=1024) == "OK"
        assert [("temperature" in b) for b in sent] == [True, False]
        # Remembered: the next request leaves it out from the start.
        assert await provider.complete(_MSGS, json_mode=False, max_tokens=1024) == "OK"
        assert len(sent) == 3 and "temperature" not in sent[2]

    @pytest.mark.asyncio
    async def test_a_400_about_something_else_is_not_retried(self, monkeypatch):
        sent: list[dict] = []

        def respond(request):
            sent.append(json.loads(request.content))
            return httpx.Response(400, json={"error": {"message": "bad model", "code": "x"}})

        client_class = httpx.AsyncClient
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kw: client_class(transport=httpx.MockTransport(respond), **kw),
        )
        provider = LLMProvider(
            LLMConfig(model="m", base_url="https://api.openai.com/v1", api_key="k", max_retries=1)
        )
        with pytest.raises(NonRetriableLLMError):
            await provider.complete(_MSGS, json_mode=False)
        assert len(sent) == 1


class TestApiDetail:
    def test_names_the_param(self):
        body = json.dumps(
            {"error": {"message": "sk-secret", "param": "temperature", "code": "unsupported_value"}}
        )
        assert NonRetriableLLMError("api_error", status=400, body=body).api_detail == (
            "param: temperature"
        )

    def test_anthropic_shape_gives_the_type(self):
        body = json.dumps({"type": "error", "error": {"type": "invalid_request_error"}})
        assert NonRetriableLLMError("api_error", status=400, body=body).api_detail == (
            "type: invalid_request_error"
        )

    @pytest.mark.parametrize(
        "body",
        [
            "bad key sk-secret",
            json.dumps({"error": "temperature unsupported"}),
            json.dumps({"error": {"param": "temperature is not allowed for sk-x"}}),
        ],
    )
    def test_never_text(self, body):
        assert NonRetriableLLMError("api_error", status=400, body=body).api_detail is None


class TestRefusesTemperature:
    @pytest.mark.parametrize(
        ("body", "refused"),
        [
            (json.dumps({"error": {"param": "temperature", "message": "x"}}), True),
            (
                json.dumps(
                    {"error": {"param": "top_p", "message": "accepted: temperature, top_p"}}
                ),
                False,
            ),
            (
                json.dumps(
                    {"error": {"message": "Unsupported value: 'temperature' does not support 0.2."}}
                ),
                True,
            ),
            (
                json.dumps(
                    {
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "message": "temperature is not supported for this model",
                        },
                    }
                ),
                True,
            ),
            (
                json.dumps({"error": {"message": "max_tokens too large; got temperature=0.2"}}),
                False,
            ),
            ("plain text", False),
        ],
    )
    def test_reads_the_refusal(self, body, refused):
        from mira.llm.base import refuses_temperature

        assert refuses_temperature(body) is refused


def _patch_client(monkeypatch, respond):
    client_class = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: client_class(transport=httpx.MockTransport(respond), **kw),
    )


_REFUSED_TEMPERATURE = {
    "error": {"message": "Unsupported value", "param": "temperature", "code": "unsupported_value"}
}


class TestRetryNotRemembered:
    @pytest.mark.asyncio
    async def test_failed_retry_is_not_remembered(self, monkeypatch):
        sent: list[dict] = []

        def respond(request):
            body = json.loads(request.content)
            sent.append(body)
            if "temperature" in body:
                return httpx.Response(400, json=_REFUSED_TEMPERATURE)
            return httpx.Response(
                400, json={"error": {"param": "model", "code": "model_not_found"}}
            )

        _patch_client(monkeypatch, respond)
        provider = LLMProvider(
            LLMConfig(model="m", base_url="https://api.openai.com/v1", api_key="k", max_retries=1)
        )
        with pytest.raises(NonRetriableLLMError):
            await provider.complete(_MSGS, json_mode=False)
        assert "m" not in provider._no_temperature


class TestRedirectNotRemembered:
    @pytest.mark.asyncio
    async def test_redirect_after_retry_is_not_remembered(self, monkeypatch):
        def respond(request):
            if "temperature" in json.loads(request.content):
                return httpx.Response(400, json=_REFUSED_TEMPERATURE)
            return httpx.Response(302, headers={"location": "https://elsewhere.test/"})

        _patch_client(monkeypatch, respond)
        provider = LLMProvider(
            LLMConfig(model="m", base_url="https://api.openai.com/v1", api_key="k", max_retries=1)
        )
        with pytest.raises(Exception):  # noqa: B017
            await provider.complete(_MSGS, json_mode=False)
        assert "m" not in provider._no_temperature


class TestChatToolRequest:
    @pytest.mark.asyncio
    async def test_first_tool_request_resends_without_temperature(self, monkeypatch):
        sent: list[dict] = []

        def respond(request):
            body = json.loads(request.content)
            sent.append(body)
            if "temperature" in body:
                return httpx.Response(400, json=_REFUSED_TEMPERATURE)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "c1",
                                        "type": "function",
                                        "function": {"name": "submit", "arguments": "{}"},
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                },
            )

        _patch_client(monkeypatch, respond)
        provider = LLMProvider(
            LLMConfig(
                model="gpt-6.2-sol",
                base_url="https://api.openai.com/v1",
                api_key="k",
                max_retries=1,
            )
        )
        assert await provider.complete_with_tools(_MSGS, tools=[_TOOL], force_tool="submit") == "{}"
        assert [("temperature" in b) for b in sent] == [True, False]


def _anthropic_reply(content, stop="end_turn"):
    return httpx.Response(
        200,
        json={
            "content": content,
            "stop_reason": stop,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )


class TestAnthropicTools:
    @pytest.mark.asyncio
    async def test_prose_instead_of_the_tool_is_a_failure(self, monkeypatch):
        from mira.exceptions import StructuredOutputError

        sent: list[dict] = []

        def respond(request):
            sent.append(json.loads(request.content))
            return _anthropic_reply([{"type": "text", "text": "Looks fine to me."}])

        _patch_client(monkeypatch, respond)
        provider = _anthropic("claude-opus-5-5")
        with pytest.raises(StructuredOutputError):
            await provider.complete_with_tools(_MSGS, tools=[_TOOL])
        assert sent[0]["tool_choice"] == {"type": "auto"}
        assert "calling the submit tool" in sent[0]["system"]

    @pytest.mark.asyncio
    async def test_older_model_on_auto_keeps_its_text_fallback(self, monkeypatch):
        sent: list[dict] = []

        def respond(request):
            sent.append(json.loads(request.content))
            return _anthropic_reply([{"type": "text", "text": '{"ok": true}'}])

        _patch_client(monkeypatch, respond)
        provider = _anthropic("claude-opus-4-6", effort="high")
        assert await provider.complete_with_tools(_MSGS, tools=[_TOOL]) == '{"ok": true}'
        assert sent[0]["tool_choice"] == {"type": "auto"}
        assert "calling the submit tool" not in (sent[0].get("system") or "")

    @pytest.mark.asyncio
    async def test_thinking_is_sent_back_with_the_tool_result(self, monkeypatch):
        thinking = {"type": "thinking", "thinking": "plan", "signature": "sig"}
        sent: list[dict] = []

        def respond(request):
            sent.append(json.loads(request.content))
            if len(sent) == 1:
                return _anthropic_reply(
                    [thinking, {"type": "tool_use", "id": "tu1", "name": "submit", "input": {}}],
                    stop="tool_use",
                )
            return _anthropic_reply([{"type": "text", "text": "done"}])

        _patch_client(monkeypatch, respond)
        provider = _anthropic("claude-opus-5-5")
        first = await provider.complete_agentic(list(_MSGS), tools=[_TOOL])
        assert "thinking" not in json.dumps(first)
        transcript = [
            *_MSGS,
            first,
            {"role": "tool", "tool_call_id": "tu1", "content": "ok"},
        ]
        await provider.complete_agentic(transcript, tools=[_TOOL])
        assistant = next(t for t in sent[1]["messages"] if t["role"] == "assistant")
        assert assistant["content"][0] == thinking
        assert assistant["content"][1]["type"] == "tool_use"


class TestApiDetailSafety:
    @pytest.mark.parametrize(
        "error",
        [
            {"code": "sk-proj-AbC123xyz"},
            {"param": "Bearer_ABCdef123"},
            {"type": "abcDEF0123456789"},
            {"code": "a" * 61},
        ],
    )
    def test_a_credential_shape_is_never_a_detail(self, error):
        body = json.dumps({"error": error})
        assert NonRetriableLLMError("api_error", status=400, body=body).api_detail is None

    def test_deep_nesting_keeps_the_original_error(self):
        body = "{" + '"a":[' * 100000 + "]" * 100000 + "}"
        exc = NonRetriableLLMError("api_error", status=401, body=body)
        assert exc.api_detail is None and exc.status == 401

    def test_index_paths_are_allowed(self):
        body = json.dumps({"error": {"param": "messages.0.content"}})
        assert NonRetriableLLMError("api_error", status=400, body=body).api_detail == (
            "param: messages.0.content"
        )


class TestProbeDropsEchoedKey:
    @pytest.mark.parametrize("field", ["code", "type", "param"])
    def test_lowercase_key_in_a_detail_field(self, field):
        from pydantic import SecretStr

        from mira.config import FallbackModelConfig
        from mira.dashboard.backup_probe import _without_key

        backup = FallbackModelConfig.model_validate(
            {"model": "m", "api_style": "chat", "base_url": "https://x.test/v1"}
        )
        backup.api_key = SecretStr("lowercasekeyvalue")
        assert _without_key(f"{field}: lowercasekeyvalue", backup) is None
        assert _without_key("code: invalid_api_key", backup) == "code: invalid_api_key"
