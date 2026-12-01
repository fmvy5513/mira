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
