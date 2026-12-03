"""Anthropic Messages API provider (``POST /v1/messages``).

Speaks the Claude wire protocol directly over HTTP, so it works with
api.anthropic.com and with any gateway that serves a Claude-compatible
``/v1/messages`` endpoint (MiniMax, Moonshot, z.ai, LiteLLM, CLIProxy …).
Mira uses it for the ``anthropic`` style of an ``llm.fallbacks`` entry.

Callers hand it OpenAI-shaped messages and tools (the shape the rest of Mira
speaks); they are converted on the way out and the reply is converted back.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import ClassVar

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from mira.config import LLMConfig
from mira.exceptions import LLMError, NonRetriableLLMError, StructuredOutputError
from mira.http_timeout import http_timeout
from mira.llm.base import _retriable, _strip_model_prefix, raise_if_http_refusal
from mira.llm.endpoint_guard import guarded
from mira.llm.tool_schemas import SUBMIT_REVIEW_TOOL, SUBMIT_WALKTHROUGH_TOOL
from mira.llm.utils import (
    _ensure_json_hint,
    _escape_lone_backslashes,
    reply_json_body,
    strict_json_payload,
    strict_loads,
    strip_think_blocks,
)

logger = logging.getLogger(__name__)

ANTHROPIC_VERSION = "2023-06-01"
# Thinking effort → token budget (the Messages API takes a budget, not a level).
_THINKING_BUDGETS = {"low": 2048, "medium": 8192, "high": 16384, "xhigh": 32768, "max": 32768}
_TOOL_ID_RE = re.compile(r"[^A-Za-z0-9_-]")
_FINISH_REASONS = {"tool_use": "tool_calls", "end_turn": "stop", "max_tokens": "length"}
# claude-<family>-<major>[-<minor>], then an optional date or other suffix.
_CLAUDE_MODEL_RE = re.compile(
    r"claude-(opus|sonnet|haiku|fable|mythos)-(\d{1,2})(?:-(\d{1,2}))?(?=-|$)"
)
_EFFORTS = {"low", "medium", "high", "xhigh", "max"}


def claude_rules(model: str) -> dict[str, bool]:
    """What a Claude model accepts, from its name.

    ``adaptive``: takes ``thinking: {type: "adaptive"}`` with
    ``output_config.effort``, and refuses ``temperature`` and a thinking
    budget (Opus 4.7 and later, Sonnet 5 and later, Haiku 5 and later, every
    Fable and Mythos). ``thinks_by_default``: thinking runs unless it is
    turned off, and on some of these models it cannot be. ``no_forced_tool``:
    ``tool_choice`` ``any``/``tool`` is refused. A name Mira cannot read
    (another vendor's model behind a Claude-compatible gateway, an old
    ``claude-3-5-sonnet`` id) gets the older request shape, unchanged.
    """
    match = _CLAUDE_MODEL_RE.search(model.lower())
    rules = {"adaptive": False, "thinks_by_default": False, "no_forced_tool": False}
    if not match:
        return rules
    family = match.group(1)
    version = (int(match.group(2)), int(match.group(3) or 0))
    if family in ("fable", "mythos"):
        rules.update(adaptive=True, thinks_by_default=True, no_forced_tool=version >= (5, 1))
    elif family == "opus":
        rules.update(
            adaptive=version >= (4, 7),
            thinks_by_default=version >= (5, 0),
            no_forced_tool=version >= (5, 5),
        )
    elif family == "sonnet":
        rules.update(
            adaptive=version >= (5, 0),
            thinks_by_default=version >= (5, 5),
            no_forced_tool=version >= (5, 5),
        )
    elif family == "haiku":
        rules.update(adaptive=version >= (5, 0), thinks_by_default=version >= (5, 0))
    return rules


def messages_url(base_url: str) -> str:
    """``…/v1/messages`` for a base URL given with or without ``/v1``."""
    base = base_url.rstrip("/")
    if base.endswith("/messages"):
        return base
    if base.endswith("/v1"):
        return f"{base}/messages"
    return f"{base}/v1/messages"


def _text_of(content: object) -> str:
    """Plain text of an OpenAI message content (string or list of parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "\n".join(p for p in parts if p)
    return "" if content is None else str(content)


def _tool_id(raw: object) -> str:
    return _TOOL_ID_RE.sub("_", str(raw or "")) or "call_0"


def _tool_input(arguments: object) -> dict:
    if isinstance(arguments, dict):
        return arguments
    try:
        parsed = json.loads(arguments) if isinstance(arguments, str) and arguments else {}
    except json.JSONDecodeError:
        return {"_raw_arguments": arguments}
    return parsed if isinstance(parsed, dict) else {"value": parsed}


def to_anthropic_tools(tools: list[dict]) -> list[dict]:
    """OpenAI function tools → Messages API tool definitions."""
    out: list[dict] = []
    for tool in tools:
        func = tool.get("function") or tool
        spec: dict = {
            "name": func["name"],
            "input_schema": func.get("parameters") or {"type": "object", "properties": {}},
        }
        if func.get("description"):
            spec["description"] = func["description"]
        out.append(spec)
    return out


def to_anthropic_messages(messages: list[dict]) -> tuple[str, list[dict]]:
    """OpenAI-shaped messages → (system text, Messages API turns).

    Tool results become ``tool_result`` blocks in a user turn; a result whose
    call is not in the transcript becomes plain text (the API refuses an
    orphan ``tool_result``). Consecutive turns of one role are merged, and a
    transcript that opens with the assistant gets a user turn in front, since
    Claude-compatible gateways do not all accept either shape.
    Provider-specific replay keys (reasoning blocks of another protocol) are
    dropped: they are bound to the model that produced them.
    """
    system: list[str] = []
    turns: list[dict] = []
    seen_tool_ids: set[str] = set()

    def push(role: str, blocks: list[dict]) -> None:
        if not blocks:
            return
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"].extend(blocks)
        else:
            turns.append({"role": role, "content": list(blocks)})

    for msg in messages:
        role = msg.get("role")
        text = _text_of(msg.get("content"))
        if role in ("system", "developer"):
            if text:
                system.append(text)
        elif role == "user":
            push("user", [{"type": "text", "text": text}] if text else [])
        elif role == "assistant":
            blocks: list[dict] = [{"type": "text", "text": text}] if text.strip() else []
            for call in msg.get("tool_calls") or []:
                func = call.get("function") or {}
                tool_id = _tool_id(call.get("id"))
                seen_tool_ids.add(tool_id)
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tool_id,
                        "name": func.get("name") or "tool",
                        "input": _tool_input(func.get("arguments")),
                    }
                )
            push("assistant", blocks)
        elif role == "tool":
            tool_id = _tool_id(msg.get("tool_call_id"))
            if tool_id in seen_tool_ids:
                push(
                    "user",
                    [{"type": "tool_result", "tool_use_id": tool_id, "content": text or "(empty)"}],
                )
            else:
                push("user", [{"type": "text", "text": f"Tool result:\n{text}"}])

    if turns and turns[0]["role"] != "user":
        turns.insert(0, {"role": "user", "content": [{"type": "text", "text": "Continue."}]})
    if not turns:
        turns.append({"role": "user", "content": [{"type": "text", "text": "Continue."}]})
    return "\n\n".join(system), turns


def _response_text(data: dict) -> str:
    return "".join(
        b.get("text", "")
        for b in data.get("content") or []
        if isinstance(b, dict) and b.get("type") == "text"
    )


def _tool_uses(data: dict) -> list[dict]:
    return [
        b for b in data.get("content") or [] if isinstance(b, dict) and b.get("type") == "tool_use"
    ]


class AnthropicProvider:
    """LLM provider for Anthropic Messages API endpoints."""

    supports_json_mode: ClassVar[bool] = False
    supports_tool_calling: ClassVar[bool] = True

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        # Signed thinking blocks of agentic turns, by the turn's first tool
        # call id: a model that thinks by default must get them back with
        # the tool result. Kept here, never in the transcript other
        # providers read.
        self._thinking: dict[str, list[dict]] = {}
        self._retry = retry(
            stop=stop_after_attempt(config.max_retries),
            wait=wait_exponential(
                multiplier=1, min=config.retry_min_wait, max=config.retry_max_wait
            ),
            retry=retry_if_exception(_retriable),
            reraise=True,
        )
        self._post = self._retry(self._post)

    # ── Request building ─────────────────────────────────────────

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "anthropic-version": ANTHROPIC_VERSION}
        env = self.config.api_key_env
        if self.config.api_key is not None:
            headers["x-api-key"] = self.config.api_key.get_secret_value()
        elif env:
            key = os.environ.get(env, "")
            if not key:
                raise LLMError("no_api_key", api_key_env=env)
            headers["x-api-key"] = key
        return headers

    def _thinking_budget(self, max_tokens: int) -> int | None:
        effort = self.config.reasoning_effort
        if not effort or effort == "off":
            return None
        budget = min(_THINKING_BUDGETS.get(effort, 8192), max_tokens - 1024)
        return budget if budget >= 1024 else None

    def _body(
        self,
        messages: list[dict],
        *,
        temperature: float | None,
        max_tokens: int | None,
        tools: list[dict] | None = None,
        force_tool: str | None = None,
        thinking: bool = True,
        omit_temperature: bool = False,
    ) -> dict:
        system, turns = to_anthropic_messages(messages)
        self._replay_thinking(turns)
        out_tokens = max_tokens if max_tokens is not None else self.config.max_tokens
        body: dict = {
            "model": _strip_model_prefix(self.config.model, self.config.base_url),
            "max_tokens": out_tokens,
            "messages": turns,
        }
        if system:
            body["system"] = system
        rules = claude_rules(body["model"])
        if rules["adaptive"]:
            # These models refuse a set temperature and a thinking budget with
            # a 400. Thinking is adaptive, its depth set by the effort; with
            # no effort the thinking field is left out, never "disabled",
            # which some of them refuse too.
            effort = self.config.reasoning_effort
            thinks = rules["thinks_by_default"]
            if thinking and effort and effort != "off":
                body["thinking"] = {"type": "adaptive"}
                body["output_config"] = {"effort": effort if effort in _EFFORTS else "high"}
                thinks = True
            elif thinks:
                # Thinking runs anyway: keep it short where Mira asked for none.
                body["output_config"] = {"effort": "low"}
            forced = bool(force_tool) and not thinks and not rules["no_forced_tool"]
        else:
            budget = self._thinking_budget(out_tokens) if thinking else None
            if budget:
                # Extended thinking forbids a set temperature and a forced tool.
                body["thinking"] = {"type": "enabled", "budget_tokens": budget}
            elif not omit_temperature:
                body["temperature"] = (
                    temperature if temperature is not None else self.config.temperature
                )
            forced = bool(force_tool) and not budget
        if tools:
            body["tools"] = to_anthropic_tools(tools)
            if forced:
                body["tool_choice"] = {"type": "tool", "name": force_tool}
            else:
                body["tool_choice"] = {"type": "auto"}
        return body

    def _replay_thinking(self, turns: list[dict]) -> None:
        if not self._thinking:
            return
        for turn in turns:
            content = turn.get("content")
            if turn.get("role") != "assistant" or not isinstance(content, list):
                continue
            first = next((b.get("id") for b in content if b.get("type") == "tool_use"), None)
            blocks = self._thinking.get(first) if first else None
            if blocks and not any(
                b.get("type") in ("thinking", "redacted_thinking") for b in content
            ):
                turn["content"] = [*blocks, *content]

    async def _post(self, body: dict) -> dict:
        async with guarded(
            httpx.AsyncClient(timeout=http_timeout(self.config.request_timeout)),
            direct=self.config.direct_connect is True,
        ) as client:
            resp = await client.post(
                messages_url(self.config.base_url), headers=self._headers(), json=body
            )
        if resp.status_code != 200:
            raise_if_http_refusal(resp)
            if 400 <= resp.status_code < 500 and resp.status_code != 429:
                raise NonRetriableLLMError("api_error", status=resp.status_code, body=resp.text)
            raise LLMError("api_error", status=resp.status_code, body=resp.text)
        data = resp.json()
        usage = data.get("usage") or {}
        self.total_prompt_tokens += (
            int(usage.get("input_tokens") or 0)
            + int(usage.get("cache_read_input_tokens") or 0)
            + int(usage.get("cache_creation_input_tokens") or 0)
        )
        self.total_completion_tokens += int(usage.get("output_tokens") or 0)
        if data.get("stop_reason") == "refusal":
            raise NonRetriableLLMError("completion_blocked", protocol="anthropic")
        return data

    # ── Public API ───────────────────────────────────────────────

    async def complete(
        self,
        messages: list[dict[str, str]],
        json_mode: bool = True,
        temperature: float | None = None,
        max_tokens: int | None = None,
        *,
        omit_temperature: bool = False,
    ) -> str:
        if json_mode:
            messages = _ensure_json_hint(messages)
        data = await self._post(
            self._body(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                omit_temperature=omit_temperature,
            )
        )
        text = _response_text(data)
        if not text.strip():
            raise LLMError(
                "empty_response",
                detail=f"protocol=anthropic stop_reason={data.get('stop_reason')}",
            )
        if json_mode:
            # The Messages API has no JSON mode, so the hint is only a request.
            # Prose that is not JSON is a failed completion: the caller would
            # otherwise get an answer it cannot parse and no backup is tried.
            # Strict JSON as sent, in a code fence, or after leading
            # reasoning: return it before any reasoning cleanup, which would
            # also strip tags inside string values.
            payload = strict_json_payload(text)
            if payload is not None:
                return payload
            # Repair the reasoning-free body first, so literal tags in its
            # strings survive; only then clean reasoning out of the strings.
            body = reply_json_body(text)
            usable = _usable_json(body)
            if usable is None:
                body = strip_think_blocks(body)
                usable = _usable_json(body)
            if usable is None:
                raise LLMError(
                    "empty_response",
                    detail=(
                        "protocol=anthropic json_mode: response is not JSON "
                        f"(stop_reason={data.get('stop_reason')})"
                    ),
                ) from None
            # A reply that needed repair is returned repaired, so callers
            # that parse strictly read the same JSON this check accepted.
            return body if usable is True else usable
        return text

    async def complete_with_tools(
        self,
        messages: list[dict[str, str]],
        tools: list[dict],
        temperature: float | None = None,
        force_tool: str | None = None,
    ) -> str:
        if not tools:
            raise LLMError("no_tools")
        name = force_tool or (tools[0].get("function") or tools[0])["name"]
        body = self._body(
            messages,
            temperature=temperature,
            max_tokens=None,
            tools=tools,
            force_tool=name,
        )
        forced = body.get("tool_choice", {}).get("type") == "tool"
        # Only an adaptive-thinking model on auto is asked in words, and held
        # to it. An older model on auto (a thinking budget) keeps its text
        # fallback.
        strict = not forced and claude_rules(body["model"])["adaptive"]
        if strict:
            # The model may not be made to call the tool: ask in words.
            ask = f"Answer only by calling the {name} tool."
            body["system"] = "\n\n".join(p for p in (body.get("system"), ask) if p)
        data = await self._post(body)
        uses = _tool_uses(data)
        chosen = next((u for u in uses if u.get("name") == name), uses[0] if uses else None)
        if chosen is not None and (not force_tool or chosen.get("name") == force_tool):
            return json.dumps(chosen.get("input") or {})
        text = _response_text(data)
        if force_tool or strict:
            # Prose where a submission tool was required is a failed
            # completion, so the chain tries the next provider.
            raise StructuredOutputError(
                "structured_output",
                model=self.config.model,
                tool=name,
                excerpt=" ".join(text.split())[:300] or "(empty response)",
            )
        if text.strip():
            return text
        raise LLMError("anthropic_no_tool_call", model=self.config.model)

    async def complete_agentic(
        self,
        messages: list,
        tools: list[dict],
        temperature: float | None = None,
    ) -> dict:
        """One hop of the agentic loop, returned as an OpenAI-shaped message.

        Thinking stays off here: a thinking turn must be replayed with its
        signed block, which a transcript shared with other providers cannot
        carry.
        """
        if not tools:
            raise LLMError("no_tools")
        data = await self._post(
            self._body(
                messages,
                temperature=temperature,
                max_tokens=None,
                tools=tools,
                thinking=False,
            )
        )
        message: dict = {"role": "assistant", "content": _response_text(data) or None}
        uses = _tool_uses(data)
        thinking = [
            b
            for b in data.get("content") or []
            if isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking")
        ]
        if thinking and uses and uses[0].get("id"):
            if len(self._thinking) >= 256:
                self._thinking.pop(next(iter(self._thinking)))
            self._thinking[uses[0]["id"]] = thinking
        calls = [
            {
                "id": use.get("id") or f"call_{i}",
                "type": "function",
                "function": {
                    "name": use.get("name") or "",
                    "arguments": json.dumps(use.get("input") or {}),
                },
            }
            for i, use in enumerate(_tool_uses(data))
        ]
        if calls:
            message["tool_calls"] = calls
        stop = data.get("stop_reason")
        if stop:
            message["finish_reason"] = _FINISH_REASONS.get(stop, stop)
        return message

    async def review(self, messages: list[dict[str, str]], temperature: float | None = None) -> str:
        return await self.complete_with_tools(
            messages, tools=[SUBMIT_REVIEW_TOOL], temperature=temperature
        )

    async def walkthrough(self, messages: list[dict[str, str]]) -> str:
        return await self.complete_with_tools(messages, tools=[SUBMIT_WALKTHROUGH_TOOL])

    def count_tokens(self, text: str) -> int:
        return len(text) // 4

    @property
    def usage(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
        }


def _usable_json(body: str) -> bool | str | None:
    """Judge a JSON-mode reply.

    True: already strict JSON, return the reply as it came. A string: the
    reply parsed only after repair (raw newlines in strings, lone
    backslashes in paths or namespaces), re-serialized as strict JSON.
    None: not JSON at all.
    """
    try:
        strict_loads(body)
        return True
    except (ValueError, RecursionError):
        pass
    for candidate in (body, _escape_lone_backslashes(body)):
        try:
            parsed = strict_loads(candidate, strict=False)
            # 1e400 decodes to inf; allow_nan=False refuses to write it back.
            return json.dumps(parsed, ensure_ascii=False, allow_nan=False)
        except (ValueError, RecursionError):
            continue
    return None
