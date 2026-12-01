"""Shared utilities for LLM output processing and request shaping."""

from __future__ import annotations

import json
import re
from typing import Any

# Match a full <think>…</think> block. MiniMax has been seen to close with
# either </think> or </thinking>, so accept both.
_THINK_RE = re.compile(r"<think>.*?</think(?:ing)?>", re.DOTALL)
# Reasoning blocks before the payload only; tags inside the JSON stay.
_LEADING_THINK_RE = re.compile(r"\A(?:\s*<think>.*?</think(?:ing)?>)+", re.DOTALL)


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def strict_loads(text: str, *, strict: bool = True) -> Any:
    """``json.loads`` without Python's NaN/Infinity extension: standard
    JSON consumers reject those constants, so a reply holding one is not
    JSON."""
    return json.loads(text, strict=strict, parse_constant=_reject_constant)


def _is_strict_json(text: str) -> bool:
    try:
        strict_loads(text)
    except (ValueError, RecursionError):
        return False
    return True


def reply_json_body(text: str, strip_fences: Any = None) -> str:
    """The reply with any leading reasoning and then its code fence removed.

    Reasoning goes first, so a fenced draft inside it can never be taken for
    the answer. Tags inside the JSON stay, unlike ``strip_think_blocks``.
    Reasoning that never closed (the reply was cut off) has no answer
    after it, so the body is empty. ``strip_fences`` defaults to
    ``strip_code_fences``.
    """
    body = _LEADING_THINK_RE.sub("", text, count=1)
    if _unfinished_reasoning(body):
        return ""
    unfence = strip_fences or strip_code_fences
    return unfence(body)


def _unfinished_reasoning(body: str) -> bool:
    return body.lstrip().startswith("<think>")


def strict_json_payload(text: str, strip_fences: Any = None) -> str | None:
    """Return the reply's JSON text if it is strict JSON as sent, after a
    leading reasoning block, or inside a code fence, else None.

    Use before ``strip_think_blocks``, which also removes reasoning tags that
    are literal text inside JSON string values. Each form is tried only when
    the one before it is not JSON, so valid JSON is never scanned for fences.
    """
    if not isinstance(text, str):
        return None
    if _is_strict_json(text):
        return text
    body = _LEADING_THINK_RE.sub("", text, count=1)
    if _unfinished_reasoning(body):
        return None
    if body != text and _is_strict_json(body):
        return body
    unfenced = reply_json_body(text, strip_fences)
    if unfenced != body and _is_strict_json(unfenced):
        return unfenced
    return None


# Codex-class Responses API backends reject ``text.format`` of ``json_object``
# unless the request carries an explicit JSON-only instruction in a *user-role*
# content item. AxonHub moves system content into Responses ``instructions``
# and its channel selector may route a Chat Completions request to a
# Responses-only upstream, so the Chat builder needs the same guarantee: a
# stray ``json`` substring in a system prompt, function-call argument, or tool
# output does not count.
_JSON_HINT = "Respond with a JSON object only. No markdown fences, no prose."


def _ensure_json_hint(messages: list[dict]) -> list[dict]:
    """Return a copy of ``messages`` carrying ``_JSON_HINT`` in a user message.

    Works for both chat-shaped ``messages`` (``{"role", "content"}``) and
    Responses ``input`` items, whose user/system entries share that shape. The
    hint is appended to the text of the final user message, keeping the
    caller's original content intact; if there is no user message (or its final
    user message carries non-string content), a dedicated user message is
    added. System messages, function-call arguments, and tool outputs are never
    treated as satisfying the contract.

    Caller-owned messages are never mutated: every container is shallow-copied
    before it is touched. Idempotent — a conversation that already contains the
    hint literal is returned as a copy of itself unchanged.
    """
    copied = [dict(msg) for msg in messages]
    for msg in reversed(copied):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            if _JSON_HINT in content:
                return copied
            msg["content"] = f"{content}\n\n{_JSON_HINT}" if content else _JSON_HINT
            return copied
        break
    copied.append({"role": "user", "content": _JSON_HINT})
    return copied


def strip_think_blocks(text: str | None) -> str:
    """Remove <think>… reasoning blocks from model output.

    Some models (e.g. MiniMax) output <think>… blocks as part of their
    thinking process before the actual response. These must be stripped
    before JSON parsing.
    """
    if not text:
        return ""
    result = _THINK_RE.sub("", text).strip()
    try:
        idx = next(i for i, c in enumerate(result) if c in "{[")
        obj, _ = json.JSONDecoder().raw_decode(result[idx:])
        return json.dumps(obj)
    except (StopIteration, json.JSONDecodeError, RecursionError):
        return result


def strip_code_fences(text: str | None) -> str:
    """Remove markdown code fences wrapping JSON.

    Handles ``None`` input, leading text before the opening fence
    (e.g. LLM analysis preamble), and trailing text after the closing fence.

    When the response contains multiple code blocks (e.g. ``python`` snippets
    in an analysis section followed by a ``json`` result block), only the
    explicitly-tagged ``json`` block is extracted.
    """
    if not text:
        return ""
    text = text.strip()
    # Prefer an explicitly-tagged ```json block, so we skip unrelated code
    # blocks (```python, etc.) in LLM analysis. Only real fence openers
    # count: a marker inside an open block (a JSON string that quotes a
    # fence) is never taken for one. Each block is read only up to its own
    # closing fence, so the scan stays linear even for many malformed blocks.
    openers = _fence_openers(text)
    for at, label, end, closed in openers:
        if label == "json":
            body = _fenced_body(text, at, end, closed)
            if body is not None:
                return body
    # Then the first untagged block, after any prose, when it holds JSON.
    bare = next((o for o in openers if not o[1]), None)
    if bare is not None:
        body = _fenced_body(text, bare[0], bare[2], bare[3])
        if body is not None and _is_strict_json(body):
            return body
    # Fall back to a generic code fence at the start of the response
    if text.startswith("```"):
        body = _fenced_body(text, 3, openers[0][2], openers[0][3])
        if body is not None:
            return body
    return text


_FENCE_LABEL_RE = re.compile(r"[A-Za-z0-9_+.-]*")


def _fence_openers(text: str) -> list[tuple[int, str, int, bool]]:
    """Each block, as (index after its label, label, end, closed).

    ``end`` is the index of the closing fence, or the end of the text when
    the block never closes. Lines are read in order. Outside a block, the
    first fence on a line opens one (a one-line block closes on the same
    line). Inside a block, only a line that ends with a fence outside JSON
    strings closes it, so markers inside the block's text never open
    another. Blocks never overlap.
    """
    openers: list[tuple[int, str, int, bool]] = []
    current: tuple[int, str] | None = None
    pos = 0
    for line in text.split("\n"):
        if current is not None:
            close = _last_fence_outside_strings(line)
            if line.rstrip().endswith("```") and close != -1:
                openers.append((*current, pos + close, True))
                current = None
        else:
            idx = line.find("```")
            if idx != -1:
                label = _FENCE_LABEL_RE.match(line, idx + 3).group()
                after = idx + 3 + len(label)
                rest = line[after:]
                close = _last_fence_outside_strings(rest)
                if rest.strip() and close != -1:
                    openers.append((pos + after, label.lower(), pos + after + close, True))
                else:
                    current = (pos + after, label.lower())
        pos += len(line) + 1
    if current is not None:
        openers.append((*current, len(text), False))
    return openers


_DECODER = json.JSONDecoder(parse_constant=_reject_constant)
_NON_SPACE_RE = re.compile(r"\S")
_JSON_LINE_START_RE = re.compile(r"^[ \t]*[\[{]", re.MULTILINE)


def _fenced_body(text: str, start: int, end: int, closed: bool) -> str | None:
    """The block's content from ``start`` to its closing fence at ``end``,
    or None.

    Within the block, the JSON itself decides where it ends: a value decoded
    at the block start, or at the first line that opens an object or array
    (after a prose preamble), when only whitespace follows it. Undecodable
    JSON (it may need repair) is the whole block, less any prose preamble.
    An unclosed block yields only a value that decodes. Only this block is
    read, never a later one.
    """
    for begin in _json_starts(text, start, end):
        try:
            _, length = _DECODER.raw_decode(text[begin:end])
        except (ValueError, RecursionError):
            continue
        if not text[begin + length : end].strip():
            return text[begin : begin + length]
    if not closed:
        return None
    content = text[start:end].strip()
    if "\n" not in text[start:end]:
        # A one-line block: content and fence on the opening line.
        return content or None
    return _skip_prose_preamble(content)


def _last_fence_outside_strings(line: str) -> int:
    """Index of the first fence on ``line`` that is not inside a JSON string,
    or -1. That fence closes the block, so text after it (prose that may
    quote something) is never read as JSON. A string still open before any
    such fence continues on the next line, so no fence on this line closes
    the block then."""
    in_string = False
    i = 0
    while i < len(line):
        c = line[i]
        if in_string:
            if c == "\\":
                i += 2
                continue
            if c == '"':
                in_string = False
        elif c == '"':
            in_string = True
        elif line.startswith("```", i):
            return i
        i += 1
    return -1


def _json_starts(text: str, start: int, end: int) -> list[int]:
    starts = []
    first = _NON_SPACE_RE.search(text, start, end)
    if first:
        starts.append(first.start())
    match = _JSON_LINE_START_RE.search(text, start, end)
    if match and match.end() - 1 not in starts:
        starts.append(match.end() - 1)
    return starts


def _skip_prose_preamble(body: str | None) -> str | None:
    """Drop prose lines before the JSON, so an example inside them is not
    taken for the answer."""
    if body is None or body[:1] in "{[":
        return body
    match = _JSON_LINE_START_RE.search(body)
    return body[match.start() :].strip() if match else body


_VALID_JSON_ESCAPES = set('"\\/bfnrtu')


def _escape_lone_backslashes(text: str) -> str:
    """Escape backslashes that aren't part of a valid JSON escape sequence.

    Models like DeepSeek mention PHP namespaces (``\\App\\Models``) or Windows
    paths in summaries and emit the backslashes unescaped, so json.loads bails
    with "Invalid \\escape". We walk string literals and double any backslash
    that doesn't start a real escape, consuming valid escapes as pairs so an
    escaped quote is never mistaken for a string boundary.
    """
    out: list[str] = []
    in_string = False
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if not in_string:
            if ch == '"':
                in_string = True
            out.append(ch)
            i += 1
        elif ch == "\\":
            nxt = text[i + 1] if i + 1 < n else ""
            if nxt in _VALID_JSON_ESCAPES and (nxt != "u" or _is_hex4(text, i + 2)):
                out.append(ch + nxt)
                i += 2
            else:
                out.append("\\\\")
                i += 1
        else:
            if ch == '"':
                in_string = False
            out.append(ch)
            i += 1
    return "".join(out)


_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def _is_hex4(text: str, at: int) -> bool:
    """True if four hex digits start at ``at`` (a real unicode escape)."""
    return len(text) >= at + 4 and all(c in _HEX_DIGITS for c in text[at : at + 4])
