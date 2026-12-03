"""Custom exception hierarchy for Mira."""

from __future__ import annotations

import json
import re

# Import directly from the module, not the mira.llm package, to avoid a
# circular import: mira.llm.__init__ imports mira.config which imports
# mira.exceptions.
from mira.error_messages import get_error_message


class MiraError(Exception):
    """Base exception for all Mira errors."""

    @property
    def safe_message(self) -> str:
        """User-safe error message without sensitive details."""
        return str(self)


class ConfigError(MiraError):
    """Error loading or validating configuration."""


class DiffParseError(MiraError):
    """Error parsing a diff/patch."""


# What the page may show of an error body. A value that could be a credential
# a gateway echoed (mixed case, digits, dashes) never matches: a parameter
# path is lower-case words and indexes, a code or type lower-case words.
_PARAM_RE = re.compile(r"^[a-z_]+(?:\.(?:[a-z_]+|\d{1,4}))*$")
_WORD_RE = re.compile(r"^[a-z]+(?:_[a-z]+)*$")


def _api_detail(body: object) -> str | None:
    """``param: temperature`` or ``code: unsupported_value`` from an API error body."""
    if not isinstance(body, str) or not body.lstrip().startswith("{"):
        return None
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        return None
    error = data.get("error") if isinstance(data, dict) else None
    if not isinstance(error, dict):
        return None
    for key, pattern in (("param", _PARAM_RE), ("code", _WORD_RE), ("type", _WORD_RE)):
        value = error.get(key)
        if isinstance(value, str) and len(value) <= 60 and pattern.match(value):
            return f"{key}: {value}"
    return None


# Phrases providers use for an exhausted quota, a throttled key or a bad key.
# Only the matching hint is kept; the body itself never leaves the exception.
_BODY_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "quota",
        (
            "insufficient_quota",
            "exceeded your current quota",
            "quota exceeded",
            "credit balance",
            "insufficient credit",
            "insufficient_balance",
            "billing",
        ),
    ),
    ("rate_limit", ("rate limit", "rate_limit", "too many requests")),
    (
        "auth",
        (
            "invalid api key",
            "invalid_api_key",
            "incorrect api key",
            "invalid x-api-key",
            "authentication_error",
            "unauthorized",
        ),
    ),
)


def body_hint(body: object) -> str | None:
    """``quota``, ``rate_limit`` or ``auth`` when an error body says so, else None.

    Returns a fixed label, never any of the body's text.
    """
    if not isinstance(body, str):
        return None
    text = body[:4000].lower()
    for hint, phrases in _BODY_HINTS:
        if any(phrase in text for phrase in phrases):
            return hint
    return None


def api_identifiers(body: object) -> dict[str, str]:
    """Every ``code`` / ``type`` of an API error body that is a bare identifier.

    ``_api_detail`` keeps only the first field that passes; a caller that
    filters against a list of public names needs to see both.
    """
    if not isinstance(body, str) or not body.lstrip().startswith("{"):
        return {}
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        return {}
    error = data.get("error") if isinstance(data, dict) else None
    if not isinstance(error, dict):
        return {}
    out: dict[str, str] = {}
    for key in ("code", "type"):
        value = error.get(key)
        if isinstance(value, str) and len(value) <= 60 and _WORD_RE.match(value):
            out[key] = value
    return out


def refused_param(body: object) -> str | None:
    """The request field an API error body says was refused, if it says so."""
    detail = _api_detail(body)
    return detail[len("param: ") :] if detail and detail.startswith("param: ") else None


class LLMError(MiraError):
    """Error communicating with an LLM provider.

    Constructed from the centralized error catalog in
    ``mira.error_messages`` — never from an ad-hoc f-string. The catalog
    holds both the full template (with model names, internal errors) and a
    safe template (user-facing). ``safe_message`` returns the safe variant.

    Use the ``code`` parameter to select the error type, and pass template
    variables as keyword args::

        raise LLMError("tool_call_failed", model="glm-5.2", error=primary_err)
    """

    def __init__(self, code: str, **kwargs: object) -> None:
        self._code = code
        # The HTTP status of an API error, for callers that sort failures
        # without reading the message (which can carry a response body).
        status = kwargs.get("status")
        self.status = status if isinstance(status, int) else None
        # The field an API error names (its ``param``, ``code`` or ``type``),
        # read from the error JSON and kept only when it is a bare
        # identifier: never the error text, which can echo a key or a prompt.
        self.api_detail = _api_detail(kwargs.get("body"))
        # A fixed label (quota / rate_limit / auth) read from the body, for
        # sorting a failure without keeping the body.
        self.body_hint = body_hint(kwargs.get("body"))
        self.api_idents = api_identifiers(kwargs.get("body"))
        self._full, self._safe = get_error_message(code, **kwargs)
        super().__init__(self._full)

    @property
    def safe_message(self) -> str:
        """User-safe error message without model names or underlying errors."""
        return self._safe

    @property
    def code(self) -> str:
        """The error code from the catalog."""
        return self._code


class NonRetriableLLMError(LLMError):
    """LLM client error (4xx) that should not be retried."""


class StructuredOutputError(LLMError):
    """A successful LLM response that lacked the required structured tool call.

    This is a semantic failure, not a transport/API failure: retrying the same
    request unchanged will just reproduce the prose response. Callers that want
    another attempt must change the conversation (a corrective instruction) or
    try the configured fallback model.
    """


class ResponseParseError(MiraError):
    """Error parsing or validating LLM response."""


class ProviderError(MiraError):
    """Error communicating with a code hosting provider (GitHub, etc.)."""


class RevisionChanged(ProviderError):
    """The PR's head or target moved while its review inputs were being read."""


class WebhookError(MiraError):
    """Error processing a webhook event."""
