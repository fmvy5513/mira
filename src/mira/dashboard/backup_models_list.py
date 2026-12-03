"""List the models one backup endpoint offers, for the Models page dropdown.

The page sends the base URL and API style it shows, plus a key typed on the
page (or nothing). The key rules are the save rules:

- a typed key goes only to the typed base URL, over https (or this machine);
- with no typed key, the key SAVED FOR THIS BASE URL is used, so a saved key
  never reaches an address it was not saved for;
- a server variable is read only when the deployment approved it for this
  base URL.

The request runs through the endpoint guard like every LLM call. What comes
back is model ids and the same result codes as "Test connection", never the
provider's error text.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpx

from mira.dashboard.backup_probe import MESSAGES, classify
from mira.exceptions import NonRetriableLLMError
from mira.http_timeout import http_timeout

LIST_TIMEOUT_SECONDS = 15
MAX_MODELS = 500
# A model list is a few hundred KB at most; more is not a model list.
MAX_LIST_BYTES = 4_000_000
ANTHROPIC_VERSION = "2023-06-01"

# Where the list differs from "Test connection": the page then asks for the
# model name to be typed.
_LIST_MESSAGES = {
    **MESSAGES,
    "ok": "",
    "not_found": "This endpoint has no model list. Type the model name.",
    "no_models": "The endpoint listed no models. Type the model name.",
    "failed": "Mira could not read the model list.",
    "too_large": "The model list is too large to read. Type the model name.",
    "base_url_needed": (
        "To list models, use the API base URL (for example https://api.anthropic.com),"
        " not the /messages URL. Or type the model name."
    ),
}


@dataclass
class ModelList:
    ok: bool
    result: str
    message: str
    latency_ms: int
    http_status: int | None = None
    detail: str | None = None
    models: list[str] = field(default_factory=list)


def models_url(api_style: str, base_url: str) -> str | None:
    """``GET`` address of the model list for this endpoint.

    Always INSIDE the base URL: the key was given for that base URL (and a
    server variable approved for it), so nothing is stripped from it. An
    Anthropic base without ``/v1`` gets ``/v1/models``; any other base gets
    ``/models``.
    """
    base = base_url.strip().rstrip("/")
    path = urlsplit(base).path.rstrip("/")
    if api_style == "anthropic" and path.endswith("/messages"):
        # A full Messages URL: its model list is a sibling path the key was
        # not given for, and a child path is not a list.
        return None
    if api_style == "anthropic" and not path.endswith("/v1"):
        return f"{base}/v1/models"
    return f"{base}/models"


def model_ids(payload: object) -> list[str]:
    """Model ids from an OpenAI- or Anthropic-style list, sorted, de-duplicated."""
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return []
    ids = {
        str(m["id"]).strip()
        for m in data
        if isinstance(m, dict) and isinstance(m.get("id"), str) and m["id"].strip()
    }
    # Only ids a model field accepts (FallbackModelConfig: 1-200 characters).
    return sorted((i for i in ids if len(i) <= 200), key=str.lower)[:MAX_MODELS]


async def _read_bounded(
    client: httpx.AsyncClient, url: str, headers: dict, params: dict | None
) -> tuple[int, bytes | None]:
    """Status and body, holding at most MAX_LIST_BYTES (None: more than that).

    The body is asked for uncompressed and read in bounded chunks, so a
    small compressed answer cannot grow past the limit in memory.
    """
    async with client.stream(
        "GET", url, headers={**headers, "Accept-Encoding": "identity"}, params=params
    ) as resp:
        error = resp.status_code >= 400
        limit = 4000 if error else MAX_LIST_BYTES
        chunks: list[bytes] = []
        size = 0
        async for chunk in resp.aiter_bytes(chunk_size=65536):
            room = limit - size
            if len(chunk) > room:
                if not error:
                    return resp.status_code, None
                chunks.append(chunk[:room])
                break
            chunks.append(chunk)
            size += len(chunk)
        return resp.status_code, b"".join(chunks)


async def list_models(api_style: str, base_url: str, key: str, *, direct: bool = True) -> ModelList:
    from mira.llm.endpoint_guard import guarded

    started = time.monotonic()

    def done(result: str, **kw) -> ModelList:
        return ModelList(
            ok=result == "ok",
            result=result,
            message=_LIST_MESSAGES[result],
            latency_ms=int((time.monotonic() - started) * 1000),
            **kw,
        )

    headers: dict[str, str] = {}
    if api_style == "anthropic":
        headers["anthropic-version"] = ANTHROPIC_VERSION
        if key:
            headers["x-api-key"] = key
    elif key:
        headers["Authorization"] = f"Bearer {key}"
    url = models_url(api_style, base_url)
    if url is None:
        return done("base_url_needed")
    params = {"limit": "1000"} if api_style == "anthropic" else None
    try:
        async with guarded(
            httpx.AsyncClient(timeout=http_timeout(LIST_TIMEOUT_SECONDS), follow_redirects=False),
            direct=direct,
        ) as client:
            status, raw = await asyncio.wait_for(
                _read_bounded(client, url, headers, params),
                timeout=LIST_TIMEOUT_SECONDS + 5,
            )
        if raw is None:
            return done("too_large", http_status=status)
        if status >= 400:
            raise NonRetriableLLMError(
                "api_error", status=status, body=raw[:4000].decode("utf-8", "replace")
            )
        try:
            ids = model_ids(json.loads(raw))
        except (ValueError, RecursionError):
            ids = []
    except Exception as exc:
        result, status = classify(exc)
        # Only the status, never a provider field: a field can carry part of
        # the key that was sent.
        return done(result, http_status=status)
    if not ids:
        return done("no_models")
    return done("ok", models=ids)


def resolve_list_key(
    *,
    api_style: str,
    base_url: str,
    typed_key: str,
    api_key_env: str,
    use_saved_key: bool,
    saved_keys: dict[str, str],
) -> tuple[str, bool] | str:
    """The key to send and whether the request must connect directly.

    Returns an error sentence (str) when the request may not be sent.
    """
    from mira.config import FallbackModelConfig
    from mira.dashboard.models_config import (
        approved_fallback_endpoints,
        dashboard_endpoint_allowed,
        fallback_approved,
        key_transport_ok,
        normalize_endpoint,
    )

    url = normalize_endpoint(base_url)
    if url is None:
        return "Enter a base URL that starts with https:// or http://."
    if api_key_env:
        if typed_key:
            return "Enter an API key or name a server variable, not both."
        try:
            row = FallbackModelConfig.model_validate(
                {
                    "model": "x",
                    "api_style": api_style,
                    "base_url": base_url,
                    "api_key_env": api_key_env,
                }
            )
        except Exception:
            return "Enter a base URL that starts with https:// or http://."
        if not fallback_approved(row, approved_fallback_endpoints()):
            return "This server variable is not approved for this base URL."
        key = os.environ.get(api_key_env, "")
        if not key.strip():
            # As "Test connection" (key_missing): never list anonymously for
            # a backup that cannot run.
            return f"The server variable {api_key_env} is not set."
        # A deployment-approved endpoint: the proxy rules of mira.yaml apply.
        return key, False
    if not dashboard_endpoint_allowed(base_url):
        return "This base URL is not allowed (a link-local or cloud metadata address)."
    key = typed_key or (saved_keys.get(url, "") if use_saved_key else "")
    if key and not key_transport_ok(base_url):
        return "An API key is sent only over https (or to this machine). Use an https base URL."
    return key, True
