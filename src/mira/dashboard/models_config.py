"""Model resolution — reads from DB settings first, falls back to config.

Model lists, pricing, and capabilities all come from
``src/mira/llm/models.json`` via ``mira.llm.registry``. Add or remove a
model there; this file picks it up automatically.
"""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import logging
import os
from typing import Literal, NamedTuple
from urllib.parse import urlsplit

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from pydantic import SecretStr, TypeAdapter, ValidationError

from mira.config import (
    _ENV_NAME_RE,
    FallbackModelConfig,
    IndexingTemperature,
    LLMConfig,
    deployment_llm_config,
)
from mira.llm import registry
from mira.llm.endpoint_guard import blocked_host

logger = logging.getLogger(__name__)
_INDEXING_TEMPERATURE: TypeAdapter[IndexingTemperature] = TypeAdapter(IndexingTemperature)


def resolve_indexing_temperature(
    config: LLMConfig, db_value: str | None = None
) -> tuple[IndexingTemperature, Literal["dashboard", "config"]]:
    """Resolve a validated indexing temperature: DB → config → 0.0."""
    if db_value:
        try:
            return _INDEXING_TEMPERATURE.validate_json(db_value), "dashboard"
        except ValidationError:
            logger.warning(
                "Invalid saved indexing_temperature. Using deployment config. "
                "Clear the override in Models settings."
            )
    return config.indexing_temperature, "config"


MODEL_PRICING: dict[str, tuple[float, float]] = {
    model_id: registry.pricing(model_id) for model_id in registry.all_models()
}

# Thinking-mode options for the review model. "off" disables extended thinking
# (today's behavior); low/medium/high/xhigh map to the provider's unified
# ``reasoning.effort``; "max" is a top level remapped per provider (OpenRouter
# sends it as "xhigh"). Single source for the dashboard dropdown and validation.
THINKING_MODES: list[dict[str, str]] = [
    {"value": "off", "label": "Off"},
    {"value": "low", "label": "Low"},
    {"value": "medium", "label": "Medium"},
    {"value": "high", "label": "High"},
    {"value": "xhigh", "label": "XHigh"},
    # Top "max" level (sent as "xhigh" on OpenRouter, which rejects "max").
    # Sits above "xhigh". Not every provider supports it.
    {"value": "max", "label": "Max"},
]
THINKING_MODE_VALUES = {m["value"] for m in THINKING_MODES}

# API-protocol options for the Models page. Single source for the dropdown
# and validation, mirroring THINKING_MODES.
API_STYLES: list[dict[str, str]] = [
    {"value": "chat", "label": "Chat Completions"},
    {"value": "responses", "label": "Responses API"},
]
API_STYLE_VALUES = {m["value"] for m in API_STYLES}


# Backup-model protocols offered on the Models page.
FALLBACK_API_STYLES: list[dict[str, str]] = [
    {"value": "chat", "label": "OpenAI-compatible (Chat Completions)"},
    {"value": "responses", "label": "OpenAI-compatible (Responses API)"},
    {"value": "anthropic", "label": "Claude-compatible (Anthropic Messages API)"},
]
_FALLBACKS: TypeAdapter[list[FallbackModelConfig]] = TypeAdapter(list[FallbackModelConfig])
# Environment variable listing extra endpoints the dashboard may use as
# backups: entries separated by commas or whitespace, each
# `https://host[:port][/path]=KEY_VARIABLE` (no `=KEY` for a keyless one).
# A bare origin approves every path on that host; a URL with a path approves
# only that base URL.
FALLBACK_ENDPOINTS_ENV = "MIRA_FALLBACK_ENDPOINTS"


class ApprovedEndpoint(NamedTuple):
    """One endpoint the deployment approved for backups.

    ``url`` is a normalized base URL. With ``any_path`` it is an origin and
    covers every path on it (an explicit opt-in in MIRA_FALLBACK_ENDPOINTS);
    otherwise only that exact base URL is covered.
    """

    url: str
    api_key_env: str
    any_path: bool = False


def _split_endpoint(url: str) -> tuple[str, str] | None:
    """(origin, path) of a usable endpoint URL, or None."""
    try:
        parsed = urlsplit(url.strip())
        host, port = parsed.hostname, parsed.port
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or not host:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if parsed.query or parsed.fragment or "?" in url or "#" in url:
        return None
    # Path parameters can select a different upstream on some gateways.
    if ";" in parsed.path:
        return None
    if ":" in host:
        host = f"[{host}]"
    default = 443 if parsed.scheme == "https" else 80
    origin = f"{parsed.scheme}://{host}" + (f":{port}" if port and port != default else "")
    return origin, parsed.path.rstrip("/")


def endpoint_origin(url: str) -> str | None:
    """``scheme://host[:port]``, lower-cased, default port dropped; None if unusable."""
    split = _split_endpoint(url)
    return split[0] if split else None


def normalize_endpoint(url: str) -> str | None:
    """Origin plus path without a trailing slash; None if unusable."""
    split = _split_endpoint(url)
    return split[0] + split[1] if split else None


# Primary providers that do not send requests to `base_url`.
_NON_HTTP_PROVIDERS = frozenset({"bedrock", "codex-cli", "codex_cli", "codex"})


def approved_fallback_endpoints(config: LLMConfig | None = None) -> list[ApprovedEndpoint]:
    """Endpoints the deployment approved for backups, each with its key variable.

    The dashboard is a web form, so it must not be able to aim a server-side
    request (with a server-held key) at a host of its choosing: an internal
    service, a cloud metadata address, or a host that would receive a key
    meant for another provider. Only endpoints the deployment itself names are
    allowed: the primary endpoint (when the primary provider uses it), the
    `llm.fallbacks` in mira.yaml, and the entries of ``MIRA_FALLBACK_ENDPOINTS``.

    ``config`` defaults to the deployment's own LLM settings, never a
    repository overlay, so a repository can neither grant nor withdraw an
    approval.
    """
    if config is None:
        config = deployment_llm_config()
    pairs: list[ApprovedEndpoint] = []
    configured = [(b.base_url, b.api_key_env) for b in config.fallbacks]
    if config.provider not in _NON_HTTP_PROVIDERS:
        configured.insert(0, (config.base_url, config.api_key_env))
    for url, key in configured:
        normalized = normalize_endpoint(url)
        if normalized:
            pairs.append(ApprovedEndpoint(normalized, key))
    raw = os.environ.get(FALLBACK_ENDPOINTS_ENV, "")
    for entry in raw.replace(",", " ").split():
        url, _, key = entry.partition("=")
        split = _split_endpoint(url)
        key = key.strip()
        if split is None or (key and not _ENV_NAME_RE.match(key)):
            logger.warning("Ignoring a malformed %s entry.", FALLBACK_ENDPOINTS_ENV)
            continue
        origin, path = split
        # A bare origin approves every path on it; a URL with a path, only that one.
        pairs.append(ApprovedEndpoint(origin + path, key, any_path=not path))
    return list(dict.fromkeys(pairs))


def fallback_approved(backup: FallbackModelConfig, approved: list[ApprovedEndpoint]) -> bool:
    split = _split_endpoint(backup.base_url)
    if split is None:
        return False
    origin, path = split
    return any(
        a.api_key_env == backup.api_key_env
        and (a.url == origin + path or (a.any_path and a.url == origin))
        for a in approved
    )


# Settings row holding the API keys admins typed for backup models: an
# encrypted JSON object {normalized base URL: key}. It is its own row so no
# settings dump or Models response ever carries it, and a key is bound to the
# base URL it was saved for: change the URL and the key is no longer used.
FALLBACK_KEYS_SETTING = "fallback_keys"

# Settings row bumped on every backup save. A save names the revision it
# loaded; a stale one is refused, so two admins never overwrite each other.
FALLBACK_REV_SETTING = "fallback_rev"

# Deployment secrets the key-encryption key may be derived from, in order.
# MIRA_SECRET_KEY is the dedicated one; the others are secrets every
# deployment already holds and never stores in the database.
_KEY_SECRET_ENVS = (
    "MIRA_SECRET_KEY",
    "MIRA_GITHUB_PRIVATE_KEY",
    "MIRA_WEBHOOK_SECRET",
    "MIRA_GITLAB_WEBHOOK_SECRET",
    "MIRA_FORGEJO_WEBHOOK_SECRET",
    "MIRA_BITBUCKET_WEBHOOK_SECRET",
    "MIRA_GITLAB_TOKEN",
    "MIRA_FORGEJO_TOKEN",
    "MIRA_BITBUCKET_TOKEN",
    "MIRA_GIT_TOKEN",
)


def dashboard_endpoint_allowed(url: str) -> bool:
    """Whether an admin may point a backup with its own (or no) key at ``url``.

    No server-held key goes there, so any usable http(s) endpoint is allowed
    except a link-local address or a cloud metadata host, which can hand out
    the server's own cloud credentials. The HTTP client checks the resolved
    address again when it connects (``mira.llm.endpoint_guard``).
    """
    if _split_endpoint(url) is None:
        return False
    return not blocked_host(urlsplit(url.strip()).hostname or "")


def key_transport_ok(url: str) -> bool:
    """Whether a saved key may be sent to ``url``: https, or this machine."""
    try:
        parsed = urlsplit(url.strip())
        host = (parsed.hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    if parsed.scheme == "https":
        return True
    if parsed.scheme != "http":
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _secret_material(name: str) -> str:
    """The secret an env variable holds; "" if unset or unreadable.

    ``MIRA_GITHUB_PRIVATE_KEY`` may name a PEM file as ``@path`` (as GitHub
    auth accepts): the file's contents are the secret, never the path.
    """
    value = os.environ.get(name, "").strip()
    if name == "MIRA_GITHUB_PRIVATE_KEY" and value.startswith("@"):
        try:
            with open(value[1:], encoding="utf-8") as fh:
                value = fh.read().strip()
        except (OSError, UnicodeDecodeError):
            return ""
    return value


def _key_cipher() -> tuple[Fernet, str] | None:
    """(cipher, key id) from the first deployment secret set, or None."""
    for name in _KEY_SECRET_ENVS:
        secret = _secret_material(name)
        if not secret:
            continue
        derived = HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=None,
            info=b"mira fallback keys v1",
        ).derive(secret.encode())
        kid = hashlib.sha256(derived).hexdigest()[:12]
        return Fernet(base64.urlsafe_b64encode(derived)), kid
    return None


def can_store_fallback_keys() -> bool:
    """Whether this deployment can encrypt a typed key (a secret is set)."""
    return _key_cipher() is not None


class FallbackKeys(NamedTuple):
    keys: dict[str, str]
    unreadable: bool  # a stored value exists but cannot be decrypted here


def read_fallback_keys(db_value: str | None) -> FallbackKeys:
    """Decrypt the stored backup keys."""
    if not db_value:
        return FallbackKeys({}, False)
    cipher = _key_cipher()
    try:
        box = json.loads(db_value)
        if not isinstance(box, dict) or box.get("v") != 1 or cipher is None:
            raise ValueError("unreadable")
        fernet, kid = cipher
        if box.get("kid") != kid:
            raise ValueError("other key")
        data = json.loads(fernet.decrypt(str(box.get("data", "")).encode()))
        if not isinstance(data, dict):
            raise ValueError("unreadable")
    except (ValueError, InvalidToken):
        logger.warning(
            "Saved backup model keys cannot be read with this deployment's secret. "
            "Enter the keys again in Models settings."
        )
        return FallbackKeys({}, True)
    keys = {k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, str) and v}
    return FallbackKeys(keys, False)


def load_fallback_keys(db_value: str | None) -> dict[str, str]:
    """The stored backup keys, {normalized base URL: key}; {} if unreadable."""
    return read_fallback_keys(db_value).keys


def dump_fallback_keys(keys: dict[str, str]) -> str:
    """Encrypt the backup keys for storage ("" when there are none).

    Raises RuntimeError when no deployment secret is set to encrypt with.
    """
    if not keys:
        return ""
    cipher = _key_cipher()
    if cipher is None:
        raise RuntimeError("no secret to encrypt backup keys with")
    fernet, kid = cipher
    token = fernet.encrypt(json.dumps(keys, sort_keys=True).encode()).decode()
    return json.dumps({"v": 1, "kid": kid, "data": token})


def stored_key_for(backup: FallbackModelConfig, keys: dict[str, str]) -> str | None:
    """The key an admin saved for this backup's base URL, if any."""
    if backup.api_key_env:
        return None
    normalized = normalize_endpoint(backup.base_url)
    return keys.get(normalized) if normalized else None


def dashboard_fallback_allowed(
    backup: FallbackModelConfig, approved: list[ApprovedEndpoint]
) -> bool:
    """A backup set on the Models page.

    With a key variable it reads a server-held key, so the endpoint must be
    one the deployment approved for that variable. Without one it sends only
    the key the admin typed for it (or none), so any endpoint the admin
    chose is allowed except a metadata or link-local address.
    """
    if backup.api_key_env:
        return fallback_approved(backup, approved)
    return dashboard_endpoint_allowed(backup.base_url)


def resolve_fallbacks(
    config: LLMConfig, db_value: str | None = None, db_keys: str | None = None
) -> tuple[list[FallbackModelConfig], Literal["dashboard", "config"]]:
    """Resolve the backup endpoints: DB → mira.yaml → none.

    A stored list (also an empty one, which turns backups off) is the admin's
    override; "" means "use mira.yaml". A stored value that no longer
    validates falls back to the config and says so in the log. Each stored
    backup without a key variable gets the key saved for its base URL.
    """
    if db_value:
        try:
            stored = _FALLBACKS.validate_json(db_value)
            approved = approved_fallback_endpoints()
            if all(dashboard_fallback_allowed(b, approved) for b in stored):
                keys = load_fallback_keys(db_keys)
                attached = []
                for b in stored:
                    key = stored_key_for(b, keys)
                    if key and not key_transport_ok(b.base_url):
                        key = None
                    update: dict = {"direct_connect": True}
                    if key:
                        update["api_key"] = SecretStr(key)
                    attached.append(b.model_copy(update=update))
                return attached, "dashboard"
            logger.warning(
                "Saved backup models name an endpoint the deployment has not approved. "
                "Using deployment config."
            )
        except ValidationError:
            logger.warning(
                "Invalid saved backup models. Using deployment config. "
                "Save the backup list again in Models settings."
            )
    return list(config.fallbacks), "config"


def dump_fallbacks(fallbacks: list[FallbackModelConfig]) -> str:
    return json.dumps([b.model_dump() for b in fallbacks])


def resolve_api_style(config: LLMConfig, db_value: str | None = None) -> str:
    """Resolve the API protocol: DB → config.api_style → "chat"."""
    if db_value and db_value in API_STYLE_VALUES:
        return db_value
    return config.api_style if config.api_style in API_STYLE_VALUES else "chat"


def estimate_indexing_cost(file_count: int, model: str) -> dict:
    """Estimate cost of indexing N files with the given model.

    Based on actual indexer behavior:
    - Files batched 5-at-a-time
    - Each batch uses ~4K input tokens (prompt + 5 file contents ~500 lines avg)
    - Each batch outputs ~2K tokens (summaries + symbols JSON)
    - Plus a directory summarization pass at the end (~1 call per 10 files)
    """
    if file_count == 0:
        return {"estimated_usd": 0.0, "input_tokens": 0, "output_tokens": 0}

    input_price, output_price = MODEL_PRICING.get(model, (3.00, 15.00))

    # File summarization batches
    batches = (file_count + 4) // 5  # ceil div
    # Estimate: 800 tokens per file input, 400 tokens per file output
    input_tokens = file_count * 800 + batches * 500  # +prompt overhead per batch
    output_tokens = file_count * 400

    # Directory summarization pass
    dir_batches = max(1, file_count // 10)
    input_tokens += dir_batches * 1500
    output_tokens += dir_batches * 300

    cost = (input_tokens / 1_000_000) * input_price + (output_tokens / 1_000_000) * output_price

    return {
        "estimated_usd": round(cost, 2),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


def get_indexing_model(config: LLMConfig, db_value: str | None = None) -> str:
    """Resolve the indexing model: DB → config.indexing_model → config.model."""
    if db_value:
        return db_value
    if config.indexing_model:
        return config.indexing_model
    return config.model


def get_review_model(config: LLMConfig, db_value: str | None = None) -> str:
    """Resolve the review model: DB → config.review_model → config.model."""
    if db_value:
        return db_value
    if config.review_model:
        return config.review_model
    return config.model


def get_security_model(
    config: LLMConfig,
    db_value: str | None = None,
    db_review_model: str | None = None,
) -> str:
    """Resolve the security-pass model: DB → config.security_model → review tier.

    The review-tier fallback includes the dashboard's review_model setting
    (``db_review_model``) — without it, an instance whose review model lives
    only in the DB silently falls all the way back to ``config.model``.

    Never falls back to ``indexing_model`` — the security sweep is the
    highest-stakes cheap pass, and silently downgrading it to the indexing
    tier trades security recall for indexing cost savings.
    """
    if db_value:
        return db_value
    if config.security_model:
        return config.security_model
    return get_review_model(config, db_review_model)


# Thinking effort used when neither the dashboard nor mira.yaml sets one. The
# published benchmark ran with it; "off" has to be chosen explicitly.
DEFAULT_REVIEW_REASONING_EFFORT = "medium"


def get_review_thinking_mode(config: LLMConfig, db_value: str | None = None) -> str | None:
    """Resolve the review thinking mode: DB → mira.yaml → the product default.

    A stored "" is unset and falls through; a stored "off" is the admin's
    explicit choice and wins over the config. "off" anywhere normalizes to
    None ("no reasoning"). The models form shows and round-trips the resolved
    mode, so it never writes an "off" the admin did not pick.
    """
    resolved = db_value or config.review_reasoning_effort or DEFAULT_REVIEW_REASONING_EFFORT
    if resolved == "off":
        return None
    return resolved


def llm_config_for(purpose: str, base: LLMConfig, *, use_dashboard: bool = True) -> LLMConfig:
    """Return an LLMConfig with the appropriate model set for the given purpose.

    Reads the DB setting first (via _app_db), falls back to config fields.
    Logs the effective model and where it came from, so a dashboard override
    shadowing mira.yaml is visible instead of silent (issue #124).
    """
    db_model: str | None = None
    db_thinking: str | None = None
    db_review: str | None = None
    db_style: str | None = None
    db_temperature: str | None = None
    db_fallbacks: str | None = None
    db_fallback_keys: str | None = None
    if use_dashboard:
        try:
            from mira.dashboard.api import _app_db

            if _app_db is not None:
                if purpose == "indexing":
                    db_model = _app_db.get_setting("indexing_model")
                    db_temperature = _app_db.get_setting("indexing_temperature")
                elif purpose == "review":
                    db_model = _app_db.get_setting("review_model")
                    db_thinking = _app_db.get_setting("review_thinking_mode")
                elif purpose == "security":
                    db_model = _app_db.get_setting("security_model")
                    db_thinking = _app_db.get_setting("review_thinking_mode")
                    db_review = _app_db.get_setting("review_model")
                db_style = _app_db.get_setting("api_style")
                # One read: a list and the keys of another save never mix.
                snap = _app_db.get_settings_many(["fallback_models", FALLBACK_KEYS_SETTING])
                db_fallbacks = snap["fallback_models"]
                db_fallback_keys = snap[FALLBACK_KEYS_SETTING]
        except Exception:
            pass  # DB not available — resolve from config fields alone

    # Thinking mode only applies to reviews; other purposes leave it off.
    thinking_mode: str | None = None
    resolved_style = resolve_api_style(base, db_style)
    fallbacks = resolve_fallbacks(base, db_fallbacks, db_fallback_keys)[0]
    if purpose == "indexing":
        resolved = get_indexing_model(base, db_model)
        config_model = base.indexing_model
    elif purpose == "security":
        resolved = get_security_model(base, db_model, db_review)
        config_model = base.security_model or base.review_model
        thinking_mode = get_review_thinking_mode(base, db_thinking)
    elif purpose == "review":
        resolved = get_review_model(base, db_model)
        config_model = base.review_model
        thinking_mode = get_review_thinking_mode(base, db_thinking)
    else:
        return base.model_copy(
            update={
                "reasoning_effort": None,
                "api_style": resolved_style,
                "fallbacks": fallbacks,
            }
        )

    source = "dashboard setting" if db_model else ("mira.yaml" if config_model else "default")
    logger.info("%s model: %s (source: %s)", purpose.capitalize(), resolved, source)
    return base.model_copy(
        update={
            "model": resolved,
            "reasoning_effort": thinking_mode,
            "api_style": resolved_style,
            "fallbacks": fallbacks,
            "indexing_temperature": (
                resolve_indexing_temperature(base, db_temperature)[0]
                if purpose == "indexing"
                else base.indexing_temperature
            ),
        }
    )
