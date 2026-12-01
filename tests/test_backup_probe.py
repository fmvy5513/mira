"""Tests for the Models page "Test connection" button on a backup model."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from mira.dashboard.backup_probe import MESSAGES, classify
from mira.dashboard.db import AppDatabase
from mira.exceptions import LLMError, NonRetriableLLMError

_TYPED = {
    "model": "gpt-x",
    "api_style": "chat",
    "base_url": "https://llm.example.com/v1",
    "api_key_env": "",
}
_KEY = "sk-typed-key-0123456789abcd"
_ENV_ROW = {
    "model": "claude-x",
    "api_style": "anthropic",
    "base_url": "https://api.anthropic.com",
    "api_key_env": "MIRA_FALLBACK_1_KEY",
}


def _wrapped(inner: BaseException) -> LLMError:
    """How a provider reports a failure: its own error with the cause chained."""
    try:
        try:
            raise inner
        except BaseException as exc:
            raise LLMError("completion_failed", model="m", error=exc) from exc
    except LLMError as outer:
        return outer


class TestClassify:
    @pytest.mark.parametrize(
        ("status", "result"),
        [
            (401, "auth"),
            (403, "auth"),
            (404, "not_found"),
            (429, "rate_limited"),
            (400, "rejected"),
            (500, "server_error"),
            (503, "server_error"),
        ],
    )
    def test_http_status(self, status, result):
        exc = _wrapped(NonRetriableLLMError("api_error", status=status, body="sk-secret echo"))
        assert classify(exc) == (result, status)

    def test_network_failures(self):
        from mira.llm.endpoint_guard import BlockedDestinationError, ProxyRefusedError

        assert classify(_wrapped(httpx.ReadTimeout("slow")))[0] == "timeout"
        assert classify(TimeoutError())[0] == "timeout"
        assert classify(_wrapped(httpx.ConnectError("refused")))[0] == "unreachable"
        try:
            try:
                raise BlockedDestinationError("no")
            except BlockedDestinationError as inner:
                raise httpx.ConnectError("no") from inner
        except httpx.ConnectError as exc:
            assert classify(_wrapped(exc))[0] == "blocked"
        assert classify(_wrapped(ProxyRefusedError("proxy")))[0] == "proxied"

    def test_codes(self):
        assert classify(LLMError("fallback_key_missing", model="m", api_key_env="X"))[0] == (
            "key_missing"
        )
        assert classify(LLMError("completion_blocked", protocol="chat"))[0] == "refused"
        assert classify(ValueError("odd"))[0] == "failed"

    def test_every_result_has_a_sentence(self):
        assert set(MESSAGES) >= {
            "ok",
            "refused",
            "key_missing",
            "auth",
            "not_found",
            "rate_limited",
            "rejected",
            "server_error",
            "timeout",
            "blocked",
            "proxied",
            "unreachable",
            "setup_failed",
            "failed",
        }


class _FakeProvider:
    def __init__(self, config, raises: BaseException | None = None):
        self.config = config
        self.raises = raises
        self.calls: list[list[dict]] = []

    async def complete(self, messages, json_mode=True, **kwargs):
        self.calls.append(messages)
        if self.raises is not None:
            raise self.raises
        return "OK"


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from fastapi import FastAPI

    from mira.config import MiraConfig
    from mira.dashboard import models_config
    from mira.dashboard.api import router

    monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))
    db = AppDatabase(url="", admin_password="admin")
    monkeypatch.setattr("mira.dashboard.api._app_db", db)

    async def _none(config):
        return None

    monkeypatch.setattr("mira.dashboard.model_catalog.fetch_catalog", _none)
    monkeypatch.setattr("mira.config.load_config", lambda *a, **kw: MiraConfig())
    for name in models_config._KEY_SECRET_ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MIRA_SECRET_KEY", "test-deployment-secret")
    monkeypatch.setenv("MIRA_FALLBACK_ENDPOINTS", "https://api.anthropic.com=MIRA_FALLBACK_1_KEY")

    application = FastAPI()
    application.state.admin = True

    @application.middleware("http")
    async def user(request, call_next):
        request.state.user = SimpleNamespace(is_admin=application.state.admin)
        return await call_next(request)

    application.include_router(router)
    return application


@pytest.fixture
def fake(monkeypatch):
    holder: dict = {"raises": None, "made": []}

    def create_backup(base, backup):
        provider = _FakeProvider(SimpleNamespace(base=base, backup=backup), holder["raises"])
        holder["made"].append(provider)
        return provider

    monkeypatch.setattr("mira.llm.fallback_chain.create_backup", create_backup)
    return holder


async def _call(app, method, path, payload=None):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test.invalid",
    ) as client:
        if method == "get":
            return await client.get(path)
        if method == "put":
            return await client.put(
                path, json={"indexing_model": "", "review_model": "", **payload}
            )
        return await client.post(path, json=payload)


async def _save(app, rows) -> str:
    response = await _call(app, "put", "/api/settings/models", {"fallbacks": rows})
    assert response.status_code == 200, response.text
    return (await _call(app, "get", "/api/settings/models")).json()["fallbacks_rev"]


class TestEndpoint:
    @pytest.mark.asyncio
    async def test_tests_the_saved_backup_with_its_saved_key(self, app, fake):
        rev = await _save(app, [_ENV_ROW, {**_TYPED, "api_key": _KEY}])
        response = await _call(
            app, "post", "/api/settings/models/test-fallback", {"index": 1, "rev": rev}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["ok"] is True and body["result"] == "ok"
        assert _KEY not in response.text
        (provider,) = fake["made"]
        assert provider.config.backup.model == "gpt-x"
        assert provider.config.backup.api_key.get_secret_value() == _KEY
        assert provider.config.backup.direct_connect is True
        # One attempt, short timeout.
        assert provider.config.base.max_retries == 1
        assert provider.config.base.request_timeout == 30
        assert len(provider.calls) == 1

    @pytest.mark.asyncio
    async def test_provider_error_text_never_reaches_the_page(self, app, fake):
        rev = await _save(app, [{**_TYPED, "api_key": _KEY}])
        fake["raises"] = _wrapped(
            NonRetriableLLMError("api_error", status=401, body=f"bad key {_KEY}")
        )
        response = await _call(
            app, "post", "/api/settings/models/test-fallback", {"index": 0, "rev": rev}
        )
        body = response.json()
        assert body == {
            "ok": False,
            "result": "auth",
            "message": MESSAGES["auth"],
            "latency_ms": body["latency_ms"],
            "http_status": 401,
        }
        assert _KEY not in response.text

    @pytest.mark.asyncio
    async def test_missing_server_variable_is_reported_without_a_call(self, app, fake, monkeypatch):
        monkeypatch.setenv("MIRA_FALLBACK_1_KEY", "set-for-the-save")
        rev = await _save(app, [_ENV_ROW])
        monkeypatch.delenv("MIRA_FALLBACK_1_KEY")
        response = await _call(
            app, "post", "/api/settings/models/test-fallback", {"index": 0, "rev": rev}
        )
        assert response.json()["result"] == "key_missing"
        assert fake["made"] == []

    @pytest.mark.asyncio
    async def test_stale_page_and_bad_index_are_refused(self, app, fake):
        rev = await _save(app, [{**_TYPED, "api_key": _KEY}])
        stale = await _call(
            app, "post", "/api/settings/models/test-fallback", {"index": 0, "rev": rev + "x"}
        )
        assert stale.status_code == 409
        missing = await _call(
            app, "post", "/api/settings/models/test-fallback", {"index": 3, "rev": rev}
        )
        assert missing.status_code == 404
        negative = await _call(
            app, "post", "/api/settings/models/test-fallback", {"index": -1, "rev": rev}
        )
        assert negative.status_code == 404
        assert fake["made"] == []

    @pytest.mark.asyncio
    async def test_admin_only(self, app, fake):
        rev = await _save(app, [{**_TYPED, "api_key": _KEY}])
        app.state.admin = False
        response = await _call(
            app, "post", "/api/settings/models/test-fallback", {"index": 0, "rev": rev}
        )
        assert response.status_code == 403
        assert fake["made"] == []
        assert "api_key" not in json.dumps(response.json())
