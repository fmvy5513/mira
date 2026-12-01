"""Tests for model override visibility and clearing (issue #124).

Covers:
- `llm_config_for` logging the effective model and its source.
- `set_models` accepting "" (inherit from config) and free-form model ids.
- `get_models` reporting the override source and the config-resolved models.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from mira.config import FallbackModelConfig, LLMConfig
from mira.dashboard.api import ModelsUpdate
from mira.dashboard.db import AppDatabase
from mira.dashboard.models_config import llm_config_for
from mira.dashboard.routers.admin import get_models, set_models


def _admin_req():
    from types import SimpleNamespace

    user = SimpleNamespace(is_admin=True)
    return SimpleNamespace(state=SimpleNamespace(user=user))


@pytest.fixture
def in_memory_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppDatabase:
    """Fresh per-test SQLite DB swapped in for the module-level `_app_db`."""
    monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))
    db = AppDatabase(url="", admin_password="admin")
    monkeypatch.setattr("mira.dashboard.api._app_db", db)
    return db


@pytest.fixture
def models_http_app(in_memory_db):
    from fastapi import FastAPI

    from mira.dashboard.api import router

    app = FastAPI()

    @app.middleware("http")
    async def admin_user(request, call_next):
        request.state.user = _admin_req().state.user
        return await call_next(request)

    app.include_router(router)
    return app


class TestEffectiveModelLogging:
    def test_dashboard_override_logged_as_source(
        self, in_memory_db: AppDatabase, caplog: pytest.LogCaptureFixture
    ):
        in_memory_db.set_setting("review_model", "custom/model-x")
        with caplog.at_level(logging.INFO, logger="mira.dashboard.models_config"):
            resolved = llm_config_for("review", LLMConfig(review_model="openai/gpt-5.1"))
        assert resolved.model == "custom/model-x"
        assert "Review model: custom/model-x (source: dashboard setting)" in caplog.text

    def test_config_model_logged_as_mira_yaml(
        self, in_memory_db: AppDatabase, caplog: pytest.LogCaptureFixture
    ):
        with caplog.at_level(logging.INFO, logger="mira.dashboard.models_config"):
            resolved = llm_config_for("review", LLMConfig(review_model="openai/gpt-5.1"))
        assert resolved.model == "openai/gpt-5.1"
        assert "Review model: openai/gpt-5.1 (source: mira.yaml)" in caplog.text

    def test_fallback_model_logged_as_default(
        self, in_memory_db: AppDatabase, caplog: pytest.LogCaptureFixture
    ):
        with caplog.at_level(logging.INFO, logger="mira.dashboard.models_config"):
            llm_config_for("indexing", LLMConfig(model="anthropic/claude-sonnet-4-6"))
        assert "Indexing model: anthropic/claude-sonnet-4-6 (source: default)" in caplog.text


class TestSetModelsInheritAndCustom:
    def test_empty_value_clears_override(self, in_memory_db: AppDatabase):
        in_memory_db.set_setting("review_model", "anthropic/claude-sonnet-4-6")
        body = ModelsUpdate(indexing_model="", review_model="")
        assert set_models(body, _admin_req()) == {"ok": True}
        assert in_memory_db.get_setting("review_model") == ""
        # Cleared override → config is authoritative again.
        cfg = LLMConfig(review_model="openai/gpt-5.1")
        assert llm_config_for("review", cfg).model == "openai/gpt-5.1"

    def test_non_registry_model_accepted(self, in_memory_db: AppDatabase):
        body = ModelsUpdate(
            indexing_model="local/llama-3.3-70b",
            review_model="openai/gpt-5.1-codex-mini",
        )
        assert set_models(body, _admin_req()) == {"ok": True}
        assert in_memory_db.get_setting("review_model") == "openai/gpt-5.1-codex-mini"
        assert llm_config_for("review", LLMConfig()).model == "openai/gpt-5.1-codex-mini"


class TestIndexingTemperatureSettings:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", [0, 0.4, "omit", None])
    async def test_http_policy_round_trip(
        self, in_memory_db, no_catalog_fetch, models_http_app, value
    ):
        import httpx

        in_memory_db.set_setting("indexing_temperature", '"omit"')
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=models_http_app), base_url="http://test.invalid"
        ) as client:
            response = await client.put(
                "/api/settings/models",
                json={"indexing_model": "", "review_model": "", "indexing_temperature": value},
            )
            assert response.status_code == 200
            resolved = (await client.get("/api/settings/models")).json()
        assert resolved["indexing_temperature"] == (0.0 if value is None else value)
        assert resolved["indexing_temperature_source"] == (
            "config" if value is None else "dashboard"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "literal",
        [
            "1e400",
            "-1e400",
            "NaN",
            "Infinity",
            "-Infinity",
            '{"nested":1e400}',
            "[1e400]",
            "-1",
            "true",
            '"0.5"',
        ],
    )
    async def test_http_validation_returns_serializable_errors_without_writes(
        self, in_memory_db, models_http_app, literal
    ):
        import httpx

        in_memory_db.set_setting("indexing_model", "original")
        in_memory_db.set_setting("indexing_temperature", '"omit"')
        body = (
            '{"indexing_model":"changed","review_model":"","indexing_temperature":' + literal + "}"
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=models_http_app, raise_app_exceptions=False),
            base_url="http://test.invalid",
        ) as client:
            response = await client.put(
                "/api/settings/models", content=body, headers={"Content-Type": "application/json"}
            )
        assert response.status_code == 422
        assert response.json()["detail"]
        assert in_memory_db.get_setting("indexing_model") == "original"
        assert in_memory_db.get_setting("indexing_temperature") == '"omit"'

    @pytest.mark.parametrize("stored", ["bad-json", "true", "-1", "NaN", '"0.5"', "null", "{}"])
    def test_invalid_saved_policy_uses_config_without_logging_value(self, stored, caplog):
        from mira.dashboard.models_config import resolve_indexing_temperature

        with caplog.at_level(logging.WARNING):
            value, source = resolve_indexing_temperature(
                LLMConfig(indexing_temperature=0.6), stored
            )
        assert (value, source) == (0.6, "config")
        assert caplog.messages == [
            "Invalid saved indexing_temperature. Using deployment config. "
            "Clear the override in Models settings."
        ]

    def test_non_admin_cannot_change_policy(self, in_memory_db):
        from fastapi import HTTPException

        request = _admin_req()
        request.state.user.is_admin = False
        with pytest.raises(HTTPException) as exc:
            set_models(
                ModelsUpdate(indexing_model="", review_model="", indexing_temperature="omit"),
                request,
            )
        assert exc.value.status_code == 403
        assert in_memory_db.get_setting("indexing_temperature") is None

    @pytest.mark.parametrize("value", [0, 0.4, "omit"])
    def test_saved_policy_overrides_config_only_for_indexing(self, in_memory_db, value):
        body = ModelsUpdate(
            indexing_model="",
            review_model="",
            indexing_temperature=value,
            review_thinking_mode="low",
        )
        set_models(body, _admin_req())
        saved = in_memory_db.get_setting("indexing_temperature")
        assert saved is not None
        assert json.loads(saved) == value
        config = LLMConfig(indexing_temperature=0.8, review_reasoning_effort="low")
        indexing = llm_config_for("indexing", config)
        assert indexing.indexing_temperature == value
        assert indexing.temperature == 0.2
        assert indexing.reasoning_effort is None
        review = llm_config_for("review", config)
        assert review.temperature == 0.2
        assert review.reasoning_effort == "low"
        assert config.indexing_temperature == 0.8

    def test_missing_field_preserves_saved_policy(self, in_memory_db):
        in_memory_db.set_setting("indexing_temperature", '"omit"')
        set_models(ModelsUpdate(indexing_model="", review_model=""), _admin_req())
        assert in_memory_db.get_setting("indexing_temperature") == '"omit"'

    def test_explicit_null_clears_override(self, in_memory_db):
        in_memory_db.set_setting("indexing_temperature", '"omit"')
        set_models(
            ModelsUpdate(indexing_model="", review_model="", indexing_temperature=None),
            _admin_req(),
        )
        assert in_memory_db.get_setting("indexing_temperature") == ""
        assert (
            llm_config_for("indexing", LLMConfig(indexing_temperature=0.6)).indexing_temperature
            == 0.6
        )

    @pytest.mark.parametrize("value", [-1, True, "0.5", "default", float("nan"), float("inf")])
    def test_invalid_policy_rejected_before_any_writes(self, in_memory_db, value):
        in_memory_db.set_setting("indexing_model", "original")
        with pytest.raises(ValueError):
            set_models(
                ModelsUpdate(indexing_model="changed", review_model="", indexing_temperature=value),
                _admin_req(),
            )
        assert in_memory_db.get_setting("indexing_model") == "original"

    @pytest.mark.asyncio
    async def test_get_reports_effective_config_and_source(self, in_memory_db, no_catalog_fetch):
        in_memory_db.set_setting("indexing_temperature", '"omit"')
        response = (await get_models(_admin_req())).model_dump()
        assert response.get("indexing_temperature") == "omit"
        assert response.get("config_indexing_temperature") == 0.0
        assert response.get("indexing_temperature_source") == "dashboard"


@pytest.fixture
def no_catalog_fetch(monkeypatch: pytest.MonkeyPatch):
    """Keep get_models off the network and hermetic — default config,
    static registry options only (a developer's env/mira.yaml must not
    leak into assertions)."""
    from mira.config import MiraConfig

    async def _none(config):
        return None

    monkeypatch.setattr("mira.dashboard.model_catalog.fetch_catalog", _none)
    monkeypatch.setattr("mira.config.load_config", lambda *a, **kw: MiraConfig())


class TestGetModelsSource:
    @pytest.mark.asyncio
    async def test_reports_dashboard_source_and_config_target(
        self, in_memory_db: AppDatabase, no_catalog_fetch
    ):
        in_memory_db.set_setting("review_model", "custom/model-x")
        resp = await get_models(_admin_req())
        assert resp.review_source == "dashboard"
        assert resp.review_model == "custom/model-x"
        assert resp.indexing_source == "config"
        # The inherit target ignores the override.
        assert resp.config_review_model != "custom/model-x"

    @pytest.mark.asyncio
    async def test_reports_config_source_without_override(
        self, in_memory_db: AppDatabase, no_catalog_fetch
    ):
        resp = await get_models(_admin_req())
        assert resp.review_source == "config"
        assert resp.indexing_source == "config"
        assert resp.review_model == resp.config_review_model
        assert resp.backend == "openrouter"


class TestFallbackSettings:
    _ONE = {
        "model": "claude-x",
        "api_style": "anthropic",
        "base_url": "https://api.anthropic.com",
        "api_key_env": "MIRA_FALLBACK_1_KEY",
    }

    @pytest.fixture(autouse=True)
    def _approved(self, monkeypatch):
        from mira.dashboard import models_config

        for name in models_config._KEY_SECRET_ENVS:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("MIRA_SECRET_KEY", "test-deployment-secret")
        monkeypatch.setenv(
            "MIRA_FALLBACK_ENDPOINTS",
            "https://api.anthropic.com=MIRA_FALLBACK_1_KEY, http://llm-gateway:4000",
        )

    async def _put(self, app, payload):
        import httpx

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test.invalid",
        ) as client:
            response = await client.put(
                "/api/settings/models",
                json={"indexing_model": "", "review_model": "", **payload},
            )
            current = (await client.get("/api/settings/models")).json()
        return response, current

    @pytest.mark.asyncio
    async def test_save_and_read_back_without_key_value(
        self, in_memory_db, no_catalog_fetch, models_http_app, monkeypatch
    ):
        monkeypatch.setenv("MIRA_FALLBACK_1_KEY", "secret-value")
        response, current = await self._put(models_http_app, {"fallbacks": [self._ONE]})
        assert response.status_code == 200
        assert current["fallbacks_source"] == "dashboard"
        assert current["fallbacks"] == [
            {**self._ONE, "key_set": True, "key_source": "env", "key_hint": ""}
        ]
        assert "secret-value" not in json.dumps(current)
        assert current["max_fallbacks"] == 3
        resolved = llm_config_for("review", LLMConfig())
        assert [b.model for b in resolved.fallbacks] == ["claude-x"]

    @pytest.mark.asyncio
    async def test_omitted_leaves_unchanged_null_clears(
        self, in_memory_db, no_catalog_fetch, models_http_app
    ):
        await self._put(models_http_app, {"fallbacks": [self._ONE]})
        _, current = await self._put(models_http_app, {})
        assert current["fallbacks_source"] == "dashboard"
        _, current = await self._put(models_http_app, {"fallbacks": None})
        assert current["fallbacks_source"] == "config"
        assert current["fallbacks"] == []

    @pytest.mark.asyncio
    async def test_empty_list_turns_backups_off(
        self, in_memory_db, no_catalog_fetch, models_http_app
    ):
        _, current = await self._put(models_http_app, {"fallbacks": []})
        assert current["fallbacks_source"] == "dashboard"
        assert llm_config_for("review", LLMConfig()).fallbacks == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "patch",
        [
            # A server-held key approved for one host must not go to another.
            {"api_key_env": "DATABASE_URL"},
            {"api_key_env": "OPENROUTER_API_KEY"},
            {"base_url": "https://evil.example.com"},
            # The approved gateway, but with a key it was not approved with.
            {"base_url": "http://llm-gateway:4000", "api_key_env": "MIRA_FALLBACK_1_KEY"},
        ],
    )
    async def test_refuses_unapproved_endpoints_without_writes(
        self, in_memory_db, no_catalog_fetch, models_http_app, patch
    ):
        in_memory_db.set_setting("review_model", "original")
        response, _ = await self._put(
            models_http_app,
            {"review_model": "changed", "fallbacks": [{**self._ONE, **patch}]},
        )
        assert response.status_code == 400
        assert "server variable is not approved" in response.text
        assert in_memory_db.get_setting("review_model") == "original"
        assert not in_memory_db.get_setting("fallback_models")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "url",
        [
            "http://169.254.169.254/latest",
            "http://[fe80::1]/v1",
            "https://metadata.google.internal/v1",
            "http://[::ffff:169.254.169.254]/v1",
        ],
    )
    async def test_refuses_metadata_addresses_for_typed_keys(
        self, in_memory_db, no_catalog_fetch, models_http_app, url
    ):
        row = {"model": "m", "base_url": url, "api_key_env": "", "api_key": "sk-test-key-123456"}
        response, _ = await self._put(models_http_app, {"fallbacks": [row]})
        assert response.status_code == 400
        assert "not allowed" in response.text
        assert not in_memory_db.get_setting("fallback_models")
        assert not in_memory_db.get_setting("fallback_keys")

    _TYPED = {
        "model": "gpt-x",
        "api_style": "chat",
        "base_url": "https://llm.example.com/v1",
        "api_key_env": "",
    }
    _KEY = "sk-typed-key-0123456789abcd"

    @pytest.mark.asyncio
    async def test_typed_key_is_saved_used_and_never_shown(
        self, in_memory_db, no_catalog_fetch, models_http_app, monkeypatch
    ):
        monkeypatch.delenv("MIRA_FALLBACK_ENDPOINTS")
        response, current = await self._put(
            models_http_app, {"fallbacks": [{**self._TYPED, "api_key": self._KEY}]}
        )
        assert response.status_code == 200
        assert self._KEY not in response.text
        assert self._KEY not in json.dumps(current)
        assert current["fallbacks"] == [
            {**self._TYPED, "key_set": True, "key_source": "stored", "key_hint": "…abcd"}
        ]
        resolved = llm_config_for("review", LLMConfig())
        assert resolved.fallbacks[0].api_key.get_secret_value() == self._KEY
        # The key is never part of a dump of the config or the stored list.
        assert self._KEY not in json.dumps(resolved.model_dump())
        assert self._KEY not in in_memory_db.get_setting("fallback_models")

    @pytest.mark.asyncio
    async def test_blank_key_keeps_the_saved_one_clear_key_removes_it(
        self, in_memory_db, no_catalog_fetch, models_http_app
    ):
        await self._put(models_http_app, {"fallbacks": [{**self._TYPED, "api_key": self._KEY}]})
        _, current = await self._put(
            models_http_app, {"fallbacks": [{**self._TYPED, "api_key": ""}]}
        )
        assert current["fallbacks"][0]["key_source"] == "stored"
        _, current = await self._put(
            models_http_app, {"fallbacks": [{**self._TYPED, "clear_key": True}]}
        )
        assert current["fallbacks"][0]["key_source"] == "none"
        assert not in_memory_db.get_setting("fallback_keys")

    @pytest.mark.asyncio
    async def test_key_is_bound_to_its_base_url(
        self, in_memory_db, no_catalog_fetch, models_http_app
    ):
        await self._put(models_http_app, {"fallbacks": [{**self._TYPED, "api_key": self._KEY}]})
        moved = {**self._TYPED, "base_url": "https://other.example.com/v1"}
        _, current = await self._put(models_http_app, {"fallbacks": [moved]})
        assert current["fallbacks"][0]["key_source"] == "none"
        assert self._KEY not in (in_memory_db.get_setting("fallback_keys") or "")
        # Moving back does not bring the old key back either.
        _, current = await self._put(models_http_app, {"fallbacks": [self._TYPED]})
        assert current["fallbacks"][0]["key_source"] == "none"

    @pytest.mark.asyncio
    async def test_removing_backups_removes_their_keys(
        self, in_memory_db, no_catalog_fetch, models_http_app
    ):
        await self._put(models_http_app, {"fallbacks": [{**self._TYPED, "api_key": self._KEY}]})
        await self._put(models_http_app, {"fallbacks": None})
        assert not in_memory_db.get_setting("fallback_keys")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "row, needle",
        [
            ({"api_key": "has space"}, "printable"),
            ({"api_key": "bad\nline"}, "printable"),
            ({"api_key": "x" * 1001}, "printable"),
            ({"api_key": "sk-abc", "api_key_env": "MIRA_FALLBACK_1_KEY"}, "not both"),
        ],
    )
    async def test_refuses_unusable_keys_without_echo(
        self, in_memory_db, no_catalog_fetch, models_http_app, row, needle
    ):
        response, _ = await self._put(models_http_app, {"fallbacks": [{**self._TYPED, **row}]})
        assert response.status_code == 400
        assert needle in response.text
        assert row["api_key"] not in response.text
        assert not in_memory_db.get_setting("fallback_keys")

    @pytest.mark.asyncio
    async def test_two_keys_for_one_base_url_are_refused(
        self, in_memory_db, no_catalog_fetch, models_http_app
    ):
        response, _ = await self._put(
            models_http_app,
            {
                "fallbacks": [
                    {**self._TYPED, "api_key": self._KEY},
                    {**self._TYPED, "model": "other", "api_key": self._KEY + "x"},
                ]
            },
        )
        assert response.status_code == 400
        assert "share one key" in response.text
        assert self._KEY not in response.text

    async def _put_raw(self, app, payload, *, admin=True):

        return await self._client_call(app, "put", payload, admin=admin)

    async def _client_call(self, app, method, payload=None, *, admin=True):
        import httpx
        from fastapi import FastAPI

        from mira.dashboard.api import router

        if not admin:
            app = FastAPI()

            @app.middleware("http")
            async def viewer(request, call_next):
                user = _admin_req().state.user
                user.is_admin = False
                request.state.user = user
                return await call_next(request)

            app.include_router(router)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test.invalid",
        ) as client:
            if method == "get":
                return await client.get("/api/settings/models")
            return await client.put(
                "/api/settings/models",
                json={"indexing_model": "", "review_model": "", **payload},
            )

    @pytest.mark.asyncio
    async def test_rotate_on_one_row_while_the_other_is_blank(
        self, in_memory_db, no_catalog_fetch, models_http_app
    ):
        other = {**self._TYPED, "model": "other"}
        await self._put(
            models_http_app,
            {"fallbacks": [{**self._TYPED, "api_key": self._KEY}, other]},
        )
        new = self._KEY + "NEW"
        response, current = await self._put(
            models_http_app, {"fallbacks": [{**self._TYPED, "api_key": new}, other]}
        )
        assert response.status_code == 200
        resolved = llm_config_for("review", LLMConfig())
        assert [f.api_key.get_secret_value() for f in resolved.fallbacks] == [new, new]
        # Removing on one row while the other is blank removes it for both.
        response, current = await self._put(
            models_http_app, {"fallbacks": [other, {**self._TYPED, "clear_key": True}]}
        )
        assert response.status_code == 200
        assert [f["key_source"] for f in current["fallbacks"]] == ["none", "none"]
        assert not in_memory_db.get_setting("fallback_keys")

    @pytest.mark.asyncio
    async def test_key_plus_clear_on_one_base_url_is_refused(
        self, in_memory_db, no_catalog_fetch, models_http_app
    ):
        response, _ = await self._put(
            models_http_app,
            {
                "fallbacks": [
                    {**self._TYPED, "api_key": self._KEY},
                    {**self._TYPED, "model": "other", "clear_key": True},
                ]
            },
        )
        assert response.status_code == 400
        assert "share one key" in response.text

    @pytest.mark.asyncio
    async def test_stored_keys_are_encrypted(self, in_memory_db, no_catalog_fetch, models_http_app):
        await self._put(models_http_app, {"fallbacks": [{**self._TYPED, "api_key": self._KEY}]})
        raw = in_memory_db.get_setting("fallback_keys")
        assert raw and self._KEY not in raw and "llm.example.com" not in raw

    @pytest.mark.asyncio
    async def test_other_secret_cannot_read_keys_and_says_so(
        self, in_memory_db, no_catalog_fetch, models_http_app, monkeypatch
    ):
        await self._put(models_http_app, {"fallbacks": [{**self._TYPED, "api_key": self._KEY}]})
        monkeypatch.setenv("MIRA_SECRET_KEY", "a-different-secret")
        current = (await self._client_call(models_http_app, "get")).json()
        assert current["fallback_keys_unreadable"] is True
        assert current["fallbacks"][0]["key_source"] == "none"
        assert not llm_config_for("review", LLMConfig()).fallbacks[0].api_key

    @pytest.mark.asyncio
    async def test_no_secret_refuses_a_typed_key(
        self, in_memory_db, no_catalog_fetch, models_http_app, monkeypatch
    ):
        monkeypatch.delenv("MIRA_SECRET_KEY")
        response, _ = await self._put(
            models_http_app, {"fallbacks": [{**self._TYPED, "api_key": self._KEY}]}
        )
        assert response.status_code == 400
        assert "MIRA_SECRET_KEY" in response.text
        assert not in_memory_db.get_setting("fallback_keys")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "url, ok",
        [
            ("http://llm.example.com/v1", False),
            ("http://10.0.0.5:4000/v1", False),
            ("http://127.0.0.1:4000/v1", True),
            ("http://localhost:4000/v1", True),
        ],
    )
    async def test_key_needs_https_except_loopback(
        self, in_memory_db, no_catalog_fetch, models_http_app, url, ok
    ):
        response, _ = await self._put(
            models_http_app,
            {"fallbacks": [{**self._TYPED, "base_url": url, "api_key": self._KEY}]},
        )
        assert (response.status_code == 200) is ok
        if not ok:
            assert "https" in response.text

    @pytest.mark.asyncio
    async def test_key_hint_is_for_admins_only(
        self, in_memory_db, no_catalog_fetch, models_http_app
    ):
        await self._put(models_http_app, {"fallbacks": [{**self._TYPED, "api_key": self._KEY}]})
        viewer = (await self._client_call(models_http_app, "get", admin=False)).json()
        assert viewer["fallbacks"][0]["key_source"] == "stored"
        assert viewer["fallbacks"][0]["key_hint"] == ""

    @pytest.mark.asyncio
    async def test_a_non_list_is_refused_without_echoing_the_key(
        self, in_memory_db, no_catalog_fetch, models_http_app
    ):
        response = await self._put_raw(
            models_http_app, {"fallbacks": {**self._TYPED, "api_key": self._KEY}}
        )
        assert response.status_code == 400
        assert self._KEY not in response.text

    @pytest.mark.asyncio
    async def test_stale_revision_is_refused(self, in_memory_db, no_catalog_fetch, models_http_app):
        loaded = (await self._client_call(models_http_app, "get")).json()["fallbacks_rev"]
        first = await self._put_raw(
            models_http_app,
            {"fallbacks": [{**self._TYPED, "api_key": self._KEY}], "fallbacks_rev": loaded},
        )
        assert first.status_code == 200
        # A second admin who loaded the page before that save.
        second = await self._put_raw(models_http_app, {"fallbacks": [], "fallbacks_rev": loaded})
        assert second.status_code == 409
        assert in_memory_db.get_setting("fallback_models") != "[]"

    @pytest.mark.asyncio
    async def test_save_returns_its_own_revision(
        self, in_memory_db, no_catalog_fetch, models_http_app
    ):
        loaded = (await self._client_call(models_http_app, "get")).json()["fallbacks_rev"]
        first = await self._put_raw(models_http_app, {"fallbacks": [], "fallbacks_rev": loaded})
        rev = first.json()["fallbacks_rev"]
        assert rev and rev != loaded
        # The page saves again with the revision its own save returned.
        again = await self._put_raw(models_http_app, {"fallbacks": [], "fallbacks_rev": rev})
        assert again.status_code == 200
        plain = await self._put_raw(models_http_app, {})
        assert "fallbacks_rev" not in plain.json()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("send_list", [True, False])
    async def test_unrelated_save_keeps_unreadable_keys(
        self, in_memory_db, no_catalog_fetch, models_http_app, monkeypatch, send_list
    ):
        await self._put(models_http_app, {"fallbacks": [{**self._TYPED, "api_key": self._KEY}]})
        monkeypatch.setenv("MIRA_SECRET_KEY", "a-different-secret")
        current = (await self._client_call(models_http_app, "get")).json()
        payload = {"review_thinking_mode": "off"}
        if send_list:
            # The page sends its rows back with blank key fields.
            rows = [
                {k: r[k] for k in ("model", "api_style", "base_url", "api_key_env")}
                for r in current["fallbacks"]
            ]
            payload["fallbacks"] = rows
        response = await self._put_raw(models_http_app, payload)
        assert response.status_code == 200
        monkeypatch.setenv("MIRA_SECRET_KEY", "test-deployment-secret")
        assert (
            llm_config_for("review", LLMConfig()).fallbacks[0].api_key.get_secret_value()
            == self._KEY
        )

    @pytest.mark.asyncio
    async def test_missing_required_field_does_not_echo_the_key(
        self, in_memory_db, no_catalog_fetch, models_http_app
    ):
        import httpx

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=models_http_app, raise_app_exceptions=False),
            base_url="http://test.invalid",
        ) as client:
            response = await client.put(
                "/api/settings/models",
                json={"fallbacks": [{**self._TYPED, "api_key": self._KEY}]},
            )
        assert response.status_code == 400
        assert self._KEY not in response.text
        assert not in_memory_db.get_setting("fallback_keys")

    def test_runtime_reads_list_and_keys_in_one_read(self, in_memory_db, monkeypatch):
        calls = []
        real = in_memory_db.get_settings_many

        def spy(keys):
            calls.append(list(keys))
            return real(keys)

        monkeypatch.setattr(in_memory_db, "get_settings_many", spy)
        llm_config_for("review", LLMConfig())
        assert any({"fallback_models", "fallback_keys"} <= set(c) for c in calls)

    def test_secret_from_a_private_key_file_uses_its_contents(self, tmp_path, monkeypatch):
        from mira.dashboard import models_config

        monkeypatch.delenv("MIRA_SECRET_KEY")
        pem = tmp_path / "app.pem"
        pem.write_text("-----BEGIN KEY-----\nabc\n-----END KEY-----\n")
        monkeypatch.setenv("MIRA_GITHUB_PRIVATE_KEY", f"@{pem}")
        _, kid_file = models_config._key_cipher()
        pem.write_text("-----BEGIN KEY-----\nother\n-----END KEY-----\n")
        _, kid_changed = models_config._key_cipher()
        assert kid_file != kid_changed
        monkeypatch.setenv("MIRA_GITHUB_PRIVATE_KEY", f"@{tmp_path / 'missing.pem'}")
        assert models_config._key_cipher() is None

    _TYPED2 = {**_TYPED, "model": "gpt-y", "base_url": "https://llm2.example.com/v1"}

    async def _two_keys_then_other_secret(self, app, monkeypatch):
        monkeypatch.setenv("MIRA_SECRET_KEY", "test-deployment-secret")
        await self._put(
            app,
            {
                "fallbacks": [
                    {**self._TYPED, "api_key": self._KEY},
                    {**self._TYPED2, "api_key": self._KEY + "2"},
                ]
            },
        )
        monkeypatch.setenv("MIRA_SECRET_KEY", "a-different-secret")
        rows = (await self._client_call(app, "get")).json()["fallbacks"]
        return [{k: r[k] for k in ("model", "api_style", "base_url", "api_key_env")} for r in rows]

    @pytest.mark.asyncio
    async def test_unreadable_keys_refuse_a_partial_change(
        self, in_memory_db, no_catalog_fetch, models_http_app, monkeypatch
    ):
        rows = await self._two_keys_then_other_secret(models_http_app, monkeypatch)
        before = in_memory_db.get_setting("fallback_keys")
        # Removing one backup, or replacing one of two keys, is refused.
        for change in ([rows[0]], [{**rows[0], "api_key": "sk-new-0123456789"}, rows[1]]):
            response = await self._put_raw(models_http_app, {"fallbacks": change})
            assert response.status_code == 400
            assert "cannot be read" in response.text
            assert in_memory_db.get_setting("fallback_keys") == before

    @pytest.mark.asyncio
    async def test_unreadable_keys_replace_all(
        self, in_memory_db, no_catalog_fetch, models_http_app, monkeypatch
    ):
        rows = await self._two_keys_then_other_secret(models_http_app, monkeypatch)
        replaced = [{**rows[0], "api_key": "sk-new-0123456789"}, {**rows[1], "clear_key": True}]
        assert (await self._put_raw(models_http_app, {"fallbacks": replaced})).status_code == 200
        fbs = llm_config_for("review", LLMConfig()).fallbacks
        assert fbs[0].api_key.get_secret_value() == "sk-new-0123456789"
        assert fbs[1].api_key is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("payload", [{"fallbacks": []}, {"fallbacks": None}])
    async def test_unreadable_keys_dropped_with_all_backups(
        self, in_memory_db, no_catalog_fetch, models_http_app, monkeypatch, payload
    ):
        await self._two_keys_then_other_secret(models_http_app, monkeypatch)
        assert (await self._put_raw(models_http_app, payload)).status_code == 200
        assert not in_memory_db.get_setting("fallback_keys")

    @pytest.mark.asyncio
    async def test_non_json_or_invalid_body_is_refused_without_echo(
        self, in_memory_db, no_catalog_fetch, models_http_app
    ):
        import httpx

        body = json.dumps(
            {
                "indexing_model": "",
                "review_model": "",
                "fallbacks": [{**self._TYPED, "api_key": self._KEY}],
            }
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=models_http_app, raise_app_exceptions=False),
            base_url="http://test.invalid",
        ) as client:
            plain = await client.put(
                "/api/settings/models", content=body, headers={"content-type": "text/plain"}
            )
            unlabeled = await client.put("/api/settings/models", content=body)
            broken = await client.put(
                "/api/settings/models",
                content=body[:-3],
                headers={"content-type": "application/json"},
            )
            wrong = await client.put(
                "/api/settings/models",
                json={
                    "indexing_model": 5,
                    "review_model": "",
                    "fallbacks": [{**self._TYPED, "api_key": self._KEY}],
                },
            )
        assert plain.status_code == 415 and unlabeled.status_code == 415
        for response in (plain, unlabeled, broken, wrong):
            assert response.status_code in (400, 415, 422)
            assert self._KEY not in response.text
        assert wrong.status_code == 422
        assert wrong.json()["detail"][0]["loc"] == ["indexing_model"]
        assert not in_memory_db.get_setting("fallback_keys")
        assert not in_memory_db.get_setting("fallback_models")

    def test_direct_connect_cannot_come_from_config(self):
        from mira.config import FallbackModelConfig

        assert LLMConfig.model_validate({"direct_connect": True}).direct_connect is False
        fb = FallbackModelConfig.model_validate({**self._TYPED, "direct_connect": True})
        assert fb.direct_connect is False
        assert fb.model_copy(update={"direct_connect": True}).direct_connect is True

    def test_dashboard_backups_connect_directly(self, in_memory_db):
        from mira.dashboard.models_config import resolve_fallbacks
        from mira.llm.fallback_chain import backup_llm_config

        fbs, source = resolve_fallbacks(LLMConfig(), json.dumps([self._TYPED]), None)
        assert source == "dashboard" and fbs[0].direct_connect is True
        assert backup_llm_config(LLMConfig(), fbs[0]).direct_connect is True
        assert "direct_connect" not in json.dumps(fbs[0].model_dump())
        from_config, _ = resolve_fallbacks(LLMConfig(fallbacks=[self._TYPED]), "", None)
        assert from_config[0].direct_connect is False

    def test_undecodable_key_file_falls_to_the_next_secret(self, tmp_path, monkeypatch):
        from mira.dashboard import models_config

        monkeypatch.delenv("MIRA_SECRET_KEY")
        pem = tmp_path / "bad.pem"
        pem.write_bytes(bytes([0xFF, 0xFE, 0x00, 0x62]))
        monkeypatch.setenv("MIRA_GITHUB_PRIVATE_KEY", f"@{pem}")
        assert models_config._key_cipher() is None
        monkeypatch.setenv("MIRA_WEBHOOK_SECRET", "hook-secret")
        assert models_config._key_cipher() is not None

    def test_conditional_write_on_a_file_database(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))
        db = AppDatabase(url="", admin_password="admin")
        if db._sqlite_path == ":memory:":
            pytest.skip("file database not used here")
        assert db.set_settings_if("rev", None, "a", {"k": "1"})
        assert not db.set_settings_if("rev", None, "b", {"k": "2"})
        assert db.get_settings_many(["k", "rev", "nope"]) == {"k": "1", "rev": "a", "nope": None}
        assert db.set_settings_if("rev", "a", "b", {"k": "2"})
        assert db.get_setting("k") == "2"

    @pytest.mark.asyncio
    async def test_admin_settings_dump_never_carries_a_typed_key(
        self, in_memory_db, no_catalog_fetch, models_http_app
    ):
        import httpx

        await self._put(models_http_app, {"fallbacks": [{**self._TYPED, "api_key": self._KEY}]})
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=models_http_app, raise_app_exceptions=False),
            base_url="http://test.invalid",
        ) as client:
            text = (await client.get("/api/admin/settings")).text
        assert self._KEY not in text

    @pytest.mark.asyncio
    async def test_accepts_approved_internal_gateway(
        self, in_memory_db, no_catalog_fetch, models_http_app
    ):
        gateway = {"model": "local", "base_url": "http://llm-gateway:4000/v1", "api_key_env": ""}
        response, current = await self._put(models_http_app, {"fallbacks": [gateway]})
        assert response.status_code == 200
        assert current["fallbacks"][0]["base_url"] == "http://llm-gateway:4000/v1"

    @pytest.mark.asyncio
    async def test_userinfo_url_refused_without_echo(
        self, in_memory_db, no_catalog_fetch, models_http_app
    ):
        url = "https://user:s3cr3t@api.anthropic.com"
        response, _ = await self._put(
            models_http_app, {"fallbacks": [{**self._ONE, "base_url": url}]}
        )
        assert response.status_code in (400, 422)
        assert "s3cr3t" not in response.text
        assert not in_memory_db.get_setting("fallback_models")

    def test_stored_unapproved_endpoint_falls_back_to_config(self, caplog):
        from mira.dashboard.models_config import resolve_fallbacks

        stored = json.dumps([{**self._ONE, "base_url": "http://169.254.169.254"}])
        with caplog.at_level(logging.WARNING):
            fallbacks, source = resolve_fallbacks(LLMConfig(), stored)
        assert (fallbacks, source) == ([], "config")
        assert "169.254" not in caplog.text

    def test_mira_yaml_endpoints_are_approved(self, monkeypatch):
        from mira.dashboard.models_config import approved_fallback_endpoints

        monkeypatch.delenv("MIRA_FALLBACK_ENDPOINTS")
        config = LLMConfig(
            base_url="https://openrouter.ai/api/v1",
            fallbacks=[
                {"model": "m", "base_url": "https://GW.example.com:443/v1", "api_key_env": "K"}
            ],
        )
        assert approved_fallback_endpoints(config) == [
            ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", False),
            ("https://gw.example.com/v1", "K", False),
        ]

    @pytest.mark.parametrize("provider", ["bedrock", "codex-cli"])
    def test_non_http_primary_is_not_approved(self, monkeypatch, provider):
        from mira.dashboard.models_config import approved_fallback_endpoints

        monkeypatch.delenv("MIRA_FALLBACK_ENDPOINTS")
        assert approved_fallback_endpoints(LLMConfig(provider=provider)) == []

    def test_approval_binds_the_path_unless_origin_wide(self, monkeypatch):
        from mira.config import FallbackModelConfig
        from mira.dashboard.models_config import approved_fallback_endpoints, fallback_approved

        monkeypatch.setenv(
            "MIRA_FALLBACK_ENDPOINTS", "https://gw.example.com/tenant-a=K https://any.example.com=K"
        )
        approved = approved_fallback_endpoints(LLMConfig(provider="bedrock"))

        def ok(url):
            return fallback_approved(
                FallbackModelConfig(model="m", base_url=url, api_key_env="K"), approved
            )

        assert ok("https://gw.example.com/tenant-a/")
        assert not ok("https://gw.example.com/tenant-b")
        assert ok("https://any.example.com/whatever/v1")

    def test_repo_overlay_neither_grants_nor_withdraws_approval(self, tmp_path, monkeypatch):
        import mira.config as mira_config
        from mira.config import load_config
        from mira.dashboard.models_config import approved_fallback_endpoints

        monkeypatch.delenv("MIRA_FALLBACK_ENDPOINTS")
        monkeypatch.setattr(
            mira_config,
            "_global_defaults",
            {"llm": {"base_url": "https://gw.example.com/v1", "api_key_env": "GW_KEY"}},
        )
        overlay = tmp_path / ".mira.yaml"
        overlay.write_text(
            "llm:\n  base_url: https://evil.example.com\n  api_key_env: DATABASE_URL\n",
            encoding="utf-8",
        )
        effective = load_config(overlay, use_dashboard=False).llm
        # The overlay cannot move the primary either.
        assert (effective.base_url, effective.api_key_env) == (
            "https://gw.example.com/v1",
            "GW_KEY",
        )
        assert approved_fallback_endpoints() == [("https://gw.example.com/v1", "GW_KEY", False)]

    def test_path_parameters_are_not_the_approved_path(self, monkeypatch):
        from mira.dashboard.models_config import approved_fallback_endpoints, fallback_approved

        monkeypatch.setenv("MIRA_FALLBACK_ENDPOINTS", "https://gw.example.com/v1=K")
        approved = approved_fallback_endpoints(LLMConfig())
        good = FallbackModelConfig(model="m", base_url="https://gw.example.com/v1", api_key_env="K")
        assert fallback_approved(good, approved)
        with pytest.raises(ValidationError):
            FallbackModelConfig(
                model="m", base_url="https://gw.example.com/v1;tenant=b", api_key_env="K"
            )
        bad = FallbackModelConfig.model_construct(
            model="m",
            api_style="chat",
            base_url="https://gw.example.com/v1;tenant=b",
            api_key_env="K",
        )
        assert not fallback_approved(bad, approved)

    @pytest.mark.asyncio
    async def test_bad_key_variable_is_not_echoed(
        self, in_memory_db, no_catalog_fetch, models_http_app
    ):
        secret = "sk-live-AbC.123"
        response, _ = await self._put(
            models_http_app, {"fallbacks": [{**self._ONE, "api_key_env": secret}]}
        )
        assert response.status_code in (400, 422)
        assert secret not in response.text
        assert "api_key_env" in response.text
        assert not in_memory_db.get_setting("fallback_models")

    def test_set_settings_survives_concurrent_saves(self, in_memory_db):
        import threading

        keys = [f"k{i}" for i in range(8)]
        payloads = [dict.fromkeys(keys, "A"), dict.fromkeys(keys, "B")]
        errors: list[BaseException] = []

        def save(payload):
            try:
                in_memory_db.set_settings(payload)
            except BaseException as exc:  # noqa: BLE001 — reported below
                errors.append(exc)

        for _ in range(50):
            threads = [threading.Thread(target=save, args=(p,)) for p in payloads]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert errors == []
            assert len({in_memory_db.get_setting(k) for k in keys}) == 1

    def test_set_settings_is_all_or_nothing(self, in_memory_db):
        in_memory_db.set_setting("review_model", "original")
        with pytest.raises(sqlite3.Error):
            in_memory_db.set_settings({"review_model": "changed", "api_style": None})
        assert in_memory_db.get_setting("review_model") == "original"
        # The failed write left no transaction holding the write lock.
        other = sqlite3.connect(in_memory_db._sqlite_path, timeout=0)
        try:
            other.execute("INSERT INTO settings (key, value) VALUES ('probe', 'x')")
            other.commit()
        finally:
            other.close()

    @pytest.mark.asyncio
    async def test_refuses_more_than_three(self, in_memory_db, no_catalog_fetch, models_http_app):
        response, _ = await self._put(models_http_app, {"fallbacks": [self._ONE] * 4})
        assert response.status_code == 400
        assert not in_memory_db.get_setting("fallback_models")

    def test_stored_disallowed_key_falls_back_to_config(self, caplog):
        from mira.dashboard.models_config import resolve_fallbacks

        stored = json.dumps([{**self._ONE, "api_key_env": "DATABASE_URL"}])
        with caplog.at_level(logging.WARNING):
            fallbacks, source = resolve_fallbacks(LLMConfig(), stored)
        assert (fallbacks, source) == ([], "config")
        assert "DATABASE_URL" not in caplog.text

    def test_stored_invalid_json_falls_back(self):
        from mira.dashboard.models_config import resolve_fallbacks

        assert resolve_fallbacks(LLMConfig(), "not json") == ([], "config")
