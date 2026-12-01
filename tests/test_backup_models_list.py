"""Tests for the Models page "List models" button on a backup model."""

from __future__ import annotations

import httpx
import pytest

from mira.dashboard.backup_models_list import (
    list_models,
    model_ids,
    models_url,
    resolve_list_key,
)
from tests.test_backup_probe import _KEY, _TYPED, _call, _save, app  # noqa: F401

_PATH = "/api/settings/models/list-fallback-models"


class TestModelsUrl:
    @pytest.mark.parametrize(
        ("style", "base", "url"),
        [
            ("chat", "https://api.openai.com/v1", "https://api.openai.com/v1/models"),
            ("chat", "https://api.openai.com/v1/", "https://api.openai.com/v1/models"),
            # Never outside the base URL: nothing is stripped from it.
            (
                "chat",
                "https://x.test/v1/chat/completions",
                "https://x.test/v1/chat/completions/models",
            ),
            ("responses", "https://responses", "https://responses/models"),
            ("anthropic", "https://api.anthropic.com", "https://api.anthropic.com/v1/models"),
            ("anthropic", "https://api.anthropic.com/v1", "https://api.anthropic.com/v1/models"),
            ("anthropic", "https://p.test/v1/messages", None),
            ("anthropic", "https://v1", "https://v1/v1/models"),
        ],
    )
    def test_address(self, style, base, url):
        assert models_url(style, base) == url


def test_model_ids_sorted_unique_and_bounded():
    payload = {
        "data": [
            {"id": "gpt-b"},
            {"id": "GPT-a"},
            {"id": "gpt-b"},
            {"id": ""},
            {"id": 3},
            {"id": "x" * 201},
            "junk",
        ]
    }
    assert model_ids(payload) == ["GPT-a", "gpt-b"]
    assert model_ids({"data": "no"}) == []
    assert model_ids(["no"]) == []


class TestResolveKey:
    def _go(self, **kw):
        args = {
            "api_style": "chat",
            "base_url": "https://llm.example.com/v1",
            "typed_key": "",
            "api_key_env": "",
            "use_saved_key": True,
            "saved_keys": {"https://llm.example.com/v1": "saved-key"},
        }
        return resolve_list_key(**{**args, **kw})

    def test_typed_key_wins(self):
        assert self._go(typed_key="typed") == ("typed", True)

    def test_saved_key_only_for_its_own_url(self):
        assert self._go() == ("saved-key", True)
        assert self._go(base_url="https://other.example.com/v1") == ("", True)

    def test_pending_removal_sends_no_saved_key(self):
        assert self._go(use_saved_key=False) == ("", True)

    def test_key_never_over_plain_http(self):
        result = self._go(base_url="http://llm.example.com/v1", typed_key="t")
        assert isinstance(result, str) and "https" in result

    def test_metadata_address_refused(self):
        assert isinstance(self._go(base_url="http://169.254.169.254/v1"), str)

    def test_unapproved_server_variable_refused(self, monkeypatch):
        monkeypatch.delenv("MIRA_FALLBACK_ENDPOINTS", raising=False)
        monkeypatch.setenv("SOME_KEY", "secret")
        assert isinstance(self._go(api_key_env="SOME_KEY"), str)

    def test_unset_server_variable_refused(self, monkeypatch):
        monkeypatch.setenv(
            "MIRA_FALLBACK_ENDPOINTS", "https://api.anthropic.com=MIRA_FALLBACK_1_KEY"
        )
        monkeypatch.delenv("MIRA_FALLBACK_1_KEY", raising=False)
        result = self._go(
            api_style="anthropic",
            base_url="https://api.anthropic.com",
            api_key_env="MIRA_FALLBACK_1_KEY",
        )
        assert isinstance(result, str) and "not set" in result

    def test_approved_server_variable(self, monkeypatch):
        monkeypatch.setenv(
            "MIRA_FALLBACK_ENDPOINTS", "https://api.anthropic.com=MIRA_FALLBACK_1_KEY"
        )
        monkeypatch.setenv("MIRA_FALLBACK_1_KEY", "env-key")
        assert self._go(
            api_style="anthropic",
            base_url="https://api.anthropic.com",
            api_key_env="MIRA_FALLBACK_1_KEY",
        ) == ("env-key", False)


def _mock(monkeypatch, respond):
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        return respond(request)

    client_class = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: client_class(transport=httpx.MockTransport(handler), **kw),
    )
    return seen


class TestListModels:
    @pytest.mark.asyncio
    async def test_openai_style(self, monkeypatch):
        seen = _mock(
            monkeypatch, lambda r: httpx.Response(200, json={"data": [{"id": "gpt-6.2-sol"}]})
        )
        result = await list_models("chat", "https://api.openai.com/v1", "sk-k")
        assert result.ok and result.models == ["gpt-6.2-sol"]
        assert str(seen[0].url) == "https://api.openai.com/v1/models"
        assert seen[0].headers["authorization"] == "Bearer sk-k"

    @pytest.mark.asyncio
    async def test_anthropic_style(self, monkeypatch):
        seen = _mock(
            monkeypatch,
            lambda r: httpx.Response(
                200, json={"data": [{"id": "claude-opus-5-5"}], "has_more": False}
            ),
        )
        result = await list_models("anthropic", "https://api.anthropic.com", "ak")
        assert result.models == ["claude-opus-5-5"]
        assert seen[0].url.path == "/v1/models"
        assert seen[0].headers["x-api-key"] == "ak"
        assert "authorization" not in seen[0].headers
        assert seen[0].headers["anthropic-version"]

    @pytest.mark.asyncio
    async def test_no_key_sends_no_auth_header(self, monkeypatch):
        seen = _mock(monkeypatch, lambda r: httpx.Response(200, json={"data": [{"id": "m"}]}))
        await list_models("chat", "http://localhost:11434/v1", "")
        assert "authorization" not in seen[0].headers

    @pytest.mark.asyncio
    async def test_error_text_never_returned(self, monkeypatch):
        _mock(
            monkeypatch,
            lambda r: httpx.Response(
                401, json={"error": {"message": "bad sk-secret", "code": "invalid_api_key"}}
            ),
        )
        result = await list_models("chat", "https://api.openai.com/v1", "sk-secret")
        assert (result.ok, result.result, result.http_status) == (False, "auth", 401)
        assert result.detail is None
        assert "sk-secret" not in repr(result)

    @pytest.mark.asyncio
    async def test_no_list_and_empty_list(self, monkeypatch):
        _mock(monkeypatch, lambda r: httpx.Response(404, text="nope"))
        missing = await list_models("chat", "https://x.test/v1", "")
        assert missing.result == "not_found" and "Type the model name" in missing.message

    @pytest.mark.asyncio
    async def test_key_in_a_detail_field_is_dropped(self, monkeypatch):
        _mock(
            monkeypatch,
            lambda r: httpx.Response(400, json={"error": {"code": "key_abcdefgh"}}),
        )
        result = await list_models("chat", "https://x.test/v1", "sk-abcdefghijkl")
        assert result.detail is None
        assert "abcdefgh" not in repr(result)

    @pytest.mark.asyncio
    async def test_full_messages_url_is_not_probed(self, monkeypatch):
        seen = _mock(monkeypatch, lambda r: httpx.Response(200, json={"data": []}))
        result = await list_models("anthropic", "https://api.anthropic.com/v1/messages", "k")
        assert result.result == "base_url_needed" and seen == []

    @pytest.mark.asyncio
    async def test_body_asked_uncompressed_and_error_bounded(self, monkeypatch):
        seen = _mock(monkeypatch, lambda r: httpx.Response(500, content=b"e" * 100_000))
        result = await list_models("chat", "https://x.test/v1", "")
        assert seen[0].headers["accept-encoding"] == "identity"
        assert result.http_status == 500

    @pytest.mark.asyncio
    async def test_oversized_list_is_not_buffered(self, monkeypatch):
        monkeypatch.setattr("mira.dashboard.backup_models_list.MAX_LIST_BYTES", 100)
        _mock(monkeypatch, lambda r: httpx.Response(200, content=b"x" * 1000))
        result = await list_models("chat", "https://x.test/v1", "")
        assert result.result == "too_large" and not result.ok

    @pytest.mark.asyncio
    async def test_empty_list(self, monkeypatch):
        _mock(monkeypatch, lambda r: httpx.Response(200, json={"data": []}))
        assert (await list_models("chat", "https://x.test/v1", "")).result == "no_models"


class TestEndpoint:
    @pytest.mark.asyncio
    async def test_uses_the_key_saved_for_this_url(self, app, monkeypatch):  # noqa: F811
        await _save(app, [{**_TYPED, "api_key": _KEY}])
        sent: list[tuple[str, str, bool]] = []

        async def fake(style, url, key, *, direct=True):
            from mira.dashboard.backup_models_list import ModelList

            sent.append((url, key, direct))
            return ModelList(ok=True, result="ok", message="", latency_ms=1, models=["gpt-x"])

        monkeypatch.setattr("mira.dashboard.backup_models_list.list_models", fake)
        body = {"api_style": "chat", "base_url": _TYPED["base_url"]}
        response = await _call(app, "post", _PATH, body)
        assert response.status_code == 200
        assert response.json()["models"] == ["gpt-x"]
        assert _KEY not in response.text
        other = await _call(app, "post", _PATH, {**body, "base_url": "https://evil.example.com/v1"})
        assert other.status_code == 200
        assert sent == [
            (_TYPED["base_url"], _KEY, True),
            ("https://evil.example.com/v1", "", True),
        ]

    @pytest.mark.asyncio
    async def test_anthropic_style_accepted(self, app, monkeypatch):  # noqa: F811
        async def fake(style, url, key, *, direct=True):
            from mira.dashboard.backup_models_list import ModelList

            return ModelList(ok=True, result="ok", message="", latency_ms=1, models=[style])

        monkeypatch.setattr("mira.dashboard.backup_models_list.list_models", fake)
        body = {"api_style": "anthropic", "base_url": "https://api.anthropic.com"}
        response = await _call(app, "post", _PATH, body)
        assert response.status_code == 200 and response.json()["models"] == ["anthropic"]

    @pytest.mark.asyncio
    async def test_rejected_key_is_not_echoed(self, app):  # noqa: F811
        marker = "MARKER" + "x" * 1200
        body = {"api_style": "chat", "base_url": "https://a.test", "api_key": marker}
        response = await _call(app, "post", _PATH, body)
        assert response.status_code == 422
        assert "MARKER" not in response.text

    @pytest.mark.asyncio
    async def test_bad_input_and_admin_only(self, app):  # noqa: F811
        bad_style = await _call(
            app, "post", _PATH, {"api_style": "x", "base_url": "https://a.test"}
        )
        assert bad_style.status_code == 400
        bad_key = await _call(
            app,
            "post",
            _PATH,
            {"api_style": "chat", "base_url": "https://a.test", "api_key": "a b"},
        )
        assert bad_key.status_code == 400
        app.state.admin = False
        denied = await _call(
            app, "post", _PATH, {"api_style": "chat", "base_url": "https://a.test"}
        )
        assert denied.status_code == 403
