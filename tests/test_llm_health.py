"""LLM failure categories, the health registry, the probe and /api/llm-health."""

from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from mira.config import FallbackModelConfig, LLMConfig
from mira.dashboard.auth import SESSION_COOKIE, AuthMiddleware
from mira.dashboard.db import AppDatabase
from mira.exceptions import LLMError, NonRetriableLLMError
from mira.llm.fallback_chain import FallbackChainProvider, failure_summary
from mira.llm.health import describe_failure, registry
from mira.llm.health_probe import probe_all, probe_interval_hours

LEAKED = "LEAKED-DIFF-LINE leaked-provider-body"


@pytest.fixture(autouse=True)
def _clean_registry():
    registry.clear()
    yield
    registry.clear()


def _err(status: int, body: str = "", cls=LLMError):
    return cls("api_error", status=status, body=body)


@pytest.mark.parametrize(
    ("status", "body", "category"),
    [
        (500, "", "server_error"),
        (503, "overloaded", "server_error"),
        (401, "", "auth"),
        (403, "forbidden", "auth"),
        (402, "", "quota"),
        (429, "slow down", "rate_limit"),
        (400, "nope", "bad_request"),
        (404, "", "bad_request"),
        (429, '{"error":{"code":"insufficient_quota"}}', "quota"),
        (500, "Your credit balance is too low", "quota"),
        (400, "Incorrect API key provided", "auth"),
        (400, "Rate limit reached", "rate_limit"),
    ],
)
def test_category_from_status_and_body(status, body, category):
    cls = NonRetriableLLMError if 400 <= status < 500 and status != 429 else LLMError
    got_status, got_category, _ = describe_failure(_err(status, body, cls))
    assert (got_status, got_category) == (status, category)


def test_category_without_status():
    def wrapped(inner):
        try:
            try:
                raise inner
            except BaseException as exc:
                raise LLMError("completion_failed", model="m", error=exc) from exc
        except LLMError as outer:
            return outer

    assert describe_failure(wrapped(httpx.ReadTimeout("t")))[:2] == (None, "timeout")
    assert describe_failure(wrapped(httpx.ConnectError("c")))[:2] == (None, "network")
    assert describe_failure(wrapped(RuntimeError("x")))[:2] == (None, "unknown")
    assert describe_failure(wrapped(_err(502)))[:2] == (502, "server_error")
    assert describe_failure(LLMError("fallback_key_missing", model="m", api_key_env="K"))[1] == (
        "auth"
    )
    assert describe_failure(LLMError("completion_blocked", protocol="chat"))[1] == "refused"


def test_summary_has_status_category_and_vetted_detail_only():
    body = json.dumps({"error": {"type": "server_error", "code": "Bad-Code-9", "message": LEAKED}})
    summary = failure_summary(_err(500, body))
    assert "status=500" in summary
    assert "category=server_error" in summary
    assert "type: server_error" in summary
    assert "LEAKED" not in summary and "leaked-provider-body" not in summary


def test_summary_never_carries_body_text():
    for body in (LEAKED, json.dumps({"error": {"message": LEAKED, "code": LEAKED}})):
        for status in (400, 401, 429, 500):
            assert "LEAKED" not in failure_summary(_err(status, body))
            assert "leaked-provider-body" not in failure_summary(_err(status, body))


class _Fake:
    def __init__(self, name, script):
        self.name, self.script, self.calls = name, list(script), 0
        self.config = LLMConfig(model=name, base_url="https://gw.example.com/v1")

    async def complete(self, *a, **k):
        self.calls += 1
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


def _backup(model="b", url="https://b.example.com/v1"):
    return FallbackModelConfig(model=model, base_url=url)


@pytest.mark.asyncio
async def test_chain_logs_status_and_records_calls_without_body(caplog):
    p = _Fake("p", [_err(500, LEAKED)])
    b = _Fake("b", ["ok"])
    chain = FallbackChainProvider(p, [(_backup(), b)])
    with caplog.at_level(logging.WARNING):
        assert await chain.complete([]) == "ok"
    assert "status=500" in caplog.text
    assert "category=server_error" in caplog.text
    assert "LEAKED" not in caplog.text

    rows = {r["role"]: r for r in registry.snapshot()}
    assert rows["primary"]["last_call"]["ok"] is False
    assert rows["primary"]["last_call"]["status"] == 500
    assert rows["primary"]["last_call"]["category"] == "server_error"
    assert rows["backup"]["last_call"]["ok"] is True
    dumped = json.dumps(registry.snapshot())
    assert "LEAKED" not in dumped and "pw@" not in dumped and "user" not in dumped
    assert rows["primary"]["host"] == "gw.example.com"


@pytest.mark.asyncio
async def test_last_endpoint_failure_is_logged_too(caplog):
    chain = FallbackChainProvider(
        _Fake("p", [_err(429, '{"error":{"code":"insufficient_quota"}}')]), []
    )
    with caplog.at_level(logging.WARNING), pytest.raises(LLMError) as err:
        await chain.complete([])
    assert err.value.code == "all_models_failed"
    assert "category=quota" in caplog.text
    assert "category=quota" in str(err.value)


@pytest.mark.asyncio
async def test_registry_is_safe_under_concurrency():
    chain = FallbackChainProvider(_Fake("p", ["ok"] * 50), [])
    await asyncio.gather(*(chain.complete([]) for _ in range(50)))
    assert registry.snapshot()[0]["last_call"]["ok"] is True


# ── probe ─────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_probe_records_each_endpoint_and_warns_on_failure(monkeypatch, caplog):
    import mira.llm as llm_pkg
    import mira.llm.fallback_chain as fc

    sent = []

    class _P:
        def __init__(self, fail):
            self.fail = fail

        async def complete(self, messages, json_mode=True, max_tokens=None, **k):
            sent.append((messages[0]["content"], max_tokens))
            if self.fail:
                raise _err(500, LEAKED)
            return "pong"

    monkeypatch.setattr(llm_pkg, "_create_single", lambda cfg: _P(True))
    monkeypatch.setattr(fc, "create_backup", lambda base, b: _P(False))
    cfg = LLMConfig(model="p", fallbacks=[_backup("b1"), _backup("b2")])
    with caplog.at_level(logging.WARNING):
        await probe_all(cfg)
    assert len(sent) == 3 and all(m == "ping" and t <= 256 for m, t in sent)
    rows = registry.snapshot()
    assert [r["last_probe"]["ok"] for r in rows] == [False, True, True]
    assert rows[0]["last_probe"]["status"] == 500
    assert "LLM probe failed" in caplog.text and "status=500" in caplog.text
    assert "LEAKED" not in caplog.text


@pytest.mark.asyncio
async def test_probe_missing_key_env_fails_without_calling(monkeypatch):
    import mira.llm as llm_pkg
    import mira.llm.fallback_chain as fc

    monkeypatch.delenv("PROBE_KEY_X", raising=False)
    calls = []
    monkeypatch.setattr(llm_pkg, "_create_single", lambda cfg: type("P", (), {"complete": _ok})())
    monkeypatch.setattr(fc, "create_backup", lambda b, c: calls.append(1))

    async def _ok(self, *a, **k):
        return "x"

    bk = FallbackModelConfig(model="b", base_url="https://b.example.com", api_key_env="PROBE_KEY_X")
    await probe_all(LLMConfig(model="p", fallbacks=[bk]))
    assert calls == []
    assert registry.snapshot()[1]["last_probe"]["category"] == "auth"


@pytest.mark.asyncio
async def test_probe_prunes_only_stale_unconfigured_endpoints(monkeypatch):
    from datetime import UTC, datetime, timedelta

    import mira.llm as llm_pkg
    from mira.llm.health import endpoint_key, ok_outcome

    async def _ok(self, *a, **k):
        return "x"

    monkeypatch.setattr(llm_pkg, "_create_single", lambda cfg: type("P", (), {"complete": _ok})())
    for model in ("old", "other-purpose"):
        registry.record(
            "call",
            endpoint_key("primary", "chat", model, None),
            role="primary",
            model=model,
            api_style="chat",
            base_url=None,
            outcome=ok_outcome(),
        )
    # Only "old" has been silent for weeks.
    old_key = endpoint_key("primary", "chat", "old", None)
    registry._rows[old_key]["touched"] = datetime.now(UTC) - timedelta(days=30)
    await probe_all(LLMConfig(model="p"))
    assert sorted(r["model"] for r in registry.snapshot()) == ["other-purpose", "p"]


@pytest.mark.asyncio
async def test_probe_checks_legacy_fallback_model_separately(monkeypatch):
    import mira.llm as llm_pkg

    models = []

    class _P:
        def __init__(self, model):
            self.model = model

        async def complete(self, *a, **k):
            models.append(self.model)
            if self.model == "legacy":
                raise _err(401, "")
            return "x"

    monkeypatch.setattr(llm_pkg, "_create_single", lambda cfg: _P(cfg.model))
    await probe_all(LLMConfig(model="p", fallback_model="legacy"))
    assert models == ["p", "legacy"]
    rows = {r["model"]: r for r in registry.snapshot()}
    assert rows["legacy"]["role"] == "backup"
    assert rows["legacy"]["last_probe"]["category"] == "auth"
    assert rows["p"]["last_probe"]["ok"] is True


@pytest.mark.asyncio
async def test_backups_on_different_paths_keep_separate_rows(monkeypatch):
    import mira.llm.fallback_chain as fc

    def make(base, b):
        fail = b.base_url.endswith("/bad")

        class _P:
            async def complete(self, *a, **k):
                if fail:
                    raise _err(500)
                return "x"

        return _P()

    monkeypatch.setattr(fc, "create_backup", make)
    import mira.llm as llm_pkg

    monkeypatch.setattr(llm_pkg, "_create_single", lambda cfg: type("P", (), {"complete": _noop})())
    bk = [
        _backup("m", "https://gw.example.com:8443/good"),
        _backup("m", "https://gw.example.com:8443/bad"),
    ]
    await probe_all(LLMConfig(model="p", fallbacks=bk))
    backups = [r for r in registry.snapshot() if r["role"] == "backup"]
    assert sorted(r["last_probe"]["ok"] for r in backups) == [False, True]
    assert {r["host"] for r in backups} == {"gw.example.com"}


async def _noop(self, *a, **k):
    return "x"


@pytest.mark.asyncio
async def test_changed_primary_model_does_not_inherit_old_outcomes():
    await FallbackChainProvider(_Fake("old-model", ["ok"]), []).complete([])
    chain = FallbackChainProvider(_Fake("new-model", [_err(500)]), [])
    with pytest.raises(LLMError):
        await chain.complete([])
    rows = {r["model"]: r for r in registry.snapshot()}
    assert rows["old-model"]["last_call"]["ok"] is True
    assert rows["new-model"]["last_call"]["ok"] is False
    assert rows["new-model"]["last_probe"] is None


@pytest.mark.asyncio
async def test_refusal_and_prose_are_recorded_as_what_they_were():
    from mira.exceptions import StructuredOutputError

    blocked = LLMError("completion_blocked", protocol="chat")
    soe = StructuredOutputError("structured_output", model="p", tool="t", excerpt="prose")
    chain = FallbackChainProvider(_Fake("p", [blocked]), [])
    with pytest.raises(LLMError):
        await chain.complete([])
    assert registry.snapshot()[0]["last_call"]["category"] == "refused"
    assert registry.snapshot()[0]["last_call"]["ok"] is False
    registry.clear()
    chain = FallbackChainProvider(_Fake("p", [soe]), [])
    with pytest.raises(StructuredOutputError):
        await chain.complete([])
    assert registry.snapshot()[0]["last_call"]["category"] == "bad_output"


def test_unlisted_provider_identifiers_never_reach_logs_or_snapshot(caplog):
    # Lowercase, no dashes or spaces: passes the identifier-shape check.
    body = json.dumps({"error": {"code": "mysecrettokenvalue", "type": "internalgatewayname"}})
    exc = _err(500, body)
    assert exc.api_detail  # the shape check alone lets it through
    assert "mysecrettokenvalue" not in failure_summary(exc)
    assert "internalgatewayname" not in failure_summary(exc)
    from mira.llm.health import outcome_from_exception

    assert outcome_from_exception(exc).detail is None
    ok = _err(429, json.dumps({"error": {"code": "insufficient_quota"}}))
    assert "code: insufficient_quota" in failure_summary(ok)


@pytest.mark.asyncio
async def test_probe_round_error_log_is_sanitized_and_resolver_is_off_loop(caplog):
    from mira.llm.health_probe import run_forever

    def resolver():
        import time

        time.sleep(0.3)
        raise ValueError("bad yaml near LEAKED-CONFIG-TEXT")

    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.02)
            ticks += 1

    t = asyncio.create_task(ticker())
    with caplog.at_level(logging.WARNING):
        runner = asyncio.create_task(run_forever(resolver, interval_hours=1, first_delay=0))
        await asyncio.sleep(0.5)
        runner.cancel()
    t.cancel()
    assert ticks >= 8  # the loop stayed responsive while the resolver slept
    assert "ValueError" in caplog.text
    assert "LEAKED-CONFIG-TEXT" not in caplog.text and "bad yaml" not in caplog.text
    assert not any(r.exc_info for r in caplog.records)


def test_probe_interval_env(monkeypatch):
    monkeypatch.delenv("MIRA_LLM_HEALTH_PROBE_HOURS", raising=False)
    assert probe_interval_hours() == 24
    monkeypatch.setenv("MIRA_LLM_HEALTH_PROBE_HOURS", "6")
    assert probe_interval_hours() == 6
    monkeypatch.setenv("MIRA_LLM_HEALTH_PROBE_HOURS", "0")
    assert probe_interval_hours() == 0
    monkeypatch.setenv("MIRA_LLM_HEALTH_PROBE_HOURS", "abc")
    assert probe_interval_hours() == 24


# ── endpoint ──────────────────────────────────────────────────────


def _dashboard_client(tmp_path, monkeypatch) -> tuple[TestClient, AppDatabase]:
    from mira.dashboard.routers import core  # noqa: F401  (registers the routes)

    monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))
    from mira.dashboard.api import router

    app = FastAPI()
    db = AppDatabase(url="", admin_password="pw")
    app.add_middleware(AuthMiddleware, db=db)
    app.include_router(router)
    return TestClient(app), db


def test_llm_health_requires_login(tmp_path, monkeypatch):
    client, _ = _dashboard_client(tmp_path, monkeypatch)
    assert client.get("/api/llm-health").status_code == 401


def test_llm_health_returns_outcomes_without_secrets(tmp_path, monkeypatch):
    client, db = _dashboard_client(tmp_path, monkeypatch)
    chain = FallbackChainProvider(
        _Fake("p", [_err(500, LEAKED)]), [(_backup(), _Fake("b", ["ok"]))]
    )
    asyncio.run(chain.complete([]))
    token = db.create_session(db.authenticate("admin", "pw").id)
    client.cookies.set(SESSION_COOKIE, token)
    resp = client.get("/api/llm-health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["probe_interval_hours"] == 24
    primary = next(e for e in data["endpoints"] if e["role"] == "primary")
    assert primary["last_call"]["category"] == "server_error"
    assert primary["last_probe"] is None
    assert "LEAKED" not in resp.text and "pw@" not in resp.text


# ── /health stays independent of model state ──────────────────────


@pytest.mark.asyncio
async def test_health_ignores_model_outage(monkeypatch):
    from mira.platforms.github.auth import GitHubAppAuth
    from mira.platforms.server import create_app

    monkeypatch.delenv("DATABASE_URL", raising=False)
    chain = FallbackChainProvider(_Fake("p", [_err(500)]), [(_backup(), _Fake("b", [_err(500)]))])
    with pytest.raises(LLMError):
        await chain.complete([])
    assert all(not r["last_call"]["ok"] for r in registry.snapshot())
    app = create_app(
        app_auth=GitHubAppAuth(app_id="1", private_key="k"), webhook_secret="s", bot_name="mira"
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
        resp = await c.get("/health")
    assert resp.status_code == 200 and resp.json() == {"status": "ok"}


# ── single provider (no backups) ──────────────────────────────────


@pytest.mark.asyncio
async def test_single_provider_records_real_calls(monkeypatch):
    import mira.llm as llm_pkg
    from mira.llm import create_llm
    from mira.llm.provider import LLMProvider

    script = [_err(500, LEAKED), "fine"]

    class _P(_Fake):
        pass

    inner = _P("solo", script)
    monkeypatch.setattr(llm_pkg, "_create_single", lambda cfg: inner)
    llm = create_llm(LLMConfig(model="solo"))
    assert llm.config.model == "solo"
    with pytest.raises(LLMError):
        await llm.complete([])
    row = registry.snapshot()[0]
    assert row["role"] == "primary" and row["last_call"]["ok"] is False
    assert row["last_call"]["status"] == 500
    assert LEAKED not in json.dumps(registry.snapshot())
    assert await llm.complete([]) == "fine"
    assert registry.snapshot()[0]["last_call"]["ok"] is True
    monkeypatch.undo()
    assert isinstance(create_llm(LLMConfig()), LLMProvider)


# ── Mira round 2 ──────────────────────────────────────────────────


def test_http_and_https_destinations_are_separate_rows():
    from mira.llm.health import endpoint_key

    assert endpoint_key("backup", "chat", "m", "http://gw.example/v1") != endpoint_key(
        "backup", "chat", "m", "https://gw.example/v1"
    )
    assert endpoint_key("backup", "chat", "m", "https://gw.example/v1/") == endpoint_key(
        "backup", "chat", "m", "https://GW.example/v1"
    )


def test_allowlisted_code_survives_a_parameter_field():
    body = json.dumps({"error": {"param": "temperature", "code": "unsupported_parameter"}})
    summary = failure_summary(_err(400, body, NonRetriableLLMError))
    assert "code: unsupported_parameter" in summary
    assert "temperature" not in summary


@pytest.mark.asyncio
async def test_legacy_fallback_is_recorded_against_the_model_that_answered(monkeypatch):
    import httpx as _httpx

    from mira.llm.provider import LLMProvider

    calls = []

    async def fake_call(self, model, messages, json_mode, temperature=None, max_tokens=None, **k):
        calls.append(model)
        if model == "primary-m":
            raise _err(500, "boom")
        return "from-fallback"

    monkeypatch.setattr(LLMProvider, "_call_llm", fake_call)
    from mira.llm import create_llm

    cfg = LLMConfig(
        model="primary-m", fallback_model="legacy-m", base_url="https://gw.example.com/v1"
    )
    llm = create_llm(cfg)
    assert await llm.complete([{"role": "user", "content": "x"}]) == "from-fallback"
    assert calls[0] == "primary-m" and calls[-1] == "legacy-m"
    rows = {r["model"]: r for r in registry.snapshot()}
    assert rows["primary-m"]["last_call"]["ok"] is False
    assert rows["primary-m"]["last_call"]["status"] == 500
    assert rows["legacy-m"]["role"] == "backup"
    assert rows["legacy-m"]["last_call"]["ok"] is True
    del _httpx


@pytest.mark.asyncio
async def test_codex_cli_has_no_legacy_fallback_probe(monkeypatch):
    import mira.llm as llm_pkg

    models = []

    class _P:
        def __init__(self, model):
            self.model = model

        async def complete(self, *a, **k):
            models.append(self.model)
            return "x"

    monkeypatch.setattr(llm_pkg, "_create_single", lambda cfg: _P(cfg.model))
    await probe_all(LLMConfig(provider="codex-cli", model="p", fallback_model="legacy"))
    assert models == ["p"]


# ── Mira round 3: failover attribution ────────────────────────────


def _legacy_cfg(**kw):
    return LLMConfig(
        model="primary-m", fallback_model="legacy-m", base_url="https://gw.example.com/v1", **kw
    )


@pytest.mark.asyncio
async def test_chain_with_backups_also_attributes_legacy_failover(monkeypatch):
    from mira.llm.provider import LLMProvider

    async def fake_call(self, model, *a, **k):
        if model == "primary-m":
            raise _err(500, "boom")
        return "from-legacy"

    monkeypatch.setattr(LLMProvider, "_call_llm", fake_call)
    chain = FallbackChainProvider(LLMProvider(_legacy_cfg()), [(_backup("b"), _Fake("b", []))])
    assert await chain.complete([{"role": "user", "content": "x"}]) == "from-legacy"
    rows = {r["model"]: r for r in registry.snapshot()}
    assert rows["primary-m"]["last_call"]["ok"] is False
    assert rows["primary-m"]["last_call"]["status"] == 500
    assert rows["legacy-m"]["last_call"]["ok"] is True


@pytest.mark.asyncio
async def test_legacy_model_gets_its_own_error_not_the_combined_one(monkeypatch):
    from mira.exceptions import StructuredOutputError
    from mira.llm.provider import LLMProvider

    async def fake_tools(self, model, *a, **k):
        if model == "primary-m":
            raise StructuredOutputError("structured_output", model=model, tool="t", excerpt="prose")
        raise _err(500, "boom")

    monkeypatch.setattr(LLMProvider, "_call_llm_with_tools", fake_tools)
    from mira.llm import create_llm

    llm = create_llm(_legacy_cfg())
    with pytest.raises(LLMError):
        await llm.complete_with_tools([{"role": "user", "content": "x"}], [{"type": "function"}])
    rows = {r["model"]: r for r in registry.snapshot()}
    assert rows["primary-m"]["last_call"]["category"] == "bad_output"
    assert rows["legacy-m"]["last_call"]["category"] == "server_error"
    assert rows["legacy-m"]["last_call"]["status"] == 500


@pytest.mark.asyncio
async def test_failover_state_does_not_outlive_the_call(monkeypatch):
    from mira.llm.health import _ledger
    from mira.llm.provider import LLMProvider

    async def fake_call(self, model, *a, **k):
        if model == "primary-m":
            raise _err(500, "boom")
        return "ok"

    monkeypatch.setattr(LLMProvider, "_call_llm", fake_call)
    from mira.llm import create_llm

    llm = create_llm(_legacy_cfg())
    await llm.complete([{"role": "user", "content": "x"}])
    assert _ledger.get() is None
    # An unwrapped provider writes nothing anywhere.
    await LLMProvider(_legacy_cfg()).complete([{"role": "user", "content": "x"}])
    assert _ledger.get() is None


@pytest.mark.asyncio
async def test_bedrock_forced_tool_failover_is_sanitized_and_attributed(caplog):
    from unittest.mock import MagicMock, patch

    from mira.llm.bedrock import BedrockProvider

    with patch("boto3.Session") as session:
        session.return_value = MagicMock()
        cfg = LLMConfig(
            provider="bedrock", model="bm-primary", fallback_model="bm-legacy", region="us-east-1"
        )
        provider = BedrockProvider(cfg)

    async def fake_converse(model, *a, **k):
        if model == "bm-primary":
            raise RuntimeError("SENTINEL-RAW-ERROR")
        return {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"toolUse": {"name": "submit_review", "input": {"a": 1}}}],
                }
            }
        }

    provider._call_converse = fake_converse
    from mira.llm.health import RecordingProvider

    wrapped = RecordingProvider(provider)
    tools = [{"type": "function", "function": {"name": "submit_review", "parameters": {}}}]
    with caplog.at_level(logging.WARNING):
        await wrapped.complete_with_tools(
            [{"role": "user", "content": "x"}], tools, force_tool="submit_review"
        )
    assert "SENTINEL-RAW-ERROR" not in caplog.text
    rows = {r["model"]: r for r in registry.snapshot()}
    assert rows["bm-primary"]["last_call"]["ok"] is False
    assert rows["bm-legacy"]["last_call"]["ok"] is True


# ── Mira round 3 ──────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_legacy_timeout_after_primary_http_500_keeps_its_own_outcome(monkeypatch):
    from mira.llm.provider import LLMProvider

    async def fake_call(self, model, *a, **k):
        if model == "primary-m":
            raise _err(500, "boom")
        raise httpx.ReadTimeout("slow")  # noqa: B904

    monkeypatch.setattr(LLMProvider, "_call_llm", fake_call)
    from mira.llm import create_llm

    llm = create_llm(_legacy_cfg())
    with pytest.raises(LLMError):
        await llm.complete([{"role": "user", "content": "x"}])
    rows = {r["model"]: r for r in registry.snapshot()}
    assert rows["primary-m"]["last_call"]["status"] == 500
    assert rows["legacy-m"]["last_call"]["category"] == "timeout"
    assert rows["legacy-m"]["last_call"]["status"] is None


def test_implicit_context_is_not_part_of_the_failure():
    try:
        try:
            raise _err(503, "x")
        except LLMError:
            raise httpx.ReadTimeout("slow")  # noqa: B904
    except httpx.ReadTimeout as exc:
        assert describe_failure(exc)[:2] == (None, "timeout")
    # An explicit cause is still read.
    try:
        try:
            raise _err(503, "x")
        except LLMError as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as exc:
        assert describe_failure(exc)[:2] == (503, "server_error")


def test_missing_primary_key_is_an_auth_failure():
    status, category, _ = describe_failure(LLMError("no_api_key", api_key_env="X_KEY"))
    assert (status, category) == (None, "auth")


@pytest.mark.parametrize(
    ("http", "category"), [(403, "auth"), (429, "rate_limit"), (500, "server_error")]
)
def test_bedrock_client_error_status_is_read(http, category):
    from mira.llm.bedrock import BedrockProvider

    class ClientError(Exception):
        def __init__(self):
            super().__init__("An error occurred (X) with body " + LEAKED)
            self.response = {"ResponseMetadata": {"HTTPStatusCode": http}}

    provider = BedrockProvider.__new__(BedrockProvider)
    with pytest.raises(Exception) as info:
        provider._handle_api_error(ClientError(), "m")
    status, got, _ = describe_failure(info.value)
    assert (status, got) == (http, category)
    assert "LEAKED" not in failure_summary(info.value)


@pytest.mark.asyncio
async def test_legacy_failure_is_logged_with_its_own_status(monkeypatch, caplog):
    from mira.exceptions import StructuredOutputError
    from mira.llm.provider import LLMProvider

    async def fake_tools(self, model, *a, **k):
        if model == "primary-m":
            raise StructuredOutputError("structured_output", model=model, tool="t", excerpt="prose")
        raise _err(500, LEAKED)

    monkeypatch.setattr(LLMProvider, "_call_llm_with_tools", fake_tools)
    from mira.llm import create_llm

    llm = create_llm(_legacy_cfg())
    with caplog.at_level(logging.WARNING), pytest.raises(LLMError):
        await llm.complete_with_tools([{"role": "user", "content": "x"}], [{"type": "function"}])
    assert "Fallback model failed" in caplog.text
    assert "status=500" in caplog.text
    assert "LEAKED" not in caplog.text


def test_secret_path_segment_is_not_in_the_registry_key():
    from mira.llm.health import endpoint_key

    url = "https://gw.example/t/tenant-token-abc123/v1"
    key = endpoint_key("backup", "chat", "m", url)
    assert "abc123" not in key and "tenant" not in key
    assert key != endpoint_key("backup", "chat", "m", "https://gw.example/t/other/v1")
    assert key == endpoint_key(
        "backup", "chat", "m", "https://GW.example/t/tenant-token-abc123/v1/"
    )


def test_bedrock_inference_timeout_408_is_a_timeout():
    from mira.llm.bedrock import BedrockProvider

    class ClientError(Exception):
        response = {"ResponseMetadata": {"HTTPStatusCode": 408}}

    provider = BedrockProvider.__new__(BedrockProvider)
    with pytest.raises(LLMError) as info:
        provider._handle_api_error(ClientError("ModelTimeoutException"), "m")
    assert describe_failure(info.value)[:2] == (408, "timeout")


def test_http_504_gateway_timeout_is_a_timeout():
    assert describe_failure(_err(504))[:2] == (504, "timeout")
