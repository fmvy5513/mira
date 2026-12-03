"""Connect timeouts, host-independent GitLab pagination, one-time permission warning."""

from __future__ import annotations

import ast
import logging
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from mira.http_timeout import CONNECT_TIMEOUT_ENV, connect_timeout, http_timeout
from mira.models import PRInfo
from mira.platforms.fetch import GitLabRepoFetcher
from mira.providers import github as gh
from mira.providers.github import GitHubProvider
from mira.providers.gitlab import GitLabProvider

_SRC = Path(__file__).resolve().parent.parent / "src" / "mira"


# ── C2-a: connect timeout ───────────────────────────────────────────


class TestHttpTimeout:
    def test_default_connect_is_10(self, monkeypatch):
        monkeypatch.delenv(CONNECT_TIMEOUT_ENV, raising=False)
        t = http_timeout(120)
        assert t.connect == 10.0
        assert t.read == t.write == t.pool == 120

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv(CONNECT_TIMEOUT_ENV, "4")
        assert http_timeout(30).connect == 4.0

    @pytest.mark.parametrize("bad", ["", "abc", "0", "-3"])
    def test_bad_env_falls_back(self, monkeypatch, bad):
        monkeypatch.setenv(CONNECT_TIMEOUT_ENV, bad)
        assert connect_timeout() == 10.0

    def test_connect_never_exceeds_total(self, monkeypatch):
        monkeypatch.delenv(CONNECT_TIMEOUT_ENV, raising=False)
        assert http_timeout(5).connect == 5.0

    def test_gitlab_request_client_gets_connect_10(self, monkeypatch):
        monkeypatch.delenv(CONNECT_TIMEOUT_ENV, raising=False)
        seen = {}

        class _C:
            def __init__(self, *a, **k):
                seen.update(k)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def request(self, *a, **k):
                return MagicMock(status_code=200)

        import asyncio

        with patch("mira.providers.gitlab.httpx.AsyncClient", _C):
            asyncio.run(GitLabProvider("tok")._request("GET", "https://x/api/v4/user"))
        assert isinstance(seen["timeout"], httpx.Timeout)
        assert seen["timeout"].connect == 10.0

    def test_no_bare_numeric_timeouts_on_http_clients(self):
        """Every httpx client / request timeout in the touched modules is http_timeout(...)."""
        modules = [
            "providers/gitlab.py",
            "providers/github.py",
            "platforms/fetch.py",
            "llm/provider.py",
            "llm/responses.py",
            "llm/anthropic.py",
            "platforms/bitbucket/webhook.py",
            "dashboard/model_catalog.py",
            "dashboard/backup_models_list.py",
            "outbound_webhooks.py",
        ]
        bad = []
        for rel in modules:
            tree = ast.parse((_SRC / rel).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                name = ast.unparse(node.func)
                if name not in ("httpx.AsyncClient",) and not name.endswith(
                    (".get", ".post", ".request")
                ):
                    continue
                for kw in node.keywords:
                    if kw.arg == "timeout" and "http_timeout" not in ast.unparse(kw.value):
                        if name.endswith(("wait_for",)):
                            continue
                        bad.append(f"{rel}:{node.lineno} {name} timeout={ast.unparse(kw.value)}")
        assert not bad, bad


# ── C2-b: pagination keeps to the configured host ───────────────────


class _Resp:
    def __init__(self, data, headers=None):
        self._data = data
        self.headers = headers or {}
        self.status_code = 200

    def json(self):
        return self._data

    def raise_for_status(self):
        pass


def _client_recording(responses, calls):
    class _C:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, headers=None, **kw):
            calls.append((str(url), dict(headers or {})))
            return responses[len(calls) - 1]

    return _C


class TestGitLabPaginate:
    @pytest.mark.asyncio
    async def test_link_to_other_host_is_not_followed_and_token_stays_home(self):
        calls: list = []
        responses = [
            _Resp(
                [{"id": 1}],
                {
                    "link": "<https://evil.example.com/api/v4/projects/1/merge_requests/7/notes"
                    '?page=2&per_page=100>; rel="next"'
                },
            ),
            _Resp([{"id": 2}]),
        ]
        with patch("mira.providers.gitlab.httpx.AsyncClient", _client_recording(responses, calls)):
            provider = GitLabProvider("secret-token")
            provider._api = "http://gitlab-internal/api/v4"
            out = await provider._paginate("http://gitlab-internal/api/v4/projects/1/notes")
        assert out == [{"id": 1}, {"id": 2}]
        assert len(calls) == 2
        for url, headers in calls:
            assert httpx.URL(url).host == "gitlab-internal"
            assert headers == {"PRIVATE-TOKEN": "secret-token"}
        assert httpx.URL(calls[1][0]).params["page"] == "2"
        assert httpx.URL(calls[1][0]).path == "/api/v4/projects/1/notes"

    @pytest.mark.asyncio
    async def test_keyset_cursor_params_carried(self):
        calls: list = []
        responses = [
            _Resp(
                [{"id": 1}],
                {"link": '<https://pub.example.com/api/v4/x?id_after=55&per_page=100>; rel="next"'},
            ),
            _Resp([]),
        ]
        with patch("mira.providers.gitlab.httpx.AsyncClient", _client_recording(responses, calls)):
            await GitLabProvider("t")._paginate("http://gl/api/v4/x")
        assert httpx.URL(calls[1][0]).params["id_after"] == "55"
        assert httpx.URL(calls[1][0]).host == "gl"

    @pytest.mark.asyncio
    async def test_x_next_page_without_link(self):
        calls: list = []
        responses = [
            _Resp([{"id": 1}], {"x-next-page": "2"}),
            _Resp([{"id": 2}], {"x-next-page": ""}),
        ]
        with patch("mira.providers.gitlab.httpx.AsyncClient", _client_recording(responses, calls)):
            out = await GitLabProvider("t")._paginate("http://gl/api/v4/x?query=a")
        assert out == [{"id": 1}, {"id": 2}]
        u = httpx.URL(calls[1][0])
        assert u.params["page"] == "2" and u.params["query"] == "a" and u.host == "gl"

    @pytest.mark.asyncio
    async def test_repeating_page_is_refused(self):
        calls: list = []
        same = '<https://gl/api/v4/x?per_page=100>; rel="next"'
        responses = [_Resp([{"id": 1}], {"link": same}) for _ in range(5)]
        from mira.exceptions import ProviderError

        with (
            patch("mira.providers.gitlab.httpx.AsyncClient", _client_recording(responses, calls)),
            pytest.raises(ProviderError),
        ):
            await GitLabProvider("t")._paginate("http://gl/api/v4/x")
        assert len(calls) == 1


class TestPaginateEdgeCases:
    @pytest.mark.asyncio
    async def test_cursor_only_link_keeps_request_filters(self):
        calls: list = []
        responses = [
            _Resp([{"id": 1}], {"link": '<https://pub/api/v4/x?page_token=abc>; rel="next"'}),
            _Resp([]),
        ]
        with patch("mira.providers.gitlab.httpx.AsyncClient", _client_recording(responses, calls)):
            await GitLabProvider("t")._paginate(
                "http://gl/api/v4/x/repository/tree?recursive=true&pagination=keyset&ref=dev"
            )
        p = httpx.URL(calls[1][0]).params
        assert p["page_token"] == "abc"
        assert (p["ref"], p["recursive"], p["pagination"], p["per_page"]) == (
            "dev",
            "true",
            "keyset",
            "100",
        )

    @pytest.mark.asyncio
    async def test_unusable_link_falls_back_to_x_next_page(self):
        calls: list = []
        responses = [
            _Resp([{"id": 1}], {"link": '<https://pub/api/v4/x>; rel="next"', "x-next-page": "2"}),
            _Resp([{"id": 2}]),
        ]
        with patch("mira.providers.gitlab.httpx.AsyncClient", _client_recording(responses, calls)):
            out = await GitLabProvider("t")._paginate("http://gl/api/v4/x")
        assert out == [{"id": 1}, {"id": 2}]
        assert httpx.URL(calls[1][0]).params["page"] == "2"

    @pytest.mark.asyncio
    async def test_unusable_link_without_fallback_is_an_error(self):
        from mira.exceptions import ProviderError

        responses = [_Resp([{"id": 1}], {"link": '<https://pub/api/v4/x>; rel="next"'})]
        with (
            patch("mira.providers.gitlab.httpx.AsyncClient", _client_recording(responses, [])),
            pytest.raises(ProviderError),
        ):
            await GitLabProvider("t")._paginate("http://gl/api/v4/x")


class TestLinkVersusXNextPage:
    @pytest.mark.asyncio
    async def test_cursorless_link_does_not_override_x_next_page(self):
        calls: list = []
        responses = [
            _Resp(
                [{"id": 1}],
                {"link": '<https://pub/api/v4/x?per_page=100>; rel="next"', "x-next-page": "2"},
            ),
            _Resp([{"id": 2}], {"x-next-page": ""}),
        ]
        with patch("mira.providers.gitlab.httpx.AsyncClient", _client_recording(responses, calls)):
            out = await GitLabProvider("t")._paginate("http://gl/api/v4/x")
        assert out == [{"id": 1}, {"id": 2}]
        assert httpx.URL(calls[1][0]).params.get_list("page") == ["2"]
        assert httpx.URL(calls[1][0]).params.get_list("per_page") == ["100"]

    @pytest.mark.asyncio
    async def test_empty_continuation_value_falls_back_to_x_next_page(self):
        calls: list = []
        responses = [
            _Resp(
                [{"id": 1}],
                {
                    "link": '<https://pub/api/v4/x?page=&per_page=100>; rel="next"',
                    "x-next-page": "2",
                },
            ),
            _Resp([{"id": 2}], {"x-next-page": ""}),
        ]
        with patch("mira.providers.gitlab.httpx.AsyncClient", _client_recording(responses, calls)):
            out = await GitLabProvider("t")._paginate("http://gl/api/v4/x")
        assert out == [{"id": 1}, {"id": 2}]
        assert httpx.URL(calls[1][0]).params.get_list("page") == ["2"]

    @pytest.mark.asyncio
    async def test_link_cannot_replace_callers_filters(self):
        calls: list = []
        responses = [
            _Resp(
                [{"id": 1}],
                {"link": '<https://pub/api/v4/x?ref=evil&per_page=1&page_token=abc>; rel="next"'},
            ),
            _Resp([]),
        ]
        with patch("mira.providers.gitlab.httpx.AsyncClient", _client_recording(responses, calls)):
            await GitLabProvider("t")._paginate("http://gl/api/v4/x?ref=main")
        params = httpx.URL(calls[1][0]).params
        assert params.get_list("page_token") == ["abc"]
        assert params.get_list("ref") == ["main"]
        assert params.get_list("per_page") == ["100"]


class TestRepoTreeKeepsConfiguredHost:
    @pytest.mark.asyncio
    async def test_link_on_public_host_requests_internal_host(self):
        calls: list = []
        link = (
            "<https://public.example.com/api/v4/projects/grp%2Fproj/repository/tree"
            "?recursive=true&per_page=100&pagination=keyset&ref=main&page_token=next>"
            '; rel="next"'
        )
        responses = [
            MagicMock(
                status_code=200,
                headers={"link": link},
                json=MagicMock(return_value=[{"type": "blob", "path": "a.py"}]),
                raise_for_status=MagicMock(),
            ),
            MagicMock(
                status_code=200,
                headers={},
                json=MagicMock(return_value=[{"type": "blob", "path": "b.py"}]),
                raise_for_status=MagicMock(),
            ),
        ]

        client = AsyncMock()

        async def _get(url, headers=None, **kw):
            calls.append((str(url), dict(headers or {})))
            return responses[len(calls) - 1]

        client.get = _get
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)
        with patch("mira.platforms.fetch.httpx.AsyncClient", return_value=client):
            paths = await GitLabRepoFetcher("secret", "http://gitlab-internal/api/v4").repo_tree(
                "grp", "proj", "main"
            )
        assert paths == ["a.py", "b.py"]
        assert [httpx.URL(u).host for u, _ in calls] == ["gitlab-internal", "gitlab-internal"]
        assert httpx.URL(calls[1][0]).params["page_token"] == "next"
        assert all(h.get("PRIVATE-TOKEN") == "secret" for _, h in calls)


# ── C3: forbidden thread resolve is reported once ───────────────────


def _pr(owner="o1"):
    return PRInfo(
        title="t",
        description="",
        base_branch="main",
        head_branch="f",
        url=f"https://github.com/{owner}/r/pull/1",
        number=1,
        owner=owner,
        repo="r",
        head_sha="abc",
    )


def _provider(supplier=None):
    p = GitHubProvider.__new__(GitHubProvider)

    async def _tok():
        return "t"

    p._token_supplier = _tok if supplier is None else supplier
    return p


class TestResolveForbiddenOnce:
    @pytest.fixture(autouse=True)
    def _clear(self):
        gh._resolve_denied_until.clear()
        yield
        gh._resolve_denied_until.clear()

    @pytest.mark.asyncio
    async def test_one_warning_and_no_more_attempts(self, caplog):
        attempts = 0

        async def _post(self, url, **kw):
            nonlocal attempts
            attempts += 1
            return httpx.Response(
                200,
                json={
                    "errors": [
                        {
                            "type": "FORBIDDEN",
                            "message": "Resource not accessible by integration",
                        }
                    ]
                },
                request=httpx.Request("POST", url),
            )

        p = _provider()
        with (
            patch.object(httpx.AsyncClient, "post", _post),
            caplog.at_level(logging.WARNING, logger="mira.providers.github"),
        ):
            n = await p.resolve_threads(_pr(), [f"T{i}" for i in range(37)])
            assert n == 0
            assert attempts == 1  # stopped after the first forbidden
            # a later review in the same process does not even try
            n2 = await p.resolve_threads(_pr(), ["A", "B"])
            assert n2 == 0
            assert attempts == 1
        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warnings) == 1
        assert "Pull requests write permission" in warnings[0].getMessage()
        assert p.resolve_threads_denied(_pr()) is True
        assert p.resolve_threads_denied(_pr("other")) is False

    @pytest.mark.asyncio
    async def test_http_403_body_is_recognised(self, caplog):
        attempts = 0

        async def _post(self, url, **kw):
            nonlocal attempts
            attempts += 1
            return httpx.Response(
                403,
                json={"message": "Resource not accessible by integration"},
                request=httpx.Request("POST", url),
            )

        with (
            patch.object(httpx.AsyncClient, "post", _post),
            caplog.at_level(logging.WARNING, logger="mira.providers.github"),
        ):
            assert await _provider().resolve_threads(_pr(), ["A", "B"]) == 0
        assert attempts == 1
        assert len([r for r in caplog.records if r.levelno >= logging.WARNING]) == 1

    @pytest.mark.asyncio
    async def test_unrelated_403_is_not_a_denial(self):
        async def _post(self, url, **kw):
            return httpx.Response(
                403, json={"message": "rate limited"}, request=httpx.Request("POST", url)
            )

        with patch.object(httpx.AsyncClient, "post", _post):
            p = _provider()
            await p.resolve_threads(_pr(), ["A"])
        assert p.resolve_threads_denied(_pr()) is False

    @pytest.mark.asyncio
    async def test_denial_is_shared_by_repos_of_one_installation_only(self):
        import functools

        class _Auth:
            async def get_installation_token(self, installation_id):
                return "t"

        auth = _Auth()
        denied = _provider(functools.partial(auth.get_installation_token, 1))
        gh._note_resolve_denied(denied._denial_key(_pr()), "o1/r")
        sibling = _pr()
        sibling.repo = "other"
        assert denied.resolve_threads_denied(_pr()) is True
        assert denied.resolve_threads_denied(sibling) is True  # same installation
        again = _provider(functools.partial(_Auth().get_installation_token, 1))
        assert again.resolve_threads_denied(sibling) is True
        reinstalled = _provider(functools.partial(auth.get_installation_token, 2))
        assert reinstalled.resolve_threads_denied(_pr()) is False
        assert denied.resolve_threads_denied(_pr("o2")) is False

    def test_string_tokens_share_by_value_and_hold_no_secret(self):
        a, b = GitHubProvider("tok-A"), GitHubProvider("tok-A")
        c = GitHubProvider("tok-B")
        gh._note_resolve_denied(a._denial_key(_pr()), "o1/r")
        assert b.resolve_threads_denied(_pr()) is True
        assert c.resolve_threads_denied(_pr()) is False
        assert "tok-A" not in repr(list(gh._resolve_denied_until))

    def test_non_installation_credential_denial_stays_per_repo(self):
        p = GitHubProvider("tok-A")
        gh._note_resolve_denied(p._denial_key(_pr()), "o1/r")
        sibling = _pr()
        sibling.repo = "other"
        assert p.resolve_threads_denied(_pr()) is True
        assert p.resolve_threads_denied(sibling) is False

    def test_refreshing_an_existing_key_at_capacity_evicts_nothing_else(self):
        for i in range(gh._MAX_DENIAL_ENTRIES):
            gh._resolve_denied_until[("o", ("k", i))] = time.monotonic() + 100 + i
        first = ("o", ("k", 0))
        gh._note_resolve_denied(("o", ("k", 5)), "o")
        assert first in gh._resolve_denied_until
        assert len(gh._resolve_denied_until) == gh._MAX_DENIAL_ENTRIES

    def test_opaque_supplier_is_scoped_to_its_provider(self):
        async def _tok():
            return "t"

        a, b = GitHubProvider(_tok), GitHubProvider(_tok)
        gh._note_resolve_denied(a._denial_key(_pr()), "o1/r")
        assert a.resolve_threads_denied(_pr()) is True
        assert b.resolve_threads_denied(_pr()) is False

    def test_cache_is_bounded_and_drops_expired_without_a_lookup(self):
        gh._resolve_denied_until[("old", "x")] = 0.0
        for i in range(gh._MAX_DENIAL_ENTRIES + 50):
            gh._note_resolve_denied(("o", ("k", i)), "o")
        assert ("old", "x") not in gh._resolve_denied_until
        assert len(gh._resolve_denied_until) <= gh._MAX_DENIAL_ENTRIES

    @pytest.mark.asyncio
    async def test_retries_after_cooldown(self):
        gh._resolve_denied_until[_provider()._denial_key(_pr())] = 0.0  # long expired
        assert _provider().resolve_threads_denied(_pr()) is False

        async def _post(self, url, **kw):
            return httpx.Response(
                200,
                json={"data": {"resolveReviewThread": {"thread": {"id": "T", "isResolved": True}}}},
                request=httpx.Request("POST", url),
            )

        with patch.object(httpx.AsyncClient, "post", _post):
            assert await _provider().resolve_threads(_pr(), ["T"]) == 1

    @pytest.mark.asyncio
    async def test_other_errors_still_warn_per_thread(self, caplog):
        async def _post(self, url, **kw):
            return httpx.Response(
                200,
                json={"errors": [{"type": "NOT_FOUND", "message": "gone"}]},
                request=httpx.Request("POST", url),
            )

        with (
            patch.object(httpx.AsyncClient, "post", _post),
            caplog.at_level(logging.WARNING, logger="mira.providers.github"),
        ):
            assert await _provider().resolve_threads(_pr(), ["A", "B"]) == 0
        assert _provider().resolve_threads_denied(_pr()) is False
        assert len([r for r in caplog.records if "Failed to resolve thread" in r.getMessage()]) == 2


class TestThreadsLogging:
    @staticmethod
    async def _run(denied, caplog):
        from mira.core import threads
        from mira.models import UnresolvedThread

        t = UnresolvedThread(thread_id="T1", path="a.py", line=1, body="b")
        provider = MagicMock()
        provider.get_unresolved_bot_threads = AsyncMock(return_value=[t])
        provider.get_file_content = AsyncMock(return_value="x = 1")
        provider.resolve_threads = AsyncMock(return_value=0)
        provider.resolve_threads_denied = MagicMock(return_value=denied)
        with (
            patch.object(threads, "verify_fixes", AsyncMock(return_value=["T1"])),
            caplog.at_level(logging.INFO, logger="mira.core.threads"),
        ):
            await threads.resolve_verified_threads(provider, MagicMock(), _pr(), None, False)

    @pytest.mark.asyncio
    async def test_no_error_when_provider_denied(self, caplog):
        await self._run(True, caplog)
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]

    @pytest.mark.asyncio
    async def test_still_error_when_not_denied(self, caplog):
        await self._run(False, caplog)
        assert [r for r in caplog.records if r.levelno >= logging.ERROR]
