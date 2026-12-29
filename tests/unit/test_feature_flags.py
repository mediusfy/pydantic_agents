"""Feature flags over OpenFeature/OFREP: provider setup, product filter, experiment variants, /version."""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

import pytest
from openfeature import api
from openfeature.flag_evaluation import FlagResolutionDetails, Reason
from openfeature.provider import AbstractProvider, Metadata
from openfeature.provider.no_op_provider import NoOpProvider
from starlette.testclient import TestClient

from pydantic_agents import mcp_server
from pydantic_agents.core import feature_flags as ff
from pydantic_agents.core import limits
from pydantic_agents.core.settings import settings


class _StaticProvider(AbstractProvider):
    """Answers string flags from a dict of key -> (value, variant, metadata); unknown keys raise."""

    def __init__(self, flags: dict[str, tuple[str, str, dict[str, Any]]]) -> None:
        self.flags = flags
        self.calls: list[tuple[str, str | None]] = []

    def get_metadata(self) -> Metadata:
        return Metadata(name="static")

    def resolve_string_details(self, flag_key, default_value, evaluation_context=None):
        self.calls.append((flag_key, evaluation_context.targeting_key if evaluation_context else None))
        if flag_key == "explodes":
            raise RuntimeError("provider bug")
        if flag_key not in self.flags:
            from openfeature.exception import FlagNotFoundError

            raise FlagNotFoundError(f"{flag_key} not found")
        value, variant, meta = self.flags[flag_key]
        return FlagResolutionDetails(value=value, variant=variant, reason=Reason.SPLIT, flag_metadata=meta)

    def resolve_boolean_details(self, flag_key, default_value, evaluation_context=None):
        raise NotImplementedError

    def resolve_integer_details(self, flag_key, default_value, evaluation_context=None):
        raise NotImplementedError

    def resolve_float_details(self, flag_key, default_value, evaluation_context=None):
        raise NotImplementedError

    def resolve_object_details(self, flag_key, default_value, evaluation_context=None):
        raise NotImplementedError


_REAL_SET_PROVIDER = api.set_provider


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(settings, "flagd_ofrep_url", "")
    monkeypatch.setattr(settings, "experiment_flags", "")
    monkeypatch.setattr(ff, "_configured_url", None)
    yield
    _REAL_SET_PROVIDER(NoOpProvider())


def _use(monkeypatch, provider: AbstractProvider) -> None:
    """Install a provider and make configure_feature_flags() treat flagd as configured."""
    monkeypatch.setattr(settings, "flagd_ofrep_url", "http://flagd.test:8016")
    monkeypatch.setattr(ff, "_configured_url", "http://flagd.test:8016")
    api.set_provider(provider)


TAGGED = {"product": "pydantic-agents"}


def test_experiment_flag_keys_trims_and_dedupes(monkeypatch):
    monkeypatch.setattr(settings, "experiment_flags", " a, ,b,a ,c")
    assert ff.experiment_flag_keys() == ["a", "b", "c"]


def test_configure_without_url_keeps_defaults():
    assert ff.configure_feature_flags() is False


def test_configure_registers_ofrep_provider_once(monkeypatch):
    calls: list[Any] = []
    monkeypatch.setattr(api, "set_provider", lambda p: calls.append(p))
    monkeypatch.setattr(settings, "flagd_ofrep_url", "http://flagd.flagd.svc:8016/")
    assert ff.configure_feature_flags() is True
    assert ff.configure_feature_flags() is True
    assert len(calls) == 1
    assert type(calls[0]).__name__ == "OFREPProvider"


def test_configure_survives_a_broken_provider(monkeypatch):
    def boom(_p):
        raise RuntimeError("no provider")

    monkeypatch.setattr(api, "set_provider", boom)
    monkeypatch.setattr(settings, "flagd_ofrep_url", "http://flagd.test:8016")
    assert ff.configure_feature_flags() is False
    assert ff._configured_url is None


def test_evaluate_flag_serves_tagged_variant(monkeypatch):
    provider = _StaticProvider({"exp": ("b-value", "treatment", TAGGED)})
    _use(monkeypatch, provider)
    result = ff.evaluate_string_flag("exp", "dflt", "run-1")
    assert (result.value, result.variant) == ("b-value", "treatment")
    assert provider.calls == [("exp", "run-1")]


def test_evaluate_flag_ignores_other_products_and_missing_flags(monkeypatch):
    _use(monkeypatch, _StaticProvider({"other": ("x", "treatment", {"product": "notebook"}), "bare": ("y", "on", {})}))
    for key in ("other", "bare", "missing"):
        result = ff.evaluate_string_flag(key, "dflt", "run-1")
        assert (result.value, result.variant) == ("dflt", "")


def test_evaluate_flag_backstop_on_client_exception(monkeypatch):
    class _Broken:
        def get_string_details(self, *a, **k):
            raise RuntimeError("boom")

    monkeypatch.setattr(api, "get_client", lambda *_a, **_k: _Broken())
    result = ff.evaluate_string_flag("exp", "dflt", "run-1")
    assert (result.value, result.variant) == ("dflt", "")


def test_evaluate_experiments_only_answered_flags(monkeypatch):
    _use(monkeypatch, _StaticProvider({"a": ("1", "control", TAGGED), "b": ("2", "treatment", TAGGED)}))
    monkeypatch.setattr(settings, "experiment_flags", "a,explodes,b,missing")
    assert asyncio.run(ff.evaluate_experiments("run-1")) == {"a": "control", "b": "treatment"}


def test_evaluate_experiments_runs_flags_concurrently(monkeypatch):
    # Each lookup waits until all three are in flight; evaluated one after another, the barrier times out.
    barrier = threading.Barrier(3, timeout=5)

    class _Waiting(_StaticProvider):
        def resolve_string_details(self, flag_key, default_value, evaluation_context=None):
            barrier.wait()
            return super().resolve_string_details(flag_key, default_value, evaluation_context)

    _use(monkeypatch, _Waiting({k: ("1", f"v-{k}", TAGGED) for k in ("a", "b", "c")}))
    monkeypatch.setattr(settings, "experiment_flags", "a,b,c")
    assert asyncio.run(ff.evaluate_experiments("run-1")) == {"a": "v-a", "b": "v-b", "c": "v-c"}


def test_evaluate_experiments_no_calls_without_keys_target_or_flagd(monkeypatch):
    provider = _StaticProvider({"a": ("1", "control", TAGGED)})
    _use(monkeypatch, provider)
    assert asyncio.run(ff.evaluate_experiments("run-1")) == {}  # no EXPERIMENT_FLAGS
    monkeypatch.setattr(settings, "experiment_flags", "a")
    assert asyncio.run(ff.evaluate_experiments("")) == {}  # no targeting key
    monkeypatch.setattr(settings, "flagd_ofrep_url", "")
    assert asyncio.run(ff.evaluate_experiments("run-1")) == {}  # flagd not configured
    assert provider.calls == []


def test_current_variant_and_span_attributes():
    assert ff.current_variant("a", "control") == "control"
    token = ff.experiment_variants_var.set({"a": "treatment"})
    try:
        assert ff.current_variant("a") == "treatment"
    finally:
        ff.experiment_variants_var.reset(token)
    assert ff.variant_span_attributes({"a": "x"}) == {"variant.a": "x"}


def test_trace_metadata_tags_served_variants(monkeypatch):
    monkeypatch.setattr(settings, "model_provider", "litellm")
    run = limits.run_id_var.set("run-9")
    variants = ff.experiment_variants_var.set({"b": "treatment", "a": "control"})
    try:
        meta = limits.trace_model_settings("review")["extra_body"]["metadata"]  # type: ignore[index]
        assert meta["session_id"] == "run-9"
        assert meta["tags"] == ["variant.a:control", "variant.b:treatment"]
    finally:
        ff.experiment_variants_var.reset(variants)
        limits.run_id_var.reset(run)
    run = limits.run_id_var.set("run-10")
    try:
        meta = limits.trace_model_settings("review")["extra_body"]["metadata"]  # type: ignore[index]
        assert "tags" not in meta
    finally:
        limits.run_id_var.reset(run)


@pytest.mark.parametrize(
    ("sha", "version", "expected"),
    [
        ("", "", "dev"),
        ("0123456789abcdef", "", "0123456"),
        ("0123456789abcdef", "2026.12.29-0123456", "2026.12.29-0123456"),
    ],
)
def test_release_info_version_fallbacks(monkeypatch, sha, version, expected):
    monkeypatch.setattr(settings, "release_sha", sha)
    monkeypatch.setattr(settings, "release_version", version)
    monkeypatch.setattr(settings, "release_variant", "")
    info = ff.release_info()
    assert info["service"] == "pydantic-agents"
    assert info["version"] == expected
    assert info["flags"] == "defaults"


def test_version_route_is_open_without_token(monkeypatch):
    monkeypatch.setattr(settings, "release_sha", "0123456789abcdef")
    monkeypatch.setattr(settings, "release_version", "")
    monkeypatch.setenv("MCP_AUTH_TOKEN", "dummy-worker-tok")
    monkeypatch.setattr(settings, "mcp_auth_token", "dummy-worker-tok")
    assert mcp_server._authorize_request("/version", None) is None
    app = mcp_server.create_http_app()
    with TestClient(app, base_url="http://127.0.0.1:8080") as client:
        res = client.get("/version")
    assert res.status_code == 200
    assert res.headers["cache-control"] == "no-store"
    body = json.loads(res.text)
    assert body["sha"] == "0123456789abcdef" and body["version"] == "0123456"


def test_run_agent_serves_one_variant_per_run_and_resets(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock, patch

    _use(monkeypatch, _StaticProvider({"exp": ("v", "treatment", TAGGED)}))
    monkeypatch.setattr(settings, "experiment_flags", "exp")
    seen: list[str] = []

    async def fake_run(_name, _prompt):
        seen.append(ff.current_variant("exp", "none"))
        result = MagicMock()
        result.output = "ok"
        return result

    with (
        patch("pydantic_agents.mcp_server.registry") as reg,
        patch("pydantic_agents.mcp_server.retrieve_context", AsyncMock(return_value="")),
    ):
        reg.is_registered.return_value = True
        reg.run = AsyncMock(side_effect=fake_run)
        assert asyncio.run(mcp_server.run_agent_by_name("review", "task")) == "ok"
        # A delegated call inside a run keeps the run's variants instead of asking flagd again.
        token = ff.experiment_variants_var.set({"exp": "control"})
        try:
            asyncio.run(mcp_server.run_agent_by_name("review", "task"))
        finally:
            ff.experiment_variants_var.reset(token)
    assert seen == ["treatment", "control"]
    assert ff.experiment_variants_var.get() is None


def test_run_agent_without_flagd_url_never_evaluates(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock, patch

    monkeypatch.setattr(settings, "experiment_flags", "exp")
    monkeypatch.setattr(settings, "flagd_ofrep_url", "")
    seen: list[str] = []

    async def fake_run(_name, _prompt):
        seen.append(ff.current_variant("exp", "none"))
        result = MagicMock()
        result.output = "ok"
        return result

    with (
        patch("pydantic_agents.mcp_server.registry") as reg,
        patch("pydantic_agents.mcp_server.retrieve_context", AsyncMock(return_value="")),
        patch.object(ff, "evaluate_string_flag", side_effect=AssertionError("flagd must not be called")),
    ):
        reg.is_registered.return_value = True
        reg.run = AsyncMock(side_effect=fake_run)
        assert asyncio.run(mcp_server.run_agent_by_name("review", "task")) == "ok"
    assert seen == ["none"]
