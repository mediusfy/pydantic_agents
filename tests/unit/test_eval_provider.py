"""evals/provider.py: every case runs on one long-lived loop, whatever loop promptfoo calls it from."""

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

_PATH = Path(__file__).resolve().parents[2] / "evals" / "provider.py"


@pytest.fixture
def provider(monkeypatch):
    spec = importlib.util.spec_from_file_location("eval_provider_under_test", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "register_all_agents", lambda: None)
    yield module
    if module._loop is not None and not module._loop.is_closed():
        module._loop.call_soon_threadsafe(module._loop.stop)


def _fake_run(seen):
    async def run(agent, prompt, timeout_seconds):
        seen.append((asyncio.get_running_loop(), agent, timeout_seconds))
        usage = SimpleNamespace(input_tokens=3, output_tokens=2)
        return SimpleNamespace(output=f"{agent}:{prompt}", usage=lambda: usage)

    return run


def test_cases_in_separate_event_loops_share_one_agent_loop(provider, monkeypatch):
    seen = []
    monkeypatch.setattr(provider.registry, "run", _fake_run(seen))
    options = {"config": {"agent": "review"}}

    # promptfoo starts a new event loop for each call; the agent work must not follow it.
    first = asyncio.run(provider.call_api("a", options, {}))
    second = asyncio.run(provider.call_api("b", options, {}))

    assert (first["output"], second["output"]) == ("review:a", "review:b")
    assert first["tokenUsage"] == {"prompt": 3, "completion": 2, "total": 5}
    assert seen[0][0] is seen[1][0] and not seen[0][0].is_closed()


def test_a_provider_can_set_its_own_timeout(provider, monkeypatch):
    seen = []
    monkeypatch.setattr(provider.registry, "run", _fake_run(seen))
    asyncio.run(provider.call_api("x", {"config": {"agent": "backend", "timeout_seconds": 840}}, {}))
    asyncio.run(provider.call_api("x", {"config": {"agent": "review"}}, {}))
    assert [s[2] for s in seen] == [840.0, provider._EVAL_TIMEOUT_SECONDS]


def test_a_timeout_on_the_agent_loop_is_reported(provider, monkeypatch):
    async def slow(*_a, **_k):
        raise TimeoutError

    monkeypatch.setattr(provider.registry, "run", slow)
    out = asyncio.run(provider.call_api("x", {"config": {"agent": "cto", "timeout_seconds": 5}}, {}))
    assert out == {"error": "agent 'cto' timed out after 5s"}


def test_missing_agent_config(provider):
    assert asyncio.run(provider.call_api("x", {}, {})) == {"error": "provider config.agent is required"}


def test_each_provider_s_agent_timeout_ends_before_promptfoo_kills_the_worker(provider):
    """Otherwise promptfoo kills the worker with no error, the failure the agent timeout exists to prevent."""
    import yaml

    config = yaml.safe_load((_PATH.parents[1] / "promptfooconfig.yaml").read_text())
    for p in config["providers"]:
        cfg = p.get("config", {})
        agent_s = float(cfg.get("timeout_seconds") or provider._EVAL_TIMEOUT_SECONDS)
        worker_s = float(cfg.get("timeout", 300_000)) / 1000
        assert agent_s < worker_s, p["label"]


def test_a_list_of_models_goes_out_as_json(provider, monkeypatch):
    import json

    from pydantic import BaseModel

    class Story(BaseModel):
        id: str

    async def run(*_a, **_k):
        usage = SimpleNamespace(input_tokens=0, output_tokens=0)
        return SimpleNamespace(output=[Story(id="ORDERS-01")], usage=lambda: usage)

    monkeypatch.setattr(provider.registry, "run", run)
    out = asyncio.run(provider.call_api("x", {"config": {"agent": "ba"}}, {}))
    assert json.loads(out["output"]) == [{"id": "ORDERS-01"}]


def test_text_output_is_passed_through(provider, monkeypatch):
    async def run(*_a, **_k):
        usage = SimpleNamespace(input_tokens=0, output_tokens=0)
        return SimpleNamespace(output="plain text", usage=lambda: usage)

    monkeypatch.setattr(provider.registry, "run", run)
    assert asyncio.run(provider.call_api("x", {"config": {"agent": "docs"}}, {}))["output"] == "plain text"
