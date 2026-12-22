"""Follow-ups from the 2026-12-22 agent review: log noise, the delegate size guard, embedding resources."""

import logging
import threading
import time

import pytest

from pydantic_agents.core import vector_db
from pydantic_agents.core.settings import settings


def test_mcp_request_logging_is_quiet():
    import pydantic_agents.mcp_server  # noqa: F401

    assert logging.getLogger("mcp.server.lowlevel.server").getEffectiveLevel() >= logging.WARNING


async def test_delegate_to_orchestration_agent_rejects_a_mispaste(monkeypatch):
    from pydantic_agents import mcp_server

    monkeypatch.setattr(settings, "agent_request_max_chars", 100)

    async def must_not_run(**kwargs):
        raise AssertionError("the agent ran")

    monkeypatch.setattr("pydantic_agents.core.registry.instrumented_query", must_not_run)
    out = await mcp_server.delegate_to_orchestration_agent("review", "c" * 80, "t" * 30)
    assert out.startswith("ERROR:") and "agent_request_max_chars" in out


def test_embedding_model_loads_once_under_concurrency(monkeypatch):
    loads = []

    class FakeModel:
        def __init__(self, name):
            time.sleep(0.05)
            loads.append(name)

    import types

    monkeypatch.setitem(
        __import__("sys").modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeModel)
    )
    monkeypatch.setattr(vector_db, "_embeddings", None)
    threads = [threading.Thread(target=vector_db._get_embeddings) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(loads) == 1


@pytest.mark.asyncio
async def test_litellm_calls_reuse_one_client():
    a = vector_db._http_client()
    b = vector_db._http_client()
    assert a is b
    await a.aclose()
    assert vector_db._http_client() is not a  # a closed client is replaced
