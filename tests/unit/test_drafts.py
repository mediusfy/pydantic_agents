"""Sub-agent code drafts: the calling agent references them in its Artifact instead of re-emitting the code."""

import itertools
import json
from types import SimpleNamespace

import pytest
from pydantic_ai import ModelRetry
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from pydantic_agents.core import drafts
from pydantic_agents.core.models.core import Artifact


@pytest.fixture(autouse=True)
def _fresh_store(monkeypatch):
    monkeypatch.setattr(drafts, "_drafts", drafts.OrderedDict())
    monkeypatch.setattr(drafts, "_next_id", itertools.count(1))


def _ctx(run_id="run-1", partial=False):
    return SimpleNamespace(run_id=run_id, partial_output=partial)


def test_a_saved_draft_expands_into_the_artifact():
    note = drafts.save_draft(_ctx(), "<template/>")
    assert "`@draft:d1`" in note

    art = Artifact(agent_name="frontend", files={"src/A.vue": "@draft:d1", "src/B.ts": "export {}"})
    out = drafts.expand_drafts(_ctx(), art)

    assert out.files == {"src/A.vue": "<template/>", "src/B.ts": "export {}"}


def test_drafts_are_per_run():
    drafts.save_draft(_ctx("run-1"), "mine")
    art = Artifact(agent_name="frontend", files={"a.vue": "@draft:d1"})
    with pytest.raises(ModelRetry, match="names no draft"):
        drafts.expand_drafts(_ctx("run-2"), art)


def test_a_reference_inside_other_text_is_left_alone():
    drafts.save_draft(_ctx(), "code")
    art = Artifact(agent_name="frontend", files={"README.md": "see @draft:d1 for the component"})
    assert drafts.expand_drafts(_ctx(), art).files["README.md"] == "see @draft:d1 for the component"


def test_without_a_run_id_nothing_is_stored():
    assert drafts.save_draft(SimpleNamespace(run_id=None), "code") == ""
    assert not drafts._drafts


def test_the_store_keeps_only_recent_runs(monkeypatch):
    monkeypatch.setattr(drafts, "_MAX_RUNS", 2)
    for run in ("r1", "r2", "r3"):
        drafts.save_draft(_ctx(run), run)
    assert list(drafts._drafts) == ["r2", "r3"]


def test_partial_outputs_pass_through():
    art = Artifact(agent_name="frontend", files={"a.vue": "@draft:d9"})
    assert drafts.expand_drafts(_ctx(partial=True), art) is art


async def test_the_frontend_agent_returns_the_writer_code_without_repeating_it():
    """End to end: the parent calls create_component, then answers with a reference; the output holds the code."""
    from pydantic_agents.agents.frontend import _component_writer, frontend_agent

    seen_tool_result = {}

    def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [p for m in messages for p in getattr(m, "parts", []) if isinstance(p, ToolReturnPart)]
        if not returns:
            args = {"component_name": "Card", "requirements": "a card", "test_id": "card"}
            return ModelResponse(parts=[ToolCallPart("create_component", args)])
        seen_tool_result["text"] = returns[-1].content
        out = {"agent_name": "frontend", "files": {"src/Card.vue": "@draft:d1"}}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, json.dumps(out))])

    with (
        _component_writer.override(model=TestModel(custom_output_text='```vue\n<template data-testid="card"/>\n```')),
        frontend_agent.override(model=FunctionModel(parent)),
    ):
        result = await frontend_agent.run("build a card")

    assert "`@draft:d1`" in seen_tool_result["text"]
    assert result.output.files == {"src/Card.vue": '<template data-testid="card"/>'}


async def test_an_unknown_reference_makes_the_model_retry_with_full_content():
    from pydantic_agents.agents.test_eng import test_eng_agent

    calls = {"n": 0}

    def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls["n"] += 1
        content = "@draft:d7" if calls["n"] == 1 else "test('x', () => {})"
        out = {"agent_name": "test_eng", "files": {"e2e/x.spec.ts": content}}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, json.dumps(out))])

    with test_eng_agent.override(model=FunctionModel(parent)):
        result = await test_eng_agent.run("write tests")

    assert calls["n"] == 2
    assert result.output.files == {"e2e/x.spec.ts": "test('x', () => {})"}


def test_an_evicted_run_never_gets_its_old_ids_back(monkeypatch):
    """A run evicted and recreated must not reuse d1, or an earlier @draft:d1 would expand to different code."""
    monkeypatch.setattr(drafts, "_MAX_RUNS", 1)
    drafts.save_draft(_ctx("long"), "original")  # d1
    drafts.save_draft(_ctx("other"), "x")  # evicts "long"
    note = drafts.save_draft(_ctx("long"), "newer")
    assert "@draft:d1" not in note

    art = Artifact(agent_name="frontend", files={"a.vue": "@draft:d1"})
    with pytest.raises(ModelRetry):
        drafts.expand_drafts(_ctx("long"), art)


def test_the_per_run_draft_cap_returns_no_reference(monkeypatch):
    monkeypatch.setattr(drafts, "_MAX_DRAFTS_PER_RUN", 1)
    assert drafts.save_draft(_ctx(), "first")
    assert drafts.save_draft(_ctx(), "second") == ""
    assert list(drafts._drafts["run-1"].values()) == ["first"]


def test_a_reference_with_surrounding_whitespace_expands():
    drafts.save_draft(_ctx(), "code")
    art = Artifact(agent_name="frontend", files={"a.vue": "  @draft:d1\n"})
    assert drafts.expand_drafts(_ctx(), art).files["a.vue"] == "code"
