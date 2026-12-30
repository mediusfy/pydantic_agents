"""Use the real MCP and registry path with only the language model replaced."""

import json

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel

from pydantic_agents.agents.qa_executor import run_verification_fixture
from pydantic_agents.agents.registration import register_all_agents
from pydantic_agents.core.models.verification import RECOMMENDATION_TASK, CheckRecommendation, GoObservations
from pydantic_agents.core.registry import registry
from pydantic_agents.mcp_server import delegate_to_orchestration_agent, list_orchestration_capabilities


@pytest.mark.parametrize(
    "parallel,shared,sync,decision",
    [
        ("present", "present", "not_observed", "add"),
        ("present", "absent", "not_applicable", "baseline"),
        ("absent", "absent", "not_applicable", "baseline"),
        ("unknown", "unknown", "unknown", "insufficient_evidence"),
    ],
)
async def test_blind_requests_preserve_only_observations(parallel, shared, sync, decision):
    register_all_agents()
    assert "test_recommendation: test_recommendation" in list_orchestration_capabilities()
    assert registry.owners_of("testing") == ["test_eng"]
    context = GoObservations(
        schema_version=1,
        language="go",
        mandatory_task_ids=["go_test"],
        optional_task_ids=["go_race"],
        go_concurrency=parallel,
        touches_shared_state=shared,
        write_synchronization=sync,
    )
    captured = []
    output = {"decision": decision, "extra_task_ids": ["go_race"] if decision == "add" else [], "rationale": sync}

    def answer(messages, info):
        assert not info.function_tools
        captured.extend(p.content for m in messages for p in m.parts if isinstance(p, UserPromptPart))
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, output)])

    agent = registry.get("test_recommendation")
    with agent.override(model=FunctionModel(answer)):
        raw = await delegate_to_orchestration_agent(
            "test_recommendation", json.dumps(context.model_dump(), indent=2), RECOMMENDATION_TASK
        )
    assert CheckRecommendation.parse_payload(raw).model_dump() == output
    assert captured == [f"{context.model_dump_json()}\n{RECOMMENDATION_TASK}"]


@pytest.mark.parametrize("context,task", [('{"source":"private"}', RECOMMENDATION_TASK), ("{}", "private")])
async def test_invalid_delegation_fails_before_inference(context, task):
    response = await delegate_to_orchestration_agent("test_recommendation", context, task)
    assert response.startswith("ERROR:") and "private" not in response


@pytest.mark.parametrize("fixture_id,expected", [("sum_ok", "passed"), ("sum_regression", "failed")])
async def test_qa_executes_real_bounded_go_fixture(fixture_id, expected):
    assert await run_verification_fixture(fixture_id) == expected


@pytest.mark.parametrize("error", ["runner missing", ""])
async def test_fixture_without_evidence_is_unavailable(monkeypatch, error):
    from pydantic_agents.core.tools import test_tools

    async def unavailable(files, test_files):
        return test_tools.TestRunResult(False, "private compiler output", error)

    monkeypatch.setattr(test_tools, "run_test_suite", unavailable)
    assert await run_verification_fixture("sum_ok") == "unavailable"


@pytest.mark.parametrize("names", ["", "test_recommendation", "test_recommendation,review"])
async def test_no_context_enriching_entrypoint(monkeypatch, names):
    from pydantic_agents import mcp_server
    from pydantic_agents.core.exceptions import ValidationError

    register_all_agents()
    registered = set()

    def register(name):
        registered.add(name)
        return lambda fn: fn

    monkeypatch.setattr(mcp_server.settings, "enabled_mcp_agents", names)
    monkeypatch.setattr(mcp_server.mcp, "tool", register)
    mcp_server._register_agent_mcp_tools()
    assert "run_test_recommendation" not in registered
    assert ("run_review" in registered) == (not names or "review" in names)
    with pytest.raises(ValidationError, match="structured delegation"):
        await mcp_server.run_agent_by_name("test_recommendation", "private")


async def test_registry_rejects_unstructured_recommendations():
    register_all_agents()
    with pytest.raises(ValueError, match="Invalid verification message"):
        await registry.run("test_recommendation", "private")


async def test_fixed_task_required_even_for_valid_observations():
    context = GoObservations(
        schema_version=1,
        language="go",
        mandatory_task_ids=["go_test"],
        optional_task_ids=["go_race"],
        go_concurrency="absent",
        touches_shared_state="absent",
        write_synchronization="not_applicable",
    )
    reply = await delegate_to_orchestration_agent("test_recommendation", context.model_dump_json(), "private")
    assert reply == "ERROR: expected the fixed recommendation question"


@pytest.mark.parametrize("name", ["execution_manager", "test_recommendation"])
async def test_verification_excluded_from_generic_discovery(name):
    from pydantic_agents.agents.planner_agent import _available_capabilities
    from pydantic_agents.core.agy_bridge.agent_sync import build_agent_definition
    from pydantic_agents.core.agy_bridge.bridge_agent import BridgeAgent
    from pydantic_agents.core.agy_bridge.server import _handle_command
    from pydantic_agents.core.exceptions import AgentNotFoundError
    from pydantic_agents.core.tools.a2a_tools import delegate_to_agent, discover_agent_capabilities

    register_all_agents()
    assert name not in _available_capabilities()
    assert name not in discover_agent_capabilities(None)
    assert (await delegate_to_agent(None, name, "private", {})) == "ERROR: use structured MCP delegation"
    with pytest.raises(AgentNotFoundError):
        BridgeAgent.from_registry(name)
    assert build_agent_definition(name) == {}
    listing = await _handle_command({"command": "list-agents"})
    agents = {item["name"] for item in listing["response"]["agents"]}
    assert "review" in agents and name not in agents
    assert "error" in await _handle_command({"command": "get-agent", "agent_name": name})
