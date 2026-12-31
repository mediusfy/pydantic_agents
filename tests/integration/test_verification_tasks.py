"""Exercise the actual planner, QA tool, and model-output validation over MCP."""

import json

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from pydantic_agents.agents.registration import register_all_agents
from pydantic_agents.agents.verification_tasks import PILOT_TASK
from pydantic_agents.core.registry import registry
from pydantic_agents.mcp_server import delegate_to_orchestration_agent


@pytest.mark.parametrize("dependency", [True, False])
async def test_planner_cannot_delegate_or_emit_commands(dependency):
    register_all_agents()
    tools = []

    def answer(messages, info):
        tools.extend(t.name for t in info.function_tools)
        steps = [
            {"id": "go_test", "capability": "test_execution", "prompt": "discard me", "dependencies": []},
            {
                "id": "go_race",
                "capability": "test_execution",
                "prompt": "discard me",
                "dependencies": ["go_test"] if dependency else [],
            },
        ]
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"goal": "pilot", "tasks": steps})])

    with registry.get("planner").override(model=FunctionModel(answer)):
        raw = await delegate_to_orchestration_agent("planning", '{"approved":["go_race","go_test"]}', PILOT_TASK)
    assert tools == []
    if dependency:
        receipt = json.loads(raw)
        assert receipt.pop("run_id").startswith("pilot_")
        assert receipt == {"order": ["go_test", "go_race"]}
    else:
        assert raw == "ERROR: unverified pilot result"


@pytest.mark.parametrize(
    "fixture_id,reported,invoke",
    [("sum_ok", True, True), ("sum_regression", False, True), ("sum_regression", True, True), ("sum_ok", True, False)],
)
async def test_qa_can_only_report_observed_fixture_results(fixture_id, reported, invoke):
    register_all_agents()
    offered = []
    observed = []

    def answer(messages, info):
        offered.append([t.name for t in info.function_tools])
        observed.extend(part.content for msg in messages for part in msg.parts if isinstance(part, ToolReturnPart))
        if invoke and len(offered) == 1:
            return ModelResponse(parts=[ToolCallPart("run_verification_fixture", {"fixture_id": fixture_id})])
        report = {"criterion_results": [{"criterion_id": fixture_id, "passed": reported}]}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, report)])

    with registry.get("qa_executor").override(model=FunctionModel(answer)):
        raw = await delegate_to_orchestration_agent(
            "test_execution", json.dumps({"fixture_id": fixture_id}), PILOT_TASK
        )
    assert offered and all(names == ["run_verification_fixture"] for names in offered)
    expected = "passed" if fixture_id == "sum_ok" else "failed"
    assert observed == ([expected] if invoke else [])
    if not invoke or reported != (expected == "passed"):
        assert raw == "ERROR: unverified pilot result"
    else:
        receipt = json.loads(raw)
        assert receipt.pop("run_id").startswith("pilot_")
        assert receipt == {"scope": "synthetic", "fixture_id": fixture_id, "result": expected}


@pytest.mark.parametrize(
    "capability,context,owner",
    [
        ("test_execution", '{"fixture_id":"sum_ok","source":"private"}', None),
        ("test_execution", '{"fixture_id":"unknown"}', None),
        ("planning", '{"approved":["go_test"]}', None),
        ("planning", '{"approved":["go_test","go_race"]}', "devops"),
        ("devops", "{}", None),
    ],
)
async def test_pilot_rejects_expansion(capability, context, owner):
    response = await delegate_to_orchestration_agent(capability, context, PILOT_TASK, owner)
    assert response.startswith("ERROR:") and "private" not in response
