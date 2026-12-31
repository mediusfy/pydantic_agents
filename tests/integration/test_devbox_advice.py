"""Verify the narrow Devbox grant through a real MCP client and the agent registry."""

import json

import pytest
from mcp.shared.memory import create_connected_server_and_client_session
from pydantic_ai.models.test import TestModel

from pydantic_agents.core.registry import registry
from pydantic_agents.mcp_server import advise_devbox, mcp


@pytest.mark.parametrize("role", ["test_execution", "backend", "planner", "infrastructure", ""])
async def test_direct_call_rejects_other_capabilities(role):
    assert await advise_devbox(role, "{}") == "ERROR: unsupported Devbox capability"


async def test_only_advisory_roles_are_accessible():
    async with create_connected_server_and_client_session(mcp._mcp_server) as client:
        tool = next(t for t in (await client.list_tools()).tools if t.name == "advise_devbox")
        props = tool.inputSchema["properties"]
        assert set(props) == {"capability", "context"}
        assert set(props["capability"]["enum"]) == {"test_recommendation", "execution_manager"}
        denied = await client.call_tool("advise_devbox", {"capability": "test_execution", "context": "{}"})
        assert denied.isError


@pytest.mark.parametrize(
    "context",
    [
        '{"stage":"plan","approved":["go_test"],"results":{},"source":"private"}',
        '{"stage":"plan","stage":"assess","approved":["go_test"],"results":{}}',
        '{"stage":"plan","approved":["shell"],"results":{}}',
        " " * 2049,
    ],
)
async def test_invalid_payloads_do_not_reach_the_manager(context):
    assert await advise_devbox("execution_manager", context) == "ERROR: invalid verification request"


async def test_devbox_recommendation_and_assessment():
    observations = {
        "schema_version": 1,
        "language": "go",
        "mandatory_task_ids": ["go_test"],
        "optional_task_ids": ["go_race"],
        "go_concurrency": "present",
        "touches_shared_state": "present",
        "write_synchronization": "not_observed",
    }
    recommendation = {"decision": "add", "extra_task_ids": ["go_race"], "rationale": "Shared writes."}
    advice = {"order": ["go_test", "go_race"], "explanation": "Run the baseline first."}
    with (
        registry.get("test_recommendation").override(model=TestModel(call_tools=[], custom_output_args=recommendation)),
        registry.get("execution_manager").override(model=TestModel(call_tools=[], custom_output_args=advice)),
    ):
        async with create_connected_server_and_client_session(mcp._mcp_server) as client:
            response = await client.call_tool(
                "advise_devbox", {"capability": "test_recommendation", "context": json.dumps(observations)}
            )
            assert not response.isError
            assert json.loads(response.content[0].text) == recommendation
            for stage, results, verdict in [("plan", {}, "planned"), ("assess", {"go_race": "failed"}, "failed")]:
                context = {"stage": stage, "approved": advice["order"], "results": results}
                response = await client.call_tool(
                    "advise_devbox", {"capability": "execution_manager", "context": json.dumps(context)}
                )
                assert not response.isError
                result = json.loads(response.content[0].text)
                assert result["advice"] == advice
                assert result["verdict"] == verdict
                assert result["run_id"].startswith("verification_")
