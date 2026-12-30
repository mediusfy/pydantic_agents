"""Exercise the gateway's closed manager contract and deterministic verdicts."""

import json

import pytest
from pydantic_ai.models.test import TestModel

from pydantic_agents.agents.registration import register_all_agents
from pydantic_agents.core.exceptions import ValidationError
from pydantic_agents.core.limits import run_id_var
from pydantic_agents.core.models.execution import MANAGER_TASK
from pydantic_agents.core.registry import registry
from pydantic_agents.mcp_server import delegate_to_orchestration_agent, run_agent_by_name


async def manage(context, order=("go_test", "go_race")):
    register_all_agents()
    agent = registry.get("execution_manager")
    output = {"order": list(order), "explanation": "Assistant claims success."}
    with agent.override(model=TestModel(call_tools=[], custom_output_args=output)):
        return await delegate_to_orchestration_agent("execution_manager", json.dumps(context), MANAGER_TASK)


@pytest.mark.parametrize(
    "stage,results,verdict",
    [
        ("plan", {}, "planned"),
        ("assess", {"go_test": "passed"}, "incomplete"),
        ("assess", {"go_test": "failed"}, "failed"),
        ("assess", {"go_test": "passed", "go_race": "cancelled"}, "incomplete"),
        ("assess", {"go_test": "passed", "go_race": "unknown"}, "incomplete"),
        ("assess", {"go_test": "passed", "go_race": "passed"}, "passed"),
    ],
)
async def test_verdict_comes_from_evidence(stage, results, verdict):
    previous = run_id_var.get()
    receipt = json.loads(await manage({"stage": stage, "approved": ["go_race", "go_test"], "results": results}))
    assert receipt["run_id"].startswith("verification_")
    assert receipt["verdict"] == verdict
    assert receipt["advice"]["order"] == ["go_test", "go_race"]
    assert run_id_var.get() == previous


@pytest.mark.parametrize("order", [["go_test"], ["go_race", "go_test"], ["go_test", "go_test"]])
async def test_manager_cannot_change_approved_work(order):
    assert (await manage({"stage": "plan", "approved": ["go_test", "go_race"], "results": {}}, order)).startswith(
        "ERROR:"
    )


@pytest.mark.parametrize(
    "change",
    [
        {"approved": ["go_race"]},
        {"approved": ["go_test", "go_test"]},
        {"stage": "plan", "results": {"go_test": "passed"}},
        {"results": {"go_race": "passed"}},
        {"log": "private"},
        {"stage": "delete"},
    ],
)
async def test_manager_rejects_malformed_or_private_context(change):
    context = {"stage": "assess", "approved": ["go_test"], "results": {}} | change
    result = await manage(context)
    assert result.startswith("ERROR:") and "private" not in result


async def test_no_generic_enrichment():
    register_all_agents()
    with pytest.raises(ValidationError):
        await run_agent_by_name("execution_manager", "private")
    assert (await delegate_to_orchestration_agent("execution_manager", "{}", "private")).startswith("ERROR:")
