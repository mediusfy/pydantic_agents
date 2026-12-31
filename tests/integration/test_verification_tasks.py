"""Exercise the actual planner, QA tool, and model-output validation over MCP."""

import asyncio
import json
from types import SimpleNamespace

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


@pytest.mark.parametrize("requested_calls,expected", [(["sum_regression"], []), (["sum_ok", "sum_ok"], ["sum_ok"])])
async def test_wrong_or_duplicate_fixture_never_runs_extra_work(monkeypatch, requested_calls, expected):
    from pydantic_agents.agents import verification_tasks

    register_all_agents()
    actual = []
    original = verification_tasks.run_fixture

    async def record(fixture_id):
        actual.append(fixture_id)
        return await original(fixture_id)

    monkeypatch.setattr(verification_tasks, "run_fixture", record)
    calls = iter(requested_calls)

    def answer(messages, info):
        fixture_id = next(calls, None)
        if fixture_id:
            return ModelResponse(parts=[ToolCallPart("run_verification_fixture", {"fixture_id": fixture_id})])
        report = {"criterion_results": [{"criterion_id": "sum_ok", "passed": True}]}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, report)])

    with registry.get("qa_executor").override(model=FunctionModel(answer)):
        reply = await delegate_to_orchestration_agent("test_execution", '{"fixture_id":"sum_ok"}', PILOT_TASK)
    assert reply == "ERROR: unverified pilot result"
    assert actual == expected


@pytest.mark.parametrize("stage", ["module", "suite"])
async def test_outer_cancellation_reaps_active_child(stage, tmp_path, monkeypatch):
    import sys

    from pydantic_agents.core.tools import go_common, test_tools

    started = asyncio.Event()
    children = []

    async def launch(*args, cwd, **kwargs):
        child = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "import time; time.sleep(30)", cwd=cwd, start_new_session=True
        )
        children.append(child)
        started.set()
        return child

    if stage == "module":
        monkeypatch.setattr(go_common, "spawn_untrusted_subprocess", launch)
        operation = go_common.init_and_tidy(str(tmp_path))
    else:
        monkeypatch.setattr(test_tools, "spawn_untrusted_subprocess", launch)
        operation = test_tools.run_test_suite({}, {"example.test.js": ""})
    task = asyncio.create_task(operation)
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert children[0].returncode is not None
    finally:
        for child in children:
            if child.returncode is None:
                child.kill()
                await child.wait()


@pytest.mark.parametrize(
    "capability,context,budget",
    [
        ("test_execution", '{"fixture_id":"sum_ok"}', 110),
        ("planning", '{"approved":["go_test","go_race"]}', 30),
        ("infrastructure", '{"event":"timeout","server":"unknown","owned_ips":"unknown"}', 30),
    ],
)
async def test_pilot_deadline_is_scoped_and_expires_without_a_receipt(capability, context, budget, monkeypatch):
    from pydantic_agents.agents import verification_tasks
    from pydantic_agents.core.limits import run_id_var

    register_all_agents()
    previous = run_id_var.get()
    deadlines = []
    real_timeout = asyncio.timeout

    def expire(delay):
        deadlines.append(delay)
        return real_timeout(0)

    async def blocked_query(**kwargs):
        await asyncio.Event().wait()

    # Override only the module's clock. Cancellation still goes through a real timeout.
    monkeypatch.setattr(verification_tasks, "asyncio", SimpleNamespace(timeout=expire))
    monkeypatch.setattr(verification_tasks, "instrumented_query", blocked_query)
    result = await delegate_to_orchestration_agent(capability, context, PILOT_TASK)
    assert deadlines == [budget]
    assert result == "ERROR: unverified pilot result"
    assert run_id_var.get() == previous
