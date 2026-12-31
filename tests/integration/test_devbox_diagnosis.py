"""Agent advice must neither confer authority nor block independent release."""

import asyncio
import json

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel

from pydantic_agents.agents.registration import register_all_agents
from pydantic_agents.agents.verification_tasks import PILOT_TASK, Diagnosis
from pydantic_agents.core.registry import registry
from pydantic_agents.mcp_server import delegate_to_orchestration_agent
from scripts.devbox_lease import Inventory, LeaseBook, Release

INCIDENT = {"event": "release_failed", "server": "absent", "owned_ips": "present"}
ADVICE = {"risk": "retained_ip", "recommendation": "verify_inventory"}


async def diagnose(context=INCIDENT, owner="sre"):
    return await delegate_to_orchestration_agent("infrastructure", json.dumps(context), PILOT_TASK, owner)


@pytest.mark.parametrize("owner", ["sre", None])
async def test_slow_diagnosis_cannot_delay_release(tmp_path, owner):
    register_all_agents()
    marker = "a" * 32
    ledger = LeaseBook(tmp_path / "monitor")
    ledger.register("pilot", marker, now=10, deadline=100, timeout=30, cleanup_margin=10)
    ledger.bind(marker, "worker", Inventory("pilot", {"worker": marker}, {"ip": marker}, True), now=15)
    pending = Inventory("pilot", {}, {"ip": marker}, True)
    assert ledger.reconcile(marker, pending, now=100) == Release("pilot", marker, "primary_ip", "ip")
    started = asyncio.Event()
    proceed = asyncio.Event()
    prompts = []

    async def stalled(messages, info):
        assert not info.function_tools
        prompts.extend(p.content for msg in messages for p in msg.parts if isinstance(p, UserPromptPart))
        started.set()
        await proceed.wait()
        artifact = {"agent_name": "sre", "files": {}, "metadata": ADVICE}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, artifact)])

    with registry.get("sre").override(model=FunctionModel(stalled)):
        async with asyncio.timeout(5):
            task = asyncio.create_task(diagnose(owner=owner))
            try:
                await started.wait()
                assert ledger.pending() is not None
                assert ledger.reconcile(marker, Inventory("pilot", {}, {}, True), now=101) is None
                assert ledger.pending() is None and not task.done()
            finally:
                proceed.set()
            result = json.loads(await task)
    assert len(prompts) == 1 and marker not in prompts[0]
    for field, schema in Diagnosis.model_json_schema()["properties"].items():
        assert f"Choose {field} from {', '.join(schema['enum'])}." in prompts[0]
    assert json.loads(prompts[0].splitlines()[-1]) == INCIDENT
    assert result.pop("run_id").startswith("pilot_")
    assert result == {"scope": "synthetic", "advice": ADVICE}


@pytest.mark.parametrize(
    "extra",
    [
        {"files": {"plan": "private"}},
        {"agent_name": "devops"},
        {"metadata": {**ADVICE, "release": True}},
        {"metadata": {**ADVICE, "recommendation": "retry"}},
    ],
)
async def test_no_files_or_operational_decisions(extra):
    register_all_agents()
    artifact = {"agent_name": "sre", "files": {}, "metadata": ADVICE} | extra
    with registry.get("sre").override(model=TestModel(call_tools=[], custom_output_args=artifact)):
        assert await diagnose() == "ERROR: unverified pilot result"


@pytest.mark.parametrize("extra", [{"project": "private"}, {"server": "id"}, {"event": "delete"}, {"log": "private"}])
async def test_only_closed_incident_states(extra):
    assert await diagnose(INCIDENT | extra) == "ERROR: unverified pilot result"


async def test_diagnosis_rejects_unapproved_owner():
    assert await diagnose(owner="devops") == "ERROR: unsupported pilot request"
