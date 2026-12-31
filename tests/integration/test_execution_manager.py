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
async def test_direct_manager_rejects_changed_checks(order):
    register_all_agents()
    context = json.dumps({"stage": "plan", "approved": ["go_test", "go_race"], "results": {}})
    output = {"order": order, "explanation": "Assistant claims success."}
    with (
        registry.get("execution_manager").override(model=TestModel(call_tools=[], custom_output_args=output)),
        pytest.raises(ValueError, match="Manager changed|Baseline must precede"),
    ):
        await registry.run("execution_manager", context)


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


async def test_manager_timeout_leaves_existing_job_releasable(tmp_path, monkeypatch):
    import asyncio

    from pydantic_ai.models.function import FunctionModel

    from pydantic_agents.core.settings import settings
    from pydantic_agents.core.verification_claims import ClaimStore, execution_key

    register_all_agents()
    db = ClaimStore(tmp_path / "jobs.db")
    key = execution_key("pilot", "1" * 40, ["go_test"], "v1")
    claim = db.claim("scope", "owner", key)
    db.record("scope", "owner", claim.attempt, "running")
    entered = asyncio.Event()
    previous = run_id_var.get()

    async def stalled(messages, info):
        assert not info.function_tools
        entered.set()
        await asyncio.sleep(10)
        pytest.fail("Manager exceeded the deadline")

    monkeypatch.setattr(settings, "agent_timeout_seconds", 0.15)
    monkeypatch.setattr(settings, "agent_transport_attempts", 1)
    context = json.dumps({"stage": "assess", "approved": ["go_test"], "results": {"go_test": "cancelled"}})
    with registry.get("execution_manager").override(model=FunctionModel(stalled)):
        async with asyncio.timeout(3):
            task = asyncio.create_task(delegate_to_orchestration_agent("execution_manager", context, MANAGER_TASK))
            await entered.wait()
            db.record("scope", "owner", claim.attempt, "released", exit_code=130)
            assert await task == "ERROR: execution manager unavailable"
    assert run_id_var.get() == previous
    released = ClaimStore(tmp_path / "jobs.db").claim("scope", "owner", key)
    assert not released.start and released.state == "released" and released.result == 130


async def test_two_manager_plans_share_one_real_local_run(tmp_path):
    import asyncio
    import subprocess

    from pydantic_agents.core.verification_claims import ClaimStore, execution_key

    (tmp_path / "go.mod").write_text("module fixture\n\ngo 1.21\n")
    (tmp_path / "sum_test.go").write_text(
        'package fixture\nimport "testing"\nfunc TestSum(t *testing.T){if 1+2!=3 { t.Error("sum") }}\n'
    )
    jobs = tmp_path / "jobs.db"
    requested = ["go_test", "go_race"]
    left, right = await asyncio.gather(
        manage({"stage": "plan", "approved": requested, "results": {}}),
        manage({"stage": "plan", "approved": requested[::-1], "results": {}}),
    )
    plans = [json.loads(left), json.loads(right)]
    assert plans[0]["run_id"] != plans[1]["run_id"]
    keys = [execution_key("pilot", "1" * 40, plan["advice"]["order"], "v1") for plan in plans]
    submissions = await asyncio.gather(
        *(
            asyncio.to_thread(ClaimStore(jobs).claim, "mac", plan["run_id"], key)
            for plan, key in zip(plans, keys, strict=True)
        )
    )
    assert submissions[0].attempt == submissions[1].attempt
    assert sum(claim.start for claim in submissions) == 1
    commands = {"go_test": ["go", "test", "./..."], "go_race": ["go", "test", "-race", "./..."]}
    results = {}
    for plan, claim in zip(plans, submissions, strict=True):
        if not claim.start:
            continue
        owner = plan["run_id"]
        db = ClaimStore(jobs)
        db.record("mac", owner, claim.attempt, "running")
        for check in plan["advice"]["order"]:
            command = commands[check]
            run = subprocess.run(command, cwd=tmp_path, timeout=120, capture_output=True, check=False)
            results[check] = "passed" if run.returncode == 0 else "failed"
        db.record("mac", owner, claim.attempt, "released", exit_code=int("failed" in results.values()))
    for plan, key in zip(plans, keys, strict=True):
        receipt = ClaimStore(jobs).claim("mac", plan["run_id"], key)
        assert not receipt.start and receipt.state == "released" and receipt.result == 0
    assessment = await manage({"stage": "assess", "approved": requested, "results": results})
    assert json.loads(assessment)["verdict"] == "passed"


@pytest.mark.parametrize("role", ["test_recommendation", "execution_manager"])
async def test_structured_contracts_refuse_owner_substitution(role):
    from pydantic_agents.core.registry import STRUCTURED_CONTRACTS

    _, question = STRUCTURED_CONTRACTS[role]
    result = await delegate_to_orchestration_agent(role, "{}", question, owner="devops")
    assert result == "ERROR: invalid verification owner"
