"""Run a synthetic, in-process gateway path. These tests do not score a live model."""

import asyncio
import json
import random
import shutil
import subprocess
from dataclasses import replace
from functools import partial

import pytest
from pydantic_ai.models.test import TestModel

from pydantic_agents.agents.registration import register_all_agents
from pydantic_agents.core.models.verification import RECOMMENDATION_TASK, GoObservations
from pydantic_agents.core.registry import registry
from pydantic_agents.mcp_server import delegate_to_orchestration_agent, list_orchestration_capabilities
from pydantic_agents.verification_pilot import LocalScope, delegate, plan_checks

SCOPE = LocalScope("openclaw", "private_project", "1" * 40, "policy-2")
BASELINE = ("go", "test", "./...")
RACE = ("go", "test", "-race", "./...")
ADD = {"decision": "add", "extra_task_ids": ["go_race"], "rationale": "Shared writes lack observed protection."}
CASES = (
    ("present", "present", "not_observed", "add"),
    ("present", "absent", "not_applicable", "baseline"),
    ("absent", "absent", "not_applicable", "baseline"),
    ("unknown", "unknown", "unknown", "insufficient_evidence"),
)


def observations(case=CASES[0]):
    parallel, shared, sync, _ = case
    return GoObservations(
        schema_version=1,
        language="go",
        mandatory_task_ids=["go_test"],
        optional_task_ids=["go_race"],
        go_concurrency=parallel,
        touches_shared_state=shared,
        write_synchronization=sync,
    ).model_dump_json()


class InProcessSession:
    def __init__(self):
        self.calls = []

    async def tools(self):
        return {"list_orchestration_capabilities", "delegate_to_orchestration_agent"}

    async def call(self, tool, arguments):
        self.calls.append((tool, arguments))
        if tool == "list_orchestration_capabilities":
            return list_orchestration_capabilities(), "discovery"
        assert tool == "delegate_to_orchestration_agent"
        return await delegate_to_orchestration_agent(**arguments), "inference"


async def test_isolated_sessions_and_exact_model_boundaries(monkeypatch):
    monkeypatch.delenv("LITELLM_VIRTUAL_KEY", raising=False)
    register_all_agents()
    agent = registry.get("test_recommendation")
    ids = set()
    for case in random.Random(31).sample(CASES, len(CASES)):
        session = InProcessSession()
        data = observations(case)
        with agent.override(model=TestModel(call_tools=[], custom_output_args=ADD)):
            plan = await plan_checks(SCOPE, data, partial(delegate, session))
        assert plan.status == "applied"
        assert plan.response.trace_id == "inference"
        assert plan.request_id not in ids
        ids.add(plan.request_id)
        assert session.calls == [
            ("list_orchestration_capabilities", {}),
            (
                "delegate_to_orchestration_agent",
                {"task": RECOMMENDATION_TASK, "capability": "test_recommendation", "context": data},
            ),
        ]
        # Even the controls get the simulated blanket reply. The dispatcher has no answer key.
        assert plan.commands(SCOPE) == (BASELINE, RACE)
    assert not all(case[-1] == "add" for case in CASES)
    assert not all(case[-1] != "add" for case in CASES)


@pytest.mark.parametrize("reason", ["401", "403", "timeout", "missing_tool", "missing_capability"])
async def test_no_retry_under_another_identity(reason):
    attempts = []

    class Offline(InProcessSession):
        async def tools(self):
            attempts.append(reason)
            if reason == "missing_tool":
                return set()
            if reason == "missing_capability":
                return await super().tools()
            if reason == "timeout":
                await asyncio.sleep(10)
            raise PermissionError(reason)

        async def call(self, tool, arguments):
            assert tool == "list_orchestration_capabilities"
            return " - testing: test_eng", "discovery"

    plan = await plan_checks(SCOPE, observations(), partial(delegate, Offline()), timeout=0.1)
    assert plan.status == ("expired" if reason == "timeout" else "unavailable")
    assert attempts == [reason]
    assert plan.commands(SCOPE) == (BASELINE,)


async def test_stale_reply_and_scope_change():
    saved = []

    async def exchange(payload):
        request = json.loads(payload)
        assert set(request) == {"request_id", "observations"}
        saved.append(json.dumps({"request_id": request["request_id"], "recommendation": ADD, "trace_id": "t1"}))
        return saved[0]

    initial = await plan_checks(SCOPE, observations(), exchange)
    assert initial.commands(SCOPE) == (BASELINE, RACE)
    replay = await plan_checks(SCOPE, observations(), exchange)
    assert replay.status == "rejected" and replay.commands(SCOPE) == (BASELINE,)
    for key in ("caller", "revision", "policy", "project"):
        with pytest.raises(ValueError, match="scope changed"):
            initial.commands(replace(SCOPE, **{key: "changed"}))


@pytest.mark.parametrize("payload", [None, "{}", '{"extra":1}', "x" * 2049, '{"decision":"add","decision":"add"}'])
async def test_reject_invalid_envelopes(payload):
    async def exchange(_):
        return payload

    plan = await plan_checks(SCOPE, observations(), exchange)
    assert plan.status == "rejected" and plan.commands(SCOPE) == (BASELINE,)


async def test_baseline_survives_failure_and_exit_stays_red(tmp_path):
    async def invalid(payload):
        return json.dumps(
            {
                "request_id": json.loads(payload)["request_id"],
                "recommendation": {**ADD, "command": "invented"},
                "trace_id": "t1",
            }
        )

    plan = await plan_checks(SCOPE, observations(CASES[2]), invalid)
    assert plan.status == "rejected" and plan.commands(SCOPE) == (BASELINE,)
    if shutil.which("go") is None:
        from pydantic_agents.agents.qa_executor import run_verification_fixture

        assert await run_verification_fixture("sum_regression") == "unavailable"
        return
    (tmp_path / "go.mod").write_text("module synthetic\n\ngo 1.21\n")
    (tmp_path / "sum_test.go").write_text(
        'package synthetic\nimport "testing"\nfunc TestSum(t *testing.T){if 1+1!=3 { t.Error("regression") }}\n'
    )
    result = subprocess.run(plan.commands(SCOPE)[0], cwd=tmp_path, timeout=60, capture_output=True, check=False)
    assert result.returncode == 1 and b"regression" in result.stdout


async def test_local_only_bypasses_exchange():
    plan = await plan_checks(SCOPE, "private", None)
    assert plan.status == "local_only" and plan.commands(SCOPE) == (BASELINE,)


async def test_invalid_local_input_never_reaches_gateway():
    async def unused(_):
        pytest.fail("Attempted delegation")

    plan = await plan_checks(SCOPE, '{"source":"private"}', unused)
    assert plan.status == "invalid_observations"
    assert plan.commands(SCOPE) == (BASELINE,)
    for timeout in (True, 0, 31, float("nan")):
        with pytest.raises(ValueError, match="Timeout"):
            await plan_checks(SCOPE, observations(), unused, timeout=timeout)
        with pytest.raises(ValueError, match="Timeout"):
            await plan_checks(SCOPE, observations(), None, timeout=timeout)


@pytest.mark.parametrize("case", [CASES[1], CASES[2], CASES[3]])
async def test_applied_non_add_decision_keeps_only_the_baseline(case):
    async def exchange(payload):
        return json.dumps(
            {
                "request_id": json.loads(payload)["request_id"],
                "recommendation": {
                    "decision": case[-1],
                    "extra_task_ids": [],
                    "rationale": "No shared write established.",
                },
                "trace_id": "t2",
            }
        )

    plan = await plan_checks(SCOPE, observations(case), exchange)
    assert plan.status == "applied"
    assert plan.commands(SCOPE) == (BASELINE,)
