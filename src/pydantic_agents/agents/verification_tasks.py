"""Restricted planning, QA and SRE modes for the synthetic Devbox pilot."""

import json
import uuid
from asyncio import timeout as task_timeout
from typing import Literal, get_args

from pydantic_agents.agents.qa_executor import FixtureID
from pydantic_agents.agents.qa_executor import run_verification_fixture as run_fixture
from pydantic_agents.core.exceptions import AgentExecutionError, AgentNotFoundError
from pydantic_agents.core.limits import run_id_var
from pydantic_agents.core.models.core import Artifact, TestRunReport
from pydantic_agents.core.models.verification import ClosedMessage
from pydantic_agents.core.planning import Plan
from pydantic_agents.core.registry import instrumented_query, registry

PILOT_TASK = "Devbox synthetic verification v1"
ADVICE_TIMEOUT_SECONDS = 30
# A cold Go suite alone can take 60s. Leave room for setup and both model turns
# while keeping the entire reproduction inside the pilot client's 120s deadline.
REPRODUCTION_TIMEOUT_SECONDS = 110
PLAN_PROMPT = (
    "Plan exactly two tasks with capability test_execution. Use IDs go_test and go_race. "
    "The baseline must finish before the optional race check. Do not execute anything."
)


class FixtureRequest(ClosedMessage):
    fixture_id: FixtureID


class PlanRequest(ClosedMessage):
    approved: list[Literal["go_test", "go_race"]]


async def _plan(context: str) -> dict[str, object]:
    request = PlanRequest.parse_payload(context)
    if sorted(request.approved) != ["go_race", "go_test"]:
        raise ValueError("Both checks must already be approved")
    with registry.get("planner").override(tools=[], toolsets=[]):
        raw = await instrumented_query(
            capability="planning", owner="planner", prompt=PLAN_PROMPT, span_name="devbox.plan"
        )
    plan = Plan.model_validate_json(raw)
    steps = [(task.id, task.capability, task.dependencies) for task in plan.tasks]
    if steps != [("go_test", "test_execution", []), ("go_race", "test_execution", ["go_test"])]:
        raise ValueError("Invalid pilot dependencies")
    # Discard model-authored prompts. The Mac alone maps approved IDs to commands.
    return {"order": [task.id for task in plan.tasks]}


async def _reproduce(context: str) -> dict[str, object]:
    request = FixtureRequest.parse_payload(context)
    evidence: list[str] = []

    async def run_verification_fixture(fixture_id: FixtureID) -> str:
        """Run the requested preinstalled synthetic fixture exactly once."""
        if fixture_id != request.fixture_id or evidence:
            raise ValueError("Unexpected or duplicate fixture")
        evidence.append("unavailable")
        evidence[0] = await run_fixture(fixture_id)
        return evidence[0]

    with registry.get("qa_executor").override(tools=[run_verification_fixture], toolsets=[]):
        raw = await instrumented_query(
            capability="test_execution",
            owner="qa_executor",
            prompt=f"Run the built-in Devbox fixture {request.fixture_id}. Use its ID as the only criterion ID.",
            span_name="devbox.reproduce",
        )
    report = TestRunReport.model_validate_json(raw)
    if not evidence or evidence[0] not in {"passed", "failed"}:
        raise ValueError("Missing fixture evidence")
    expected = [(request.fixture_id, evidence[0] == "passed")]
    if report.unexecuted_criterion_ids or [(r.criterion_id, r.passed) for r in report.criterion_results] != expected:
        raise ValueError("QA result disagrees with the fixture runner")
    return {"scope": "synthetic", "fixture_id": request.fixture_id, "result": evidence[0]}


class Incident(ClosedMessage):
    event: Literal["provisioning_failed", "timeout", "connection_lost", "release_failed"]
    server: Literal["present", "absent", "unknown"]
    owned_ips: Literal["present", "absent", "unknown"]


IncidentRisk = Literal["retained_ip", "active_worker", "uncertain_ownership", "job_failure"]
IncidentRecommendation = Literal["verify_inventory", "inspect_job", "escalate"]


class Diagnosis(ClosedMessage):
    risk: IncidentRisk
    recommendation: IncidentRecommendation


async def _diagnose(context: str) -> dict[str, object]:
    """Advisory only. Neither provider identifiers nor actions are part of this interface."""
    incident = Incident.parse_payload(context)
    prompt = (
        "Classify this synthetic Devbox incident after cleanup has started. Return an Artifact with "
        "agent_name sre, empty files and exactly two metadata fields. "
        f"Choose risk from {', '.join(get_args(IncidentRisk))}. "
        f"Choose recommendation from {', '.join(get_args(IncidentRecommendation))}. "
        "Do not retry, allocate, cancel or delete anything.\n" + incident.model_dump_json()
    )
    with registry.get("sre").override(tools=[], toolsets=[]):
        raw = await instrumented_query(
            capability="infrastructure", owner="sre", prompt=prompt, span_name="devbox.diagnose"
        )
    artifact = Artifact.model_validate_json(raw)
    if artifact.agent_name != "sre" or artifact.files:
        raise ValueError("Unexpected incident artifact")
    advice = Diagnosis.model_validate(artifact.metadata)
    return {"scope": "synthetic", "advice": advice.model_dump()}


async def run_pilot_task(capability: str, owner: str | None, context: str) -> str:
    """Reject unsupported combinations before consulting any specialist."""
    token = run_id_var.set(f"pilot_{uuid.uuid4().hex}")
    try:
        timeout = REPRODUCTION_TIMEOUT_SECONDS if capability == "test_execution" else ADVICE_TIMEOUT_SECONDS
        async with task_timeout(timeout):
            if capability == "planning" and owner in (None, "planner"):
                result = await _plan(context)
            elif capability == "test_execution" and owner in (None, "qa_executor"):
                result = await _reproduce(context)
            elif capability == "infrastructure" and owner in (None, "sre"):
                result = await _diagnose(context)
            else:
                return "ERROR: unsupported pilot request"
        return json.dumps({"run_id": run_id_var.get(), **result})
    except (AgentExecutionError, AgentNotFoundError, TimeoutError, ValueError):
        return "ERROR: unverified pilot result"
    finally:
        run_id_var.reset(token)
