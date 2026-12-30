"""The planner is told which capabilities exist and cannot return a plan that plan_and_execute could not run."""

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, RetryPromptPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from pydantic_agents.agents.planner_agent import _capability_list
from pydantic_agents.agents.registration import register_all_agents
from pydantic_agents.core.planning import Plan, Task, plan_problems
from pydantic_agents.core.registry import STRUCTURED_ONLY, registry

CAPS = {"existing_code", "review", "backend"}


def _plan(*tasks: Task) -> Plan:
    return Plan(goal="g", tasks=list(tasks))


def _task(task_id: str, capability: str = "backend", deps: list[str] | None = None) -> Task:
    return Task(id=task_id, capability=capability, prompt="p", dependencies=deps or [])


@pytest.fixture(scope="module", autouse=True)
def _agents() -> None:
    register_all_agents()


def test_a_runnable_plan_has_no_problems() -> None:
    plan = _plan(_task("t1", "existing_code"), _task("t2", "review", ["t1"]))
    assert plan_problems(plan, CAPS) == []


@pytest.mark.parametrize(
    ("plan", "expected"),
    [
        (_plan(), "no tasks"),
        (_plan(_task(" ")), "non-empty id"),
        (_plan(_task("t1"), _task("t1")), "repeated: t1"),
        (_plan(_task("t1", "code_generation")), "unknown capability 'code_generation'"),
        (_plan(_task("t1", "planning")), "asks the planner itself"),
        (_plan(_task("t1", deps=["t1"])), "depends on itself"),
        (_plan(_task("t1", deps=["t9"])), "not in the plan: t9"),
        (_plan(_task("t1", deps=["t2"]), _task("t2", deps=["t1"])), "cycle"),
    ],
    ids=["empty", "blank id", "duplicate id", "unknown capability", "planner capability", "self", "dangling", "cycle"],
)
def test_plan_problems_names_what_is_wrong(plan: Plan, expected: str) -> None:
    problems = plan_problems(plan, CAPS)
    assert any(expected in p for p in problems), problems


def test_a_long_chain_is_not_a_cycle() -> None:
    plan = _plan(_task("a"), _task("b", deps=["a"]), _task("c", deps=["a", "b"]), _task("d", deps=["c"]))
    assert plan_problems(plan, CAPS) == []


def test_instructions_list_all_generic_non_planner_capabilities() -> None:
    text = _capability_list(None)  # type: ignore[arg-type]
    for cap, _owners in registry.capabilities():
        if cap in STRUCTURED_ONLY:
            assert cap not in text
        elif cap in {"plan", "planning"}:
            assert f" {cap}," not in text and not text.rstrip().endswith(cap)
        else:
            assert cap in text
    assert "- service_engineer: " in text


async def test_an_unrunnable_plan_is_sent_back_once_and_the_fixed_plan_returned() -> None:
    bad = {"goal": "g", "tasks": [{"id": "t1", "capability": "code_generation", "prompt": "p", "dependencies": []}]}
    good = {"goal": "g", "tasks": [{"id": "t1", "capability": "existing_code", "prompt": "p", "dependencies": []}]}
    retries: list[str] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        retries.extend(
            str(p.content) for m in messages for p in getattr(m, "parts", []) if isinstance(p, RetryPromptPart)
        )
        args = good if retries else bad
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])

    agent = registry.get("planner")
    with agent.override(model=FunctionModel(model)):
        result = await registry.run("planner", "Create a plan to achieve this goal: g", timeout_seconds=10)

    assert result.output.tasks[0].capability == "existing_code"
    assert len(retries) == 1 and "unknown capability 'code_generation'" in retries[0]
