from collections import Counter

from pydantic import BaseModel, Field


class Task(BaseModel):
    """A single, executable task in a larger plan."""

    id: str = Field(description="A unique identifier for the task.")
    capability: str = Field(description="The specific capability required to perform the task.")
    prompt: str = Field(description="A detailed prompt for the agent performing the task.")
    dependencies: list[str] = Field(
        default_factory=list, description="A list of task IDs that must be completed before this task can start."
    )


class Plan(BaseModel):
    """A multi-step plan to achieve a high-level goal."""

    goal: str = Field(description="The high-level goal the plan is designed to achieve.")
    tasks: list[Task] = Field(description="A list of tasks that make up the plan.")


# The planner's own capabilities: a plan task that asks for another plan would recurse instead of doing work.
PLANNER_CAPABILITIES = frozenset({"plan", "planning"})


def plan_problems(plan: Plan, capabilities: set[str] | frozenset[str]) -> list[str]:
    """What stops ``plan_and_execute`` from running this plan; empty when it can run.

    Checked: a task id is non-empty and unique, its capability is one of ``capabilities`` (and not the planner's
    own), and its dependencies name other tasks of the plan without a cycle. An unknown capability used to fail only
    when its task ran, after the tasks before it had spent their tokens; a dangling or circular dependency left the
    plan stuck after the rest had run.
    """
    if not plan.tasks:
        return ["the plan has no tasks"]
    problems: list[str] = []
    ids = [t.id for t in plan.tasks]
    if any(not i.strip() for i in ids):
        problems.append("every task needs a non-empty id")
    duplicates = sorted(i for i, n in Counter(ids).items() if n > 1)
    if duplicates:
        problems.append(f"task ids must be unique; repeated: {', '.join(duplicates)}")
    known = set(ids)
    for task in plan.tasks:
        if task.capability in PLANNER_CAPABILITIES:
            problems.append(f"task {task.id!r} asks the planner itself ({task.capability!r}); pick a doing capability")
        elif task.capability not in capabilities:
            problems.append(f"task {task.id!r} has unknown capability {task.capability!r}")
        if task.id in task.dependencies:
            problems.append(f"task {task.id!r} depends on itself")
        missing = [d for d in task.dependencies if d not in known]
        if missing:
            problems.append(f"task {task.id!r} depends on tasks that are not in the plan: {', '.join(missing)}")
    if not problems and _has_cycle(plan):
        problems.append("the dependencies form a cycle")
    return problems


def _has_cycle(plan: Plan) -> bool:
    deps = {t.id: set(t.dependencies) for t in plan.tasks}
    done: set[str] = set()
    while True:
        ready = {i for i, d in deps.items() if i not in done and d <= done}
        if not ready:
            return len(done) < len(deps)
        done |= ready
