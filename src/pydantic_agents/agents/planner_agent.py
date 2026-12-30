from typing import Any

from pydantic_ai import Agent, ModelRetry, RunContext

from pydantic_agents.core.models.factory import create_model
from pydantic_agents.core.planning import PLANNER_CAPABILITIES, Plan, plan_problems
from pydantic_agents.core.settings import settings

system_prompt = """You are a Planner Agent. Your job is to decompose high-level goals into a structured,
executable multi-step plan. For each step, identify the required agent capability,
a detailed prompt for that agent, and any task dependencies.

Analyze the goal carefully and break it into the minimal number of discrete steps needed.
Each step must be achievable by a single agent capability, chosen from the list of available capabilities below;
a step that needs a capability not on that list cannot run.
Dependencies define order: if step B depends on step A's output, list A's task ID in B's dependencies.
A task receives the results of the tasks it depends on, so its prompt need not repeat them.
"""

planner_agent = Agent(
    create_model(settings.resolve_model(settings.planner_model)),
    system_prompt=system_prompt,
    output_type=Plan,
    defer_model_check=True,
    retries=settings.agent_retries,
)


def _available_capabilities() -> dict[str, list[str]]:
    """Capability -> owning agents, from the live registry, without the planner's own."""
    from pydantic_agents.core.registry import STRUCTURED_ONLY, registry

    return {
        cap: owners
        for cap, owners in registry.capabilities()
        if cap not in PLANNER_CAPABILITIES and cap not in STRUCTURED_ONLY
    }


@planner_agent.instructions
def _capability_list(ctx: RunContext[Any]) -> str:  # noqa: ARG001 - pydantic_ai instructions signature
    by_agent: dict[str, list[str]] = {}
    for cap, owners in _available_capabilities().items():
        for owner in owners:
            by_agent.setdefault(owner, []).append(cap)
    if not by_agent:
        return ""
    lines = [f"- {agent}: {', '.join(caps)}" for agent, caps in sorted(by_agent.items())]
    return "## Available capabilities, by the agent that serves them\n" + "\n".join(lines)


@planner_agent.output_validator
def _require_runnable_plan(ctx: RunContext[Any], plan: Plan) -> Plan:  # noqa: ARG001 - pydantic_ai validator signature
    """Retry a plan that plan_and_execute could not run: unknown capabilities, bad ids or dependencies."""
    problems = plan_problems(plan, set(_available_capabilities()))
    if problems:
        raise ModelRetry("The plan cannot run: " + "; ".join(problems) + ". Fix these and return the whole plan.")
    return plan
