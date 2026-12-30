"""Tool-free adviser. Only the local dispatcher may claim, submit or cancel jobs."""

from pydantic_ai import Agent

from pydantic_agents.core.models.execution import ExecutionAdvice
from pydantic_agents.core.models.factory import create_model
from pydantic_agents.core.settings import settings

execution_manager_agent = Agent(
    create_model(settings.resolve_model(settings.execution_manager_model)),
    system_prompt=(
        "Coordinate the approved Go checks. Always list every approved check once, go_test first. "
        "When planning, explain the order without claiming anything ran. When assessing, identify "
        "failed, missing, cancelled or unknown results by task ID. Never report a pass without "
        "complete evidence. Give concise advice only. No shell commands, deployment or provider actions."
    ),
    output_type=ExecutionAdvice,
    defer_model_check=True,
    retries=1,
)
