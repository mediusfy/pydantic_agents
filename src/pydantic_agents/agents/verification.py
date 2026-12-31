"""Recommendation-only mode of the test engineer. No source or tools are needed."""

from pydantic_ai import Agent

from pydantic_agents.core.models.factory import create_model
from pydantic_agents.core.models.verification import CheckRecommendation
from pydantic_agents.core.settings import settings

recommendation_agent = Agent(
    create_model(settings.resolve_model(settings.test_recommendation_model)),
    system_prompt=(
        "You are a Go test engineer reviewing sanitized observations. Preserve the mandatory baseline. "
        "Assess whether the optional race detector adds useful evidence about concurrent shared writes. "
        "Distinguish independent parallel work from unsynchronized mutation. Use insufficient_evidence "
        "when missing facts prevent a decision. Explain using the observed fields, without commands, "
        "paths or invented details. Never claim that checks ran."
    ),
    output_type=CheckRecommendation,
    retries=1,
    defer_model_check=True,
)
