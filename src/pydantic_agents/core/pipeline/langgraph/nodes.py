import logging
from collections.abc import Callable
from typing import Any

from pydantic_agents.core.adapters.agents import AgentProviderPort
from pydantic_agents.core.limits import pipeline_usage_var
from pydantic_agents.core.models.core import FailureReport, PipelineState, UserStory
from pydantic_agents.core.pipeline.config import BLUEPRINTS, PipelineConfig
from pydantic_agents.core.pipeline.context import ContextFrame
from pydantic_agents.core.session_recorder import recorder
from pydantic_agents.core.stages.advisory_stage import AdvisoryStage
from pydantic_agents.core.stages.ba_stage import BAStage
from pydantic_agents.core.stages.implementation_stage import ImplementationStage
from pydantic_agents.core.stages.merge_stage import MergeStage
from pydantic_agents.core.stages.quality_gate_stage import QualityGateStage

logger = logging.getLogger(__name__)


def _usage_delta() -> dict[str, int]:
    usage = pipeline_usage_var.get()
    if usage is None:
        return {}
    return {
        "total_input_tokens": usage.input_tokens,
        "total_output_tokens": usage.output_tokens,
        "total_requests": usage.requests,
    }


def _make_error(state: PipelineState, agent_name: str, message: str) -> dict:
    return {
        "errors": [*state.errors, f"{agent_name}: {message}"],
        "failure_report": FailureReport(
            source=agent_name,
            error_type="runtime_error",
            trace=message,
        ),
        **_usage_delta(),
    }


async def _run_recorded_node(
    state: PipelineState,
    config: PipelineConfig,
    stage: Any,
    stage_name: str,
    prompt: str,
    build_update: Callable[[PipelineState], tuple[ContextFrame, dict[str, Any]]],
    *,
    include_usage: bool = True,
) -> dict[str, Any]:
    """Run ``stage`` inside a recorded span, building the LangGraph state update or error dict."""
    async with recorder.record_span(
        run_id=state.run_id,
        agent_name=stage_name,
        pipeline_stage=stage_name,
        prompt=prompt,
    ) as rec:
        try:
            new_state = await stage.run(state, config)
            rec.set_output(new_state)
            cf, fields = build_update(new_state)
            history = [*state.context_history, cf] if state.context_history else [cf]
            update: dict[str, Any] = {
                **fields,
                "stage": stage_name,
                "active_context": cf,
                "context_history": history,
            }
            if include_usage:
                update.update(_usage_delta())
            return update
        except Exception as e:
            logger.exception("%s stage failed: %s", stage_name, e)
            rec.abort_run(str(e))
            return _make_error(state, stage_name, str(e))


async def ba_node(
    state: PipelineState,
    config: PipelineConfig,
    provider: AgentProviderPort,
) -> dict:
    stage = BAStage()
    stage.agent_provider = provider

    def _build(new_state: PipelineState) -> tuple[ContextFrame, dict[str, Any]]:
        if not new_state.user_stories:
            logger.warning("BA returned no stories")
        notes = [f"Defined requirements for project: {config.project}"]
        if new_state.user_stories:
            notes.extend(f"Story: {us.title}" for us in new_state.user_stories)
        cf = ContextFrame(
            output=f"Generated {len(new_state.user_stories)} user stories.",
            memory_notes=notes,
        )
        return cf, {"user_stories": new_state.user_stories, "errors": new_state.errors}

    return await _run_recorded_node(state, config, stage, "ba", config.requirement or "", _build)


async def advisory_node(
    state: PipelineState,
    config: PipelineConfig,
    provider: AgentProviderPort,
) -> dict:
    stage = AdvisoryStage()
    stage.agent_provider = provider
    prompt = "\n".join(s.gherkin for s in (state.user_stories or []))

    def _build(new_state: PipelineState) -> tuple[ContextFrame, dict[str, Any]]:
        notes = [f"Advisory ({k}): {v[:100]}..." for k, v in new_state.advisory_results.items()]
        cf = ContextFrame(
            output=f"CTO Advisory completed. Approved: {new_state.cto_approved}.",
            memory_notes=notes,
        )
        return cf, {"advisory_results": new_state.advisory_results, "cto_approved": new_state.cto_approved}

    return await _run_recorded_node(state, config, stage, "advisory", prompt, _build)


def _seed_story_if_needed(state: PipelineState, config: PipelineConfig) -> PipelineState:
    """When a blueprint skips BA, seed a single user story from the requirement so implementation has work."""
    bp = BLUEPRINTS.get(config.blueprint, {})
    stages = {str(getattr(s, "value", s)) for s in (bp.get("stages") or [])}
    req = config.requirement or state.requirement
    if "ba" not in stages and not state.user_stories and req:
        story = UserStory(id="US-001", title=req[:80], gherkin=req)
        return state.model_copy(update={"user_stories": [story]})
    return state


async def implementation_node(
    state: PipelineState,
    config: PipelineConfig,
    provider: AgentProviderPort,
) -> dict:
    seeded = _seed_story_if_needed(state, config)
    stage = ImplementationStage()
    stage.agent_provider = provider

    def _build(new_state: PipelineState) -> tuple[ContextFrame, dict[str, Any]]:
        files: list[str] = []
        for art in new_state.artifacts or []:
            if art.files:
                files.extend(art.files.keys())
        cf = ContextFrame(
            output=f"Implementation stage generated {len(new_state.artifacts or [])} artifacts.",
            modified_files=files,
        )
        return cf, {
            "user_stories": new_state.user_stories,
            "artifacts": new_state.artifacts,
            "failure_report": new_state.failure_report,
            "feedback": new_state.feedback,
            "refinement_attempts": seeded.refinement_attempts + 1,
        }

    return await _run_recorded_node(seeded, config, stage, "implementation", config.requirement or "", _build)


async def quality_gate_node(
    state: PipelineState,
    config: PipelineConfig,
    provider: AgentProviderPort,
) -> dict:
    stage = QualityGateStage()
    stage.agent_provider = provider

    def _build(new_state: PipelineState) -> tuple[ContextFrame, dict[str, Any]]:
        cf = ContextFrame(
            output=f"Quality Gate validation complete. Approved: {new_state.approved}.",
            memory_notes=[f"Feedback: {new_state.feedback}"] if new_state.feedback else [],
        )
        return cf, {
            "approved": new_state.approved,
            "failure_report": new_state.failure_report,
            "feedback": new_state.feedback,
        }

    return await _run_recorded_node(state, config, stage, "quality_gate", "Quality gate check", _build)


async def merge_node(
    state: PipelineState,
    config: PipelineConfig,
) -> dict:
    stage = MergeStage()

    def _build(new_state: PipelineState) -> tuple[ContextFrame, dict[str, Any]]:
        cf = ContextFrame(output=f"Merge stage complete. Approved: {new_state.approved}.")
        return cf, {"approved": new_state.approved}

    return await _run_recorded_node(
        state, config, stage, "merge", "Merge artifacts into project", _build, include_usage=False
    )
