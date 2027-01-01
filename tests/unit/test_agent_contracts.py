"""Offline contract tests: every registered agent, run end to end through ``registry.run`` with a fake model.

The model is the only thing faked. The deps factory, lazy tool attachment, output schema, output validators, usage
limits and the provider's retry and concurrency guards all run as in production, so these catch an agent that cannot
produce its own ``output_type``, a tool sent to the model without a description, or a prompt and tool surface that
grew past its budget. What the model *says* is the evals' job (``promptfooconfig.yaml``), not this file's.
"""

import json
from typing import Any, get_args, get_origin

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, SystemPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from pydantic_agents.agents.registration import register_all_agents
from pydantic_agents.core.registry import registry

# Characters each agent sends on every request before the user's prompt: its system prompt plus the description and
# JSON schema of every tool it is given. Measured 2026-12-29 and rounded up with about 15% headroom. A tool schema is
# resent on every request of a run, so this is a token budget: when a change trips it, check that the agent needs
# what was added (tool categories live in core/tool_assignments.py), then raise the number in the same PR and say why.
REQUEST_OVERHEAD_BUDGET: dict[str, int] = {
    "ba": 11_000,
    "backend": 15_000,
    "cto": 9_000,
    "database": 8_800,
    "devops": 9_000,
    "docs": 5_500,
    "frontend": 11_500,
    "planner": 8_000,
    "qa_executor": 8_800,
    "quality_gate": 4_900,
    "review": 6_300,
    "security": 5_800,
    "service_engineer": 8_000,
    "sre": 10_500,
    "test_eng": 10_800,
    "execution_manager": 550,
    "production_impact": 3_500,
    "test_recommendation": 650,
    "ux": 8_700,
}

# Output for agents whose output validators reject what TestModel generates from the schema alone.
VALID_OUTPUT: dict[str, Any] = {
    "execution_manager": {"order": ["go_test"], "explanation": "Baseline required."},
    "test_recommendation": {"decision": "baseline", "extra_task_ids": [], "rationale": "No shared writes."},
    "planner": {"goal": "g", "tasks": [{"id": "t1", "capability": "review", "prompt": "p", "dependencies": []}]},
}

PROMPT = "Contract test: produce the smallest valid output."
STRUCTURED_PROMPTS = {
    "execution_manager": '{"stage":"plan","approved":["go_test"],"results":{}}',
    "test_recommendation": (
        '{"schema_version":1,"language":"go","mandatory_task_ids":["go_test"],"optional_task_ids":["go_race"],'
        '"go_concurrency":"unknown","touches_shared_state":"unknown","write_synchronization":"unknown"}'
    ),
}


@pytest.fixture(scope="module", autouse=True)
def _agents() -> None:
    register_all_agents()


@pytest.fixture(autouse=True)
def _workspace_with_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """Show the workspace tools, which are hidden while the sandbox is empty, so every agent is measured with its
    full tool surface whatever the machine's sandbox holds."""
    monkeypatch.setattr("pydantic_agents.core.tools.registry.workspace_has_files", lambda: True)


def _agent_names() -> list[str]:
    register_all_agents()
    return sorted(registry.list_agents())


class _Captured:
    """What the agent sent on its first request: the tools offered and the messages."""

    def __init__(self) -> None:
        self.info: AgentInfo | None = None
        self.messages: list[ModelMessage] = []


class _StopError(Exception):
    """Raised by the capturing model once it has seen the first request."""


async def _first_request(name: str) -> _Captured:
    captured = _Captured()

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        captured.info = info
        captured.messages = messages
        raise _StopError

    agent = registry.get(name)
    with agent.override(model=FunctionModel(model)), pytest.raises(Exception):  # noqa: B017 - _StopError, wrapped or not
        await registry.run(name, STRUCTURED_PROMPTS.get(name, PROMPT), timeout_seconds=10)
    assert captured.info is not None, f"{name}: the model was never called"
    return captured


def _system_prompt_chars(messages: list[ModelMessage]) -> int:
    return sum(len(p.content) for m in messages for p in m.parts if isinstance(p, SystemPromptPart))


def _matches_output_type(output: Any, output_type: Any) -> bool:
    origin = get_origin(output_type)
    if origin is list:
        (item_type,) = get_args(output_type)
        return isinstance(output, list) and all(isinstance(i, item_type) for i in output)
    return isinstance(output, output_type)


def test_every_registered_agent_has_a_budget() -> None:
    """A new agent needs a request-overhead budget here, and a removed one should lose its entry."""
    assert set(_agent_names()) == set(REQUEST_OVERHEAD_BUDGET)


@pytest.mark.parametrize("name", _agent_names())
async def test_agent_produces_its_output_type_offline(name: str) -> None:
    """The full guarded path yields a value of the agent's declared output type when the model answers validly."""
    agent = registry.get(name)
    with agent.override(model=TestModel(call_tools=[], custom_output_args=VALID_OUTPUT.get(name))):
        result = await registry.run(name, STRUCTURED_PROMPTS.get(name, PROMPT), timeout_seconds=10)
    assert _matches_output_type(result.output, agent.output_type), (
        f"{name}: got {type(result.output).__name__}, expected {agent.output_type}"
    )


@pytest.mark.parametrize("name", _agent_names())
async def test_agent_sends_a_system_prompt(name: str) -> None:
    captured = await _first_request(name)
    assert _system_prompt_chars(captured.messages) > 200, f"{name}: system prompt missing or nearly empty"


@pytest.mark.parametrize("name", _agent_names())
async def test_every_tool_the_model_sees_is_described(name: str) -> None:
    """A tool without a description is a guess for the model; duplicate names make it ambiguous."""
    captured = await _first_request(name)
    assert captured.info is not None
    tools = captured.info.function_tools
    names = [t.name for t in tools]
    assert len(names) == len(set(names)), f"{name}: duplicate tool names {sorted(names)}"
    undescribed = [t.name for t in tools if len((t.description or "").strip()) < 15]
    assert not undescribed, f"{name}: tools without a usable description: {undescribed}"
    for tool in tools:
        assert tool.parameters_json_schema.get("type") == "object", f"{name}.{tool.name}: schema is not an object"


@pytest.mark.parametrize("name", _agent_names())
async def test_request_overhead_stays_in_budget(name: str) -> None:
    captured = await _first_request(name)
    assert captured.info is not None
    tool_chars = sum(
        len(t.description or "") + len(json.dumps(t.parameters_json_schema)) for t in captured.info.function_tools
    )
    total = _system_prompt_chars(captured.messages) + tool_chars
    budget = REQUEST_OVERHEAD_BUDGET[name]
    assert total <= budget, (
        f"{name}: {total} chars of system prompt and tool schemas per request, budget {budget}. "
        "See REQUEST_OVERHEAD_BUDGET before raising it."
    )
