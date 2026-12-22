"""platform_metrics and the pipeline budget count each token once, and cancelled runs still leave a row."""

import asyncio

import anyio
import pytest
from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RunUsage

from pydantic_agents.core.adapters import agents as provider_module
from pydantic_agents.core.limits import pipeline_usage_var
from pydantic_agents.core.registry import AgentRegistry


@pytest.fixture
def rows(monkeypatch):
    recorded: list[dict] = []

    async def fake_record(agent, **kwargs):
        await asyncio.sleep(0)  # a real write awaits the database
        recorded.append({"agent": agent, **kwargs})

    monkeypatch.setattr(provider_module.platform_metrics, "record_call", fake_record)
    return recorded


def _parent_and_child(reg: AgentRegistry) -> Agent:
    def child_model(messages, info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content="child answer " * 20)])

    def parent_model(messages, info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name="ask_child", args={}, tool_call_id="c1")])
        return ModelResponse(parts=[TextPart(content="parent done")])

    parent = Agent(FunctionModel(parent_model))
    child = Agent(FunctionModel(child_model))

    @parent.tool
    async def ask_child(ctx: RunContext[None]) -> str:
        result = await reg.run("child", "help " * 50, usage=ctx.usage)
        return str(result.output)

    reg.register("parent", parent, ["parent_cap"])
    reg.register("child", child, ["child_cap"])
    return parent


async def test_delegated_tokens_are_counted_once(rows):
    reg = AgentRegistry()
    _parent_and_child(reg)
    pipe = RunUsage()
    token = pipeline_usage_var.set(pipe)
    try:
        result = await reg.run("parent", "start " * 30)
    finally:
        pipeline_usage_var.reset(token)

    total = result.usage()  # the shared object: parent + child
    by_agent = {r["agent"]: r for r in rows}
    assert set(by_agent) == {"parent", "child"}
    # Rows sum to the real total: neither the child's row nor the parent's repeats the other's tokens.
    assert by_agent["parent"]["input_tokens"] + by_agent["child"]["input_tokens"] == total.input_tokens
    assert by_agent["parent"]["output_tokens"] + by_agent["child"]["output_tokens"] == total.output_tokens
    assert 0 < by_agent["child"]["input_tokens"] < total.input_tokens
    # The pipeline budget sees the run once.
    assert (pipe.input_tokens, pipe.output_tokens, pipe.requests) == (
        total.input_tokens,
        total.output_tokens,
        total.requests,
    )


async def test_a_run_cancelled_by_its_client_still_records_a_failure(rows):
    async def slow(messages, info):
        await asyncio.sleep(5)

    with anyio.move_on_after(0.05):  # how the MCP server cancels a request whose client went away
        await provider_module.PydanticAIAgentProvider().run_agent(
            asyncio.Semaphore(1), "review", Agent(FunctionModel(slow)), "p"
        )

    assert [(r["agent"], r["success"]) for r in rows] == [("review", False)]
