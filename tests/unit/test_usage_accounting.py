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


def _text_model(text: str) -> FunctionModel:
    return FunctionModel(lambda _messages, _info: ModelResponse(parts=[TextPart(content=text)]))


def _delegating_model(tool: str) -> FunctionModel:
    def model(messages, info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name=tool, args={}, tool_call_id="c1")])
        return ModelResponse(parts=[TextPart(content=f"{tool} done")])

    return FunctionModel(model)


async def test_nested_delegation_rows_sum_to_the_shared_total(rows):
    reg = AgentRegistry()
    top, mid = Agent(_delegating_model("ask_mid")), Agent(_delegating_model("ask_leaf"))

    @top.tool
    async def ask_mid(ctx: RunContext[None]) -> str:
        return str((await reg.run("mid", "mid " * 40, usage=ctx.usage)).output)

    @mid.tool
    async def ask_leaf(ctx: RunContext[None]) -> str:
        return str((await reg.run("leaf", "leaf " * 40, usage=ctx.usage)).output)

    reg.register("top", top, ["top_cap"])
    reg.register("mid", mid, ["mid_cap"])
    reg.register("leaf", Agent(_text_model("leaf answer " * 10)), ["leaf_cap"])
    total = (await reg.run("top", "go " * 30)).usage()

    assert {r["agent"] for r in rows} == {"top", "mid", "leaf"}
    assert all(r["input_tokens"] > 0 for r in rows)
    assert sum(r["input_tokens"] for r in rows) == total.input_tokens
    assert sum(r["output_tokens"] for r in rows) == total.output_tokens


async def test_concurrent_children_do_not_count_each_others_tokens(rows):
    """Two children delegated in parallel share the parent's usage object; each row must hold only its own tokens."""
    reg = AgentRegistry()
    parent = Agent(_delegating_model("ask_both"))

    def slow_text(text: str, delay: float) -> FunctionModel:
        async def model(messages, info: AgentInfo) -> ModelResponse:
            await asyncio.sleep(delay)
            return ModelResponse(parts=[TextPart(content=text)])

        return FunctionModel(model)

    @parent.tool
    async def ask_both(ctx: RunContext[None]) -> str:
        a, b = await asyncio.gather(
            reg.run("short", "s " * 20, usage=ctx.usage), reg.run("long", "l " * 200, usage=ctx.usage)
        )
        return f"{a.output} {b.output}"

    reg.register("parent", parent, ["parent_cap"])
    reg.register("short", Agent(slow_text("short " * 5, 0.05)), ["short_cap"])
    reg.register("long", Agent(slow_text("long " * 50, 0.01)), ["long_cap"])
    total = (await reg.run("parent", "go " * 30)).usage()

    by_agent = {r["agent"]: r for r in rows}
    assert set(by_agent) == {"parent", "short", "long"}
    assert all(r["input_tokens"] > 0 for r in rows)
    assert sum(r["input_tokens"] for r in rows) == total.input_tokens
    assert sum(r["output_tokens"] for r in rows) == total.output_tokens


async def test_a_failed_child_keeps_the_tokens_it_spent(rows):
    """A child that got a token-bearing response and then failed records that spend in its own row."""
    reg = AgentRegistry()
    parent = Agent(_delegating_model("ask_child"))
    calls = {"n": 0}

    def flaky(messages, info: AgentInfo) -> ModelResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name="noop", args={}, tool_call_id="x")])
        raise RuntimeError("child broke")

    child = Agent(FunctionModel(flaky))

    @child.tool_plain
    def noop() -> str:
        return "ok"

    @parent.tool
    async def ask_child(ctx: RunContext[None]) -> str:
        try:
            await reg.run("child", "help " * 40, usage=ctx.usage)
        except RuntimeError as exc:
            return f"child failed: {exc}"
        return "unexpected"

    reg.register("parent", parent, ["parent_cap"])
    reg.register("child", child, ["child_cap"])
    pipe = RunUsage()
    token = pipeline_usage_var.set(pipe)
    try:
        total = (await reg.run("parent", "go " * 30)).usage()
    finally:
        pipeline_usage_var.reset(token)

    by_agent = {r["agent"]: r for r in rows}
    assert by_agent["child"]["success"] is False
    assert by_agent["child"]["input_tokens"] > 0
    assert by_agent["parent"]["input_tokens"] + by_agent["child"]["input_tokens"] == total.input_tokens
    assert pipe.input_tokens == total.input_tokens


async def test_a_parent_that_fails_after_its_child_keeps_the_childs_tokens_in_the_budget(rows):
    reg = AgentRegistry()
    calls = {"n": 0}

    def parent_model(messages, info: AgentInfo) -> ModelResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name="ask_child", args={}, tool_call_id="c1")])
        raise RuntimeError("parent broke")

    parent = Agent(FunctionModel(parent_model))

    @parent.tool
    async def ask_child(ctx: RunContext[None]) -> str:
        return str((await reg.run("child", "help " * 40, usage=ctx.usage)).output)

    reg.register("parent", parent, ["parent_cap"])
    reg.register("child", Agent(_text_model("child answer " * 10)), ["child_cap"])
    pipe = RunUsage()
    token = pipeline_usage_var.set(pipe)
    try:
        with pytest.raises(RuntimeError):
            await reg.run("parent", "go " * 30)
    finally:
        pipeline_usage_var.reset(token)

    by_agent = {r["agent"]: r for r in rows}
    assert by_agent["parent"]["success"] is False
    assert by_agent["child"]["input_tokens"] > 0
    assert pipe.input_tokens == by_agent["parent"]["input_tokens"] + by_agent["child"]["input_tokens"]
    assert pipe.requests == 3  # parent 2 (the second failed), child 1


async def test_a_hung_metric_write_is_abandoned_with_a_warning(monkeypatch, caplog):
    async def hang(agent, **kwargs):
        await asyncio.sleep(60)

    monkeypatch.setattr(provider_module.platform_metrics, "record_call", hang)
    monkeypatch.setattr(provider_module, "RECORD_WRITE_TIMEOUT_SECONDS", 0.05)
    with caplog.at_level("WARNING"), anyio.fail_after(5):
        await provider_module._record_metric("review", 0.0, None, None, None)
    assert "timed out" in caplog.text


async def test_a_run_on_a_named_model_that_fails_after_a_response_keeps_its_tokens(rows):
    """create_model() returns a plain name for unprefixed specs: those runs are counted too."""
    from pydantic_ai import ModelRetry

    agent = Agent("test", retries=0, defer_model_check=True)  # keeps the model as a name, as the SDLC agents do

    @agent.output_validator
    def reject(output: str) -> str:
        raise ModelRetry("never good enough")

    with pytest.raises(Exception):  # noqa: B017  (pydantic_ai's UnexpectedModelBehavior after the response)
        await provider_module.PydanticAIAgentProvider().run_agent(
            asyncio.Semaphore(1), "named", agent, "go", usage=RunUsage()
        )

    (row,) = rows
    assert row["success"] is False
    assert row["input_tokens"] > 0


async def test_a_reasoning_model_behind_litellm_records_its_tokens(rows, monkeypatch):
    """A completion reporting reasoning tokens, as GLM 5.3 behind the deepseek-v4-pro group does, keeps its usage.

    pydantic-ai 1.61 reads usage through genai-prices and drops all of it when genai-prices returns a field it does
    not know; genai-prices 0.1.x returns output_reasoning_tokens, so every such run was stored with 0 tokens.
    """
    import httpx
    from openai import AsyncOpenAI
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    body = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "deepseek-v4-pro",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 40,
            "total_tokens": 160,
            "completion_tokens_details": {"reasoning_tokens": 30},
            "prompt_tokens_details": {"cached_tokens": 50},
        },
    }
    client = AsyncOpenAI(
        base_url="http://litellm.invalid/v1",
        api_key="test",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda _request: httpx.Response(200, json=body))),
    )
    model = OpenAIChatModel("deepseek-v4-pro", provider=OpenAIProvider(openai_client=client))
    monkeypatch.setattr("pydantic_ai.models.ALLOW_MODEL_REQUESTS", True)  # the transport is mocked: nothing leaves

    await provider_module.PydanticAIAgentProvider().run_agent(asyncio.Semaphore(1), "review", Agent(model), "p")

    (row,) = rows
    assert (row["input_tokens"], row["output_tokens"], row["cached_input_tokens"]) == (120, 40, 50)
    assert row["cost_usd"] > 0
