"""SDLC agents get no leftover personal-agent tools, and file tools are hidden while the workspace is empty."""

import pytest
from pydantic_ai import Agent
from pydantic_ai.models.function import AgentInfo, FunctionModel

import pydantic_agents.core.tools  # noqa: F401  (registers the shared tools)
from pydantic_agents.core.tool_assignments import AGENT_TOOL_CATEGORIES
from pydantic_agents.core.tools.registry import apply_tools, get_tools_for_agent

_RETIRED_AGENT_TOOLS = {"get_stock_ticker_data", "get_historical_prices", "get_weather_forecast", "search_news"}
_WORKSPACE_TOOLS = {"read_file", "list_dir", "search_codebase", "search_files"}


@pytest.mark.parametrize("agent_name", sorted(AGENT_TOOL_CATEGORIES))
def test_no_sdlc_agent_gets_market_news_or_weather_tools(agent_name):
    names = {name for name, _ in get_tools_for_agent(AGENT_TOOL_CATEGORIES[agent_name])}
    assert not names & _RETIRED_AGENT_TOOLS


def test_the_retired_personal_agent_tools_are_gone():
    from pydantic_agents.core.tools.registry import tool_registry

    assert not set(tool_registry) & _RETIRED_AGENT_TOOLS


async def _tools_sent(tmp_path, monkeypatch) -> set[str]:
    monkeypatch.setenv("ORCHESTRATION_CODEBASE_ROOT", str(tmp_path))
    seen: set[str] = set()

    def model(messages, info: AgentInfo):
        seen.update(t.name for t in info.function_tools)
        raise RuntimeError("stop")

    agent = Agent(FunctionModel(model))
    apply_tools(agent, ["fs_read", "search"])
    with pytest.raises(RuntimeError):
        await agent.run("go")
    return seen


async def test_file_tools_are_hidden_on_an_empty_workspace(tmp_path, monkeypatch):
    assert not await _tools_sent(tmp_path, monkeypatch) & _WORKSPACE_TOOLS


async def test_file_tools_are_offered_once_the_workspace_has_files(tmp_path, monkeypatch):
    (tmp_path / "main.go").write_text("package main\n")
    assert await _tools_sent(tmp_path, monkeypatch) >= _WORKSPACE_TOOLS


async def test_file_tools_are_hidden_when_the_workspace_does_not_exist(tmp_path, monkeypatch):
    assert not await _tools_sent(tmp_path / "missing", monkeypatch) & _WORKSPACE_TOOLS
