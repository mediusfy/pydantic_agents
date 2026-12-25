"""Web search and the current time: the only web tools SDLC agents get (category "web"; "planning" for planner)."""

from datetime import UTC, datetime
from typing import Any

from pydantic_ai import RunContext
from tenacity import retry, stop_after_attempt, wait_exponential

from pydantic_agents.core.tools.registry import register_tool


def get_current_datetime(ctx: RunContext[Any]) -> str:
    """Get the current date and time in UTC."""
    now = datetime.now(UTC)
    return f"Current UTC Date and Time: {now.isoformat()}"


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
async def search_duckduckgo(ctx: RunContext[Any], query: str, max_results: int = 5) -> str:
    """Search the public web with DuckDuckGo (for documentation, release notes or current information)."""
    try:
        from duckduckgo_search import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))

            if not results:
                return "No results found."

            formatted_results = []
            for i, res in enumerate(results, 1):
                formatted_results.append(
                    f"Result {i}:\nTitle: {res.get('title')}\nURL: {res.get('href')}\nSnippet: {res.get('body')}"
                )

            return "\n\n".join(formatted_results)
    except Exception as e:
        return f"Web search failed: {e}"


register_tool(
    "get_current_datetime",
    get_current_datetime,
    "Get current date and time",
    ["web", "planning"],
)
register_tool(
    "search_duckduckgo",
    search_duckduckgo,
    "Search the web for current events, prices, and info",
    ["web", "planning"],
)
