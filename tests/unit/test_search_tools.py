"""Unit tests for core/tools/search.py."""

from unittest.mock import AsyncMock, MagicMock, patch

from pydantic_agents.core.tools.search import search_codebase, search_pattern_in_content


async def test_search_codebase_reports_timeout_when_communicate_or_kill_times_out(tmp_path, monkeypatch):
    monkeypatch.setattr("pydantic_agents.core.tools.search.sandbox_root", lambda: tmp_path)
    proc = MagicMock()
    comm = AsyncMock(side_effect=TimeoutError)

    with (
        patch("pydantic_agents.core.tools.search.asyncio.create_subprocess_exec", AsyncMock(return_value=proc)),
        patch("pydantic_agents.core.tools.search.communicate_or_kill", comm),
    ):
        result = await search_codebase(MagicMock(), "pattern", ".")

    assert result == ["Error: Search timed out after 60 seconds. Path might be too large."]
    comm.assert_awaited_once_with(proc, 60.0)


def test_search_pattern_in_content_handles_invalid_regex():
    result = search_pattern_in_content(MagicMock(), "[unclosed", "line1\nline2")
    assert len(result) == 1
    assert "Invalid regex pattern" in result[0]["error"]
