import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pydantic_agents.mcp_server import (
    _check_codebase_root,
    approve_cto_gate,
    mcp,
    modify_existing_code,
    query_context,
    run_agent_by_name,
    scaffold_and_build_service,
)


@pytest.fixture
def mock_registry():
    with patch("pydantic_agents.mcp_server.registry") as mock_reg:
        yield mock_reg


@pytest.mark.asyncio
async def test_run_agent_by_name_local(mock_registry):
    # Setup mock agent
    mock_agent = AsyncMock()
    mock_result = MagicMock()
    mock_result.output = "local_result_data"
    mock_agent.run.return_value = mock_result

    mock_registry.is_registered.return_value = True
    mock_registry.run = AsyncMock(return_value=mock_result)

    with patch("pydantic_agents.mcp_server.retrieve_context", AsyncMock(return_value="some_context")):
        result = await run_agent_by_name("test_agent", "do local work")

    assert result == "local_result_data"
    mock_registry.run.assert_awaited_once()
    prompt = mock_registry.run.await_args.args[1]
    from pydantic_agents.mcp_server import CONTEXT_HEADING

    assert prompt.startswith(f"{CONTEXT_HEADING}\nsome_context")
    assert prompt.endswith("do local work")


def test_mcp_transport_security_populates_default_allowed_hosts():
    ts = mcp.settings.transport_security
    assert ts is not None
    assert "127.0.0.1:*" in ts.allowed_hosts
    assert "localhost:*" in ts.allowed_hosts
    assert "[::1]:*" in ts.allowed_hosts


def test_query_context_rejects_unknown_or_injected_domain():
    out = query_context("auth", domain="adrs; DROP TABLE pipeline_runs; --")
    assert out.startswith("Invalid domain")


@pytest.mark.asyncio
async def test_modify_existing_code_rejects_path_outside_allowed_roots(tmp_path, monkeypatch):
    from pydantic_agents.core.settings import settings

    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.setattr(settings, "seed_roots", str(allowed))
    monkeypatch.delenv("ORCHESTRATION_CODEBASE_ROOT", raising=False)

    out = await modify_existing_code("add logging", codebase_path=str(outside))
    assert out.startswith("Error: codebase_path is outside")


def test_check_codebase_root_honours_orchestration_codebase_root_env(tmp_path, monkeypatch):
    from pydantic_agents.core.exceptions import PathTraversalError
    from pydantic_agents.core.settings import settings

    env_root = tmp_path / "env_allowed"
    sub = env_root / "service_a"
    sub.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()

    monkeypatch.setattr(settings, "seed_roots", "")
    monkeypatch.setenv("ORCHESTRATION_CODEBASE_ROOT", str(env_root))

    assert _check_codebase_root(str(sub)) == sub.resolve()

    with pytest.raises(PathTraversalError, match="codebase_path is outside"):
        _check_codebase_root(str(outside))


@pytest.mark.asyncio
async def test_scaffold_and_build_service_validates_name_and_uses_build_pipeline():
    bad = await scaffold_and_build_service("../escape", "billing")
    assert bad.startswith("Error: Invalid project_name")

    fake_pipeline = MagicMock(execute=AsyncMock(return_value=MagicMock(approved=True)))
    with patch("pydantic_agents.core.pipeline.factory.build_pipeline", return_value=fake_pipeline) as build:
        ok = await scaffold_and_build_service("billing-svc", "billing")
    build.assert_called_once()
    fake_pipeline.execute.assert_awaited_once()
    assert "billing-svc" in ok
    assert not ok.startswith("Error:")

    with patch(
        "pydantic_agents.core.pipeline_jobs.submit_pipeline_run",
        new=AsyncMock(return_value="pipe_000000000099"),
    ) as submit:
        bg = await scaffold_and_build_service("billing-svc", "billing", background=True)
    submit.assert_awaited_once_with(
        "billing-svc",
        "Build a billing-svc service for billing bounded context.",
        blueprint="new_feature",
    )
    assert "pipe_000000000099" in bg
    assert "check_pipeline_status" in bg


@pytest.mark.asyncio
async def test_scaffold_and_build_service_background_forwards_explicit_requirement():
    with patch(
        "pydantic_agents.core.pipeline_jobs.submit_pipeline_run",
        new=AsyncMock(return_value="pipe_000000000100"),
    ) as submit:
        bg = await scaffold_and_build_service(
            "billing-svc",
            "billing",
            requirement="Add invoice webhook handler",
            background=True,
        )
    submit.assert_awaited_once_with(
        "billing-svc",
        "Add invoice webhook handler",
        blueprint="new_feature",
    )
    assert "pipe_000000000100" in bg


@pytest.fixture
def waiting_proj_run(monkeypatch):
    from pydantic_agents.core import pipeline_jobs

    run_id = "pipe_000000000001"
    monkeypatch.setattr(
        pipeline_jobs,
        "PIPELINE_RUNS",
        {run_id: {"project": "proj", "status": pipeline_jobs.STATUS_WAITING_CTO}},
    )
    return run_id


@pytest.mark.asyncio
async def test_approve_cto_gate_requires_adr_id_to_approve(waiting_proj_run):
    """Mirrors AgentAdvice.approved_to_proceed's code gate: no approval without a recorded decision."""
    with patch("pydantic_agents.core.cto_gate.write_approval") as mock_write:
        result = await approve_cto_gate("proj", approved=True)

    assert result.startswith("ERROR")
    assert "adr_id" in result
    mock_write.assert_not_called()


@pytest.mark.asyncio
async def test_approve_cto_gate_rejection_needs_no_adr_id(waiting_proj_run):
    with patch("pydantic_agents.core.cto_gate.write_approval") as mock_write:
        mock_write.return_value.name = f".cto_approved.{waiting_proj_run}"
        result = await approve_cto_gate("proj", approved=False)

    assert "rejected" in result
    mock_write.assert_called_once_with("proj", False, run_id=waiting_proj_run, adr_id="")


@pytest.mark.asyncio
async def test_approve_cto_gate_saves_the_adr_when_content_is_given(waiting_proj_run):
    with (
        patch("pydantic_agents.core.cto_gate.write_approval") as mock_write,
        patch("pydantic_agents.mcp_server.save_adr") as mock_save,
    ):
        mock_write.return_value.name = f".cto_approved.{waiting_proj_run}"
        mock_save.return_value = "Saved ADR 0002 successfully (1 chunk)."
        result = await approve_cto_gate("proj", approved=True, adr_id="0002", adr_content="# Decision")

    mock_save.assert_called_once_with("0002", "# Decision", "proj")
    mock_write.assert_called_once_with("proj", True, run_id=waiting_proj_run, adr_id="0002")
    assert "approved" in result
    assert "ADR 0002 saved" in result


@pytest.mark.asyncio
async def test_approve_cto_gate_is_not_approved_when_save_adr_reports_an_error(waiting_proj_run):
    with (
        patch("pydantic_agents.core.cto_gate.write_approval") as mock_write,
        patch("pydantic_agents.mcp_server.save_adr", return_value="ERROR: something is wrong."),
    ):
        result = await approve_cto_gate("proj", approved=True, adr_id="0002", adr_content="# Decision")

    mock_write.assert_not_called()
    assert result.startswith("ERROR: something is wrong.")
    assert "not approved" in result


@pytest.mark.asyncio
async def test_approve_cto_gate_approves_without_saving_when_no_content_given(waiting_proj_run):
    with (
        patch("pydantic_agents.core.cto_gate.write_approval") as mock_write,
        patch("pydantic_agents.mcp_server.save_adr") as mock_save,
    ):
        mock_write.return_value.name = f".cto_approved.{waiting_proj_run}"
        await approve_cto_gate("proj", approved=True, adr_id="0002")

    mock_save.assert_not_called()
    mock_write.assert_called_once_with("proj", True, run_id=waiting_proj_run, adr_id="0002")


@pytest.mark.asyncio
async def test_approve_cto_gate_rejects_content_without_an_adr_id(waiting_proj_run):
    """adr_content with approved=False (or any call with a blank adr_id) must not call save_adr("", ...)."""
    with (
        patch("pydantic_agents.core.cto_gate.write_approval") as mock_write,
        patch("pydantic_agents.mcp_server.save_adr") as mock_save,
    ):
        result = await approve_cto_gate("proj", approved=False, adr_content="# Decision")

    assert result.startswith("ERROR")
    assert "adr_id" in result
    mock_save.assert_not_called()
    mock_write.assert_not_called()


@pytest.mark.asyncio
async def test_approve_cto_gate_reports_a_save_adr_failure_without_approving(waiting_proj_run):
    with (
        patch("pydantic_agents.core.cto_gate.write_approval") as mock_write,
        patch("pydantic_agents.mcp_server.save_adr", side_effect=RuntimeError("db down")) as mock_save,
    ):
        result = await approve_cto_gate("proj", approved=True, adr_id="0002", adr_content="# Decision")

    assert result.startswith("ERROR")
    assert "save_adr failed" in result
    mock_save.assert_called_once_with("0002", "# Decision", "proj")
    mock_write.assert_not_called()
    assert "approved" in result


@pytest.mark.parametrize(
    ("output", "is_explanation"),
    [
        ([], True),
        (["story"], False),
        ("plain text answer", False),
        ({"approved": True}, False),
    ],
)
def test_an_empty_list_result_is_explained_and_everything_else_is_unchanged(output, is_explanation):
    from types import SimpleNamespace

    from pydantic_agents.mcp_server import _tool_result

    text = _tool_result("ba", SimpleNamespace(output=output))

    assert ("returned no results" in text) is is_explanation
    if not is_explanation:
        assert text == output if isinstance(output, str) else json.loads(text) == output


def test_save_adr_chunks_tags_and_replaces_the_previous_version():
    from pydantic_agents import mcp_server

    content = "\n\n".join(f"Paragraph {i}: " + "x" * 400 for i in range(5))
    with patch.object(mcp_server.vector_db, "replace_document_set") as mock_replace:
        out = mcp_server.save_adr("ADR-0007", content, "svc")

    collection, key, value, chunks, metas, ids = mock_replace.call_args.args
    assert (collection, key, value) == ("adrs", "adr_key", "svc/ADR-0007")
    assert len(chunks) > 1 and all(len(c) <= 900 for c in chunks)
    assert ids == [f"svc/ADR-0007#{i}" for i in range(len(chunks))]
    assert all(m["project"] == "svc" and m["status"] == "accepted" and m["adr_id"] == "ADR-0007" for m in metas)
    assert f"({len(chunks)} chunks)" in out


def test_save_adr_rejects_a_bad_project_and_empty_content():
    from pydantic_agents import mcp_server

    with patch.object(mcp_server.vector_db, "replace_document_set") as mock_replace:
        assert mcp_server.save_adr("ADR-1", "body", "../x").startswith("ERROR")
        assert mcp_server.save_adr("ADR-1", "   ").startswith("ERROR")
    mock_replace.assert_not_called()


def test_save_adr_strips_the_decision_id():
    from pydantic_agents import mcp_server

    with patch.object(mcp_server.vector_db, "replace_document_set") as mock_replace:
        mcp_server.save_adr("  0009 ", "# Decision")
    _, _, value, _, metas, ids = mock_replace.call_args.args
    assert value == "0009"
    assert ids == ["0009"]
    assert metas[0]["adr_id"] == "0009"


def test_the_same_adr_id_in_two_projects_uses_two_sets():
    from pydantic_agents import mcp_server

    with patch.object(mcp_server.vector_db, "replace_document_set") as mock_replace:
        mcp_server.save_adr("ADR-0001", "# A", "project-a")
        mcp_server.save_adr("ADR-0001", "# B", "project-b")
    (a, b) = (call.args for call in mock_replace.call_args_list)
    assert a[2] == "project-a/ADR-0001" and a[5] == ["project-a/ADR-0001"]
    assert b[2] == "project-b/ADR-0001" and b[5] == ["project-b/ADR-0001"]
