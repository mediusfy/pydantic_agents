"""Fixes from the 2026-12-31 repository review: resume re-asks a timed-out CTO gate, dropped vector writes raise,
and untrusted subprocesses are killed when the awaiting task is cancelled."""

import asyncio
import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pydantic_agents.core import cto_gate
from pydantic_agents.core.exceptions import OrgitrationDependencyError
from pydantic_agents.core.pipeline import orchestrator
from pydantic_agents.core.pipeline.config import STAGES, PipelineConfig

# ── C1: a resumed run asks a timed-out CTO gate again ───────────────────────────────────────────────────────────


class _AdvisoryStage:
    """Counts runs; every run leaves the gate in ``outcome`` and the run unapproved."""

    def __init__(self, outcome: str):
        self.outcome = outcome
        self.runs = 0
        self.agent_provider = None

    async def run(self, state, config):
        self.runs += 1
        state.cto_approved = False
        state.advisory_results[cto_gate.GATE_OUTCOME_KEY] = self.outcome
        return state


def _resumed_pipeline(monkeypatch, outcome: str):
    """A resumed pipeline whose advisory checkpoint holds a state blocked with ``outcome``."""
    monkeypatch.setattr(
        orchestrator, "build_state_repository", lambda _project: MagicMock(find_latest_run_id=lambda: None)
    )
    pipe = orchestrator.OrgitrationPipeline(
        PipelineConfig(project="svc", resume=True, requirement="x", run_id="pipe_aaaaaaaaaaaa")
    )
    saved = pipe.state.model_copy(deep=True)
    saved.cto_approved = False
    saved.advisory_results[cto_gate.GATE_OUTCOME_KEY] = outcome
    pipe.checkpoint_mgr = MagicMock()
    pipe.checkpoint_mgr.stage_exists.side_effect = lambda stage: stage == STAGES.ADVISORY
    pipe.checkpoint_mgr.load.return_value = saved
    pipe.artifact_writer = MagicMock()
    stage = _AdvisoryStage(outcome)
    pipe.register_stage(STAGES.ADVISORY, stage)
    return pipe, stage


@pytest.mark.asyncio
async def test_a_resumed_run_asks_a_timed_out_gate_again(monkeypatch):
    pipe, stage = _resumed_pipeline(monkeypatch, cto_gate.OUTCOME_TIMED_OUT)

    async def approve(state, project):
        state.advisory_results[cto_gate.GATE_OUTCOME_KEY] = cto_gate.OUTCOME_APPROVED
        return True

    with patch.object(cto_gate, "apply", AsyncMock(side_effect=approve)) as gate:
        state = await pipe.execute()

    gate.assert_awaited_once()
    assert gate.await_args.kwargs["project"] == "svc"
    assert stage.runs == 0  # the advisory agents are not rerun: their results come from the checkpoint
    assert state.cto_approved is True
    pipe.checkpoint_mgr.save.assert_any_call(STAGES.ADVISORY, state)


@pytest.mark.asyncio
async def test_a_resumed_run_keeps_a_human_rejection(monkeypatch):
    pipe, stage = _resumed_pipeline(monkeypatch, cto_gate.OUTCOME_REJECTED)

    with patch.object(cto_gate, "apply", AsyncMock(return_value=True)) as gate:
        state = await pipe.execute()

    gate.assert_not_awaited()
    assert stage.runs == 0
    assert state.cto_approved is False
    assert state.failure_report is not None and state.failure_report.error_type == "blocked"


# ── C2: a dropped vector write is an error, not a success ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_add_documents_raises_without_a_database(monkeypatch):
    from pydantic_agents.core import vector_db

    monkeypatch.setattr(vector_db, "_test_pool_override", None)
    monkeypatch.setattr(vector_db.settings, "database_url", None)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(vector_db, "_initialized_tables", set())
    monkeypatch.setattr(vector_db, "_require_vector_deps", lambda: None)

    with pytest.raises(OrgitrationDependencyError):
        await vector_db.vector_db._add_documents("adrs", ["doc"], [{}], ["id1"])


def test_save_adr_reports_an_error_when_nothing_was_stored():
    from pydantic_agents import mcp_server

    unavailable = OrgitrationDependencyError("DATABASE_URL is not configured")
    with patch.object(mcp_server.vector_db, "replace_document_set", side_effect=unavailable):
        result = mcp_server.save_adr("ADR-9", "some content", "proj")

    assert result.startswith("ERROR: ADR ADR-9 was not saved")
    assert "DATABASE_URL" in result


@pytest.mark.asyncio
async def test_approve_cto_gate_is_not_approved_when_the_adr_store_is_down(monkeypatch):
    from pydantic_agents import mcp_server
    from pydantic_agents.core import pipeline_jobs

    run_id = "pipe_000000000009"
    monkeypatch.setattr(
        pipeline_jobs, "PIPELINE_RUNS", {run_id: {"project": "proj", "status": pipeline_jobs.STATUS_WAITING_CTO}}
    )
    unavailable = OrgitrationDependencyError("DATABASE_URL is not configured")
    with (
        patch.object(mcp_server.vector_db, "replace_document_set", side_effect=unavailable),
        patch("pydantic_agents.core.cto_gate.write_approval") as write,
    ):
        result = await mcp_server.approve_cto_gate("proj", approved=True, adr_id="0002", adr_content="# Decision")

    write.assert_not_called()
    assert result.startswith("ERROR: ADR 0002 was not saved")
    assert "not approved" in result


# ── C4: cancellation kills the untrusted process ────────────────────────────────────────────────────────────────


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="process groups")
async def test_communicate_or_kill_kills_the_process_when_cancelled():
    from pydantic_agents.core.utils import communicate_or_kill

    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-c", "import time; time.sleep(30)", start_new_session=True
    )
    task = asyncio.create_task(communicate_or_kill(proc, 60))
    await asyncio.sleep(0.2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert proc.returncode is not None  # reaped, not a zombie
    assert not _alive(proc.pid)


@pytest.mark.asyncio
async def test_communicate_or_kill_kills_the_process_on_timeout():
    from pydantic_agents.core.utils import communicate_or_kill

    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-c", "import time; time.sleep(30)", start_new_session=True
    )
    with pytest.raises(TimeoutError):
        await communicate_or_kill(proc, 0.2)
    assert proc.returncode is not None


@pytest.mark.asyncio
async def test_communicate_or_kill_returns_the_output():
    from pydantic_agents.core.utils import communicate_or_kill

    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "print('ok')",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    stdout, _ = await communicate_or_kill(proc, 10)
    assert stdout.strip() == b"ok"
