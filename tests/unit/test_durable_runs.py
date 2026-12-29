"""Durable pipeline runs: the pipeline_runs store, interrupted detection, resume and the CTO approval tool."""

import asyncio
from datetime import UTC, datetime

import pytest

from pydantic_agents.core import pipeline_jobs, run_store
from pydantic_agents.core.cto_gate import write_approval
from pydantic_agents.core.models.core import FailureReport, PipelineState
from pydantic_agents.core.settings import settings
from pydantic_agents.core.utils import PathTraversalError
from tests.unit.db_stub import stub_database


class _Conn:
    def __init__(self, db):
        self.db = db

    async def execute(self, sql, *args):
        if "INSERT INTO pipeline_runs" in sql:
            (
                run_id,
                status,
                project,
                requirement,
                result,
                error,
                started,
                completed,
                elapsed,
                blueprint,
                framework,
                attempts,
                attempt,
            ) = args
            stored = self.db.get(run_id)
            if stored is not None and stored.get("attempt", 0) > attempt:
                return "INSERT 0 0"  # the ON CONFLICT ... WHERE refused a stale attempt
            self.db[run_id] = {
                "status": status,
                "project": project,
                "requirement": requirement,
                "result": result,
                "error": error,
                "started_at": started,
                "completed_at": completed,
                "elapsed_seconds": elapsed,
                "blueprint": blueprint,
                "framework": framework,
                "resume_attempts": attempts,
                "attempt": attempt,
            }
            return "INSERT 0 1"
        if "UPDATE pipeline_runs SET status = 'interrupted'" in sql:
            run_id, error, attempt, in_flight, written_before = args
            row = self.db.get(run_id)
            written = (row or {}).get("updated_at", datetime.min.replace(tzinfo=UTC))
            if row is None or row["attempt"] != attempt or row["status"] not in in_flight or written >= written_before:
                return "UPDATE 0"
            row.update(status="interrupted", error=error)
            return "UPDATE 1"

    async def fetchrow(self, _sql, run_id):
        return self.db.get(run_id)


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setattr(pipeline_jobs, "PIPELINE_RUNS", {})
    return stub_database(monkeypatch, run_store, _Conn)


def _run(status, **extra):
    return {
        "status": status,
        "project": "svc",
        "requirement": "build it",
        "result": None,
        "error": None,
        "started_at": datetime.now(UTC).isoformat(),
        "completed_at": None,
        "elapsed_seconds": None,
        "blueprint": "langgraph_full",
        "framework": "langgraph",
        "resume_attempts": 0,
        **extra,
    }


async def test_run_survives_a_restart_and_is_marked_interrupted(pool):
    await run_store.save_run("pipe_1", _run("running"))
    # a new process: nothing in PIPELINE_RUNS, only the database
    got = await pipeline_jobs.get_run("pipe_1")
    assert got["status"] == "interrupted"
    assert "restarted" in got["error"]


@pytest.mark.parametrize("status", ["completed", "failed", "cancelled"])
async def test_finished_runs_keep_their_status(pool, status):
    await run_store.save_run("pipe_2", _run(status))
    assert (await pipeline_jobs.get_run("pipe_2"))["status"] == status


async def test_unknown_run_and_no_database(monkeypatch):
    monkeypatch.setattr(settings, "database_url", None)
    monkeypatch.setattr(pipeline_jobs, "PIPELINE_RUNS", {})
    assert await pipeline_jobs.get_run("nope") is None
    await run_store.save_run("x", _run("running"))  # no-op, must not raise


async def test_unreachable_database_is_best_effort(monkeypatch):
    monkeypatch.setattr(settings, "database_url", "postgresql://stub/db")

    async def boom():
        raise ConnectionError("db down")

    monkeypatch.setattr(run_store.vector_db, "_get_pool", boom)
    await run_store.save_run("x", _run("running"))
    assert await run_store.load_run("x") is None


@pytest.mark.parametrize(
    ("status", "resumes"),
    [("interrupted", True), ("running", True), ("failed", True), ("cancelled", True), ("completed", False)],
)
async def test_resume_only_for_unfinished_runs(pool, monkeypatch, status, resumes):
    seen = {}

    async def fake_submit(
        project,
        requirement,
        *,
        run_id=None,
        resume=False,
        blueprint="new_feature",
        framework=None,
        resume_attempts=0,
        attempt=1,
    ):
        seen.update(
            project=project,
            requirement=requirement,
            run_id=run_id,
            resume=resume,
            blueprint=blueprint,
            framework=framework,
            resume_attempts=resume_attempts,
        )
        return run_id

    monkeypatch.setattr(pipeline_jobs, "submit_pipeline_run", fake_submit)
    await run_store.save_run("pipe_3", _run(status))
    out = await pipeline_jobs.resume_pipeline_run("pipe_3")
    if resumes:
        assert out == "pipe_3"
        assert seen == {
            "project": "svc",
            "requirement": "build it",
            "run_id": "pipe_3",
            "resume": True,
            "blueprint": "langgraph_full",
            "framework": "langgraph",
            "resume_attempts": 1,
        }
    else:
        assert out is None
        assert not seen


async def test_resume_unknown_run(pool):
    assert await pipeline_jobs.resume_pipeline_run("missing") is None


async def test_submit_persists_each_transition(pool, monkeypatch):
    class _P:
        async def execute(self):
            return None

    monkeypatch.setattr(pipeline_jobs, "build_pipeline", lambda _c: _P())
    run_id = await pipeline_jobs.submit_pipeline_run("svc", "req")
    await pipeline_jobs.PIPELINE_RUNS[run_id]["_task"]
    await asyncio.sleep(0)
    assert pool.db[run_id]["status"] == "completed"
    assert pool.db[run_id]["completed_at"] is not None


@pytest.mark.parametrize(
    ("state", "status", "error_contains"),
    [
        (PipelineState(run_id="r", stage="merge", approved=True), "completed", None),
        (
            PipelineState(
                run_id="r",
                stage="ba",
                failure_report=FailureReport(source="ba", error_type="blocked", trace="no stories"),
            ),
            "failed",
            "ba: no stories",
        ),
        (PipelineState(run_id="r", stage="quality_gate"), "failed", "without approval"),
    ],
    ids=["approved", "blocked", "retries-exhausted"],
)
async def test_the_status_follows_the_pipeline_s_final_state(pool, monkeypatch, state, status, error_contains):
    class _P:
        async def execute(self):
            return state

    monkeypatch.setattr(pipeline_jobs, "build_pipeline", lambda _c: _P())
    run_id = await pipeline_jobs.submit_pipeline_run("svc", "req")
    await pipeline_jobs.PIPELINE_RUNS[run_id]["_task"]
    await asyncio.sleep(0)
    assert pool.db[run_id]["status"] == status
    if error_contains:
        assert error_contains in pool.db[run_id]["error"]


async def test_the_run_id_blueprint_and_framework_reach_the_pipeline_config(pool, monkeypatch):
    seen = {}

    class _P:
        async def execute(self):
            return None

    def build(config):
        seen.update(run_id=config.run_id, blueprint=config.blueprint, framework=config.framework)
        return _P()

    monkeypatch.setattr(pipeline_jobs, "build_pipeline", build)
    run_id = await pipeline_jobs.submit_pipeline_run("svc", "req", blueprint="langgraph_quick")
    await pipeline_jobs.PIPELINE_RUNS[run_id]["_task"]
    assert seen == {"run_id": run_id, "blueprint": "langgraph_quick", "framework": "langgraph"}


async def test_the_cto_gate_reports_that_it_is_waiting(pool, monkeypatch, tmp_path):
    from pydantic_agents.core import cto_gate
    from pydantic_agents.core.limits import run_id_var

    monkeypatch.setattr(settings, "output_dir", tmp_path)
    monkeypatch.delenv("ORCHESTRATION_CTO_OVERRIDE", raising=False)
    pipeline_jobs.PIPELINE_RUNS["pipe_bbbbbbbbbbbb"] = _run("running")
    statuses = []

    async def poll(_filepath, poll_interval=10.0, timeout_seconds=3600.0):
        statuses.append(pipeline_jobs.PIPELINE_RUNS["pipe_bbbbbbbbbbbb"]["status"])
        return True

    monkeypatch.setattr(cto_gate, "_poll_for_file_approval", poll)
    token = run_id_var.set("pipe_bbbbbbbbbbbb")
    try:
        state = PipelineState(run_id="r", stage="advisory", cto_approved=False)
        assert await cto_gate.apply(state, project="svc") is True
    finally:
        run_id_var.reset(token)
    assert statuses == [pipeline_jobs.STATUS_WAITING_CTO]
    assert pipeline_jobs.PIPELINE_RUNS["pipe_bbbbbbbbbbbb"]["status"] == "running"


@pytest.mark.parametrize(
    ("project", "approved", "raises"),
    [("svc", True, False), ("svc", False, False), ("../escape", True, True)],
)
def test_write_approval(monkeypatch, tmp_path, project, approved, raises):
    import json

    monkeypatch.setattr(settings, "output_dir", tmp_path)
    if raises:
        with pytest.raises(PathTraversalError):
            write_approval(project, approved)
        return
    written = write_approval(project, approved)
    assert json.loads(written.read_text()) == {"approved": approved, "run_id": "", "adr_id": ""}


@pytest.mark.parametrize(
    ("content", "want"),
    [
        ("true\n", True),
        ("", None),
        ("yes", True),
        ("false\n", False),
        ("0", False),
        ("maybe", None),
        ('{"approved": true, "run_id": "", "adr_id": "0001"}\n', True),
        ('{"approved": false, "run_id": "", "adr_id": ""}\n', False),
    ],
)
def test_marker_decision(tmp_path, content, want):
    from pydantic_agents.core.cto_gate import read_marker

    marker = tmp_path / ".cto_approved"
    marker.write_text(content)
    assert read_marker(marker) is want
    assert read_marker(tmp_path / "missing") is None


def test_marker_content_is_never_written_to_the_log(tmp_path, caplog):
    from pydantic_agents.core.cto_gate import read_marker

    marker = tmp_path / ".cto_approved"
    forged = "maybe\n2026-01-01 ERROR forged line\x1b[31m" + "x" * 500
    marker.write_text(forged)

    with caplog.at_level("INFO", logger="pydantic_agents.core.cto_gate"):
        assert read_marker(marker) is None

    message = caplog.records[-1].getMessage()
    assert message == f"CTO approval marker has unrecognised content ({len(forged)} characters); still waiting."
    assert "forged" not in message


@pytest.mark.parametrize(("approved", "proceeds"), [(True, True), (False, False)])
async def test_gate_honours_an_existing_marker(monkeypatch, tmp_path, approved, proceeds):
    """A rejection written by approve_cto_gate must stop the run, not pass the old exists() check."""
    from pydantic_agents.core import cto_gate
    from pydantic_agents.core.models.core import PipelineState

    monkeypatch.setattr(settings, "output_dir", tmp_path)
    monkeypatch.delenv("ORCHESTRATION_CTO_OVERRIDE", raising=False)
    write_approval("svc", approved)
    state = PipelineState(run_id="r", stage="advisory", cto_approved=False)
    assert await cto_gate.apply(state, project="svc", timeout_seconds=0.05) is proceeds


async def test_poll_stops_on_rejection(tmp_path):
    from pydantic_agents.core import cto_gate

    marker = tmp_path / ".cto_approved"
    marker.write_text("false")
    assert await cto_gate._poll_for_file_approval(marker, poll_interval=0.01, timeout_seconds=1.0) is False


async def test_cancelled_run_is_persisted_as_cancelled(pool, monkeypatch):
    started = asyncio.Event()

    class _Slow:
        async def execute(self):
            started.set()
            await asyncio.sleep(30)

    monkeypatch.setattr(pipeline_jobs, "build_pipeline", lambda _c: _Slow())
    run_id = await pipeline_jobs.submit_pipeline_run("svc", "req")
    await started.wait()
    task = pipeline_jobs.PIPELINE_RUNS[run_id]["_task"]
    assert pipeline_jobs.cancel_run(run_id) is True
    with pytest.raises(asyncio.CancelledError):
        await task
    assert pool.db[run_id]["status"] == "cancelled"
    assert pool.db[run_id]["completed_at"] is not None
    assert pipeline_jobs.cancel_run(run_id) is False  # already done


async def test_shutdown_cancellation_is_persisted_as_interrupted_and_resumable(pool, monkeypatch):
    # A rollout or pod deletion cancels the running task without anyone asking: the run must stay resumable
    # (sre_autopilot only picks up interrupted runs), not look like a user cancel.
    started = asyncio.Event()

    class _Slow:
        async def execute(self):
            started.set()
            await asyncio.sleep(30)

    monkeypatch.setattr(pipeline_jobs, "build_pipeline", lambda _c: _Slow())
    run_id = await pipeline_jobs.submit_pipeline_run("svc", "req")
    await started.wait()
    task = pipeline_jobs.PIPELINE_RUNS[run_id]["_task"]
    task.cancel()  # what the event loop does to leftover tasks at shutdown
    with pytest.raises(asyncio.CancelledError):
        await task
    row = pool.db[run_id]
    assert row["status"] == "interrupted"
    assert "resume_pipeline_run" in row["error"]
    assert row["completed_at"] is None

    # The next process sees it as interrupted and can resume it.
    del pipeline_jobs.PIPELINE_RUNS[run_id]
    resumed = asyncio.Event()

    class _Done:
        async def execute(self):
            resumed.set()

    monkeypatch.setattr(pipeline_jobs, "build_pipeline", lambda _c: _Done())
    assert (await pipeline_jobs.get_run(run_id))["status"] == "interrupted"
    assert await pipeline_jobs.resume_pipeline_run(run_id) == run_id
    await pipeline_jobs.PIPELINE_RUNS[run_id]["_task"]
    assert resumed.is_set()
    assert pool.db[run_id]["status"] == "completed"


async def test_cancel_run_unknown_or_taskless_is_false(pool):
    assert pipeline_jobs.cancel_run("pipe_000000000000") is False
    pipeline_jobs.PIPELINE_RUNS["pipe_aaaaaaaaaaaa"] = _run("failed", _task=None)
    assert pipeline_jobs.cancel_run("pipe_aaaaaaaaaaaa") is False


async def test_resume_refuses_a_run_with_a_live_task(pool, monkeypatch):
    live = asyncio.get_running_loop().create_future()  # not done
    pipeline_jobs.PIPELINE_RUNS["pipe_aaaaaaaaaaaa"] = _run("failed", _task=live)
    assert await pipeline_jobs.resume_pipeline_run("pipe_aaaaaaaaaaaa") is None
    with pytest.raises(RuntimeError):
        await pipeline_jobs.submit_pipeline_run("svc", "req", run_id="pipe_aaaaaaaaaaaa", resume=True)


@pytest.mark.parametrize("bad", ["../etc", "pipe_short", "run-123", "pipe_ZZZZZZZZZZZZ"])
async def test_caller_supplied_run_ids_are_validated(bad):
    with pytest.raises(ValueError):
        await pipeline_jobs.submit_pipeline_run("svc", "req", run_id=bad)


async def test_the_gate_lists_the_cto_s_blockers(monkeypatch, caplog):
    from pydantic_agents.core import cto_gate
    from pydantic_agents.core.models.core import PipelineState

    monkeypatch.setenv("ORCHESTRATION_CTO_OVERRIDE", "1")
    state = PipelineState(run_id="r", stage="advisory", requirement="x", cto_approved=False)
    state.advisory_results = {"cto_blockers": "first blocker\n\n  second blocker  \n"}

    with caplog.at_level("WARNING", logger="pydantic_agents.core.cto_gate"):
        assert await cto_gate.apply(state) is True

    messages = [r.getMessage() for r in caplog.records]
    assert "CTO-identified bottlenecks:" in messages
    assert "  • first blocker" in messages
    assert "  • second blocker" in messages
    assert "ORCHESTRATION_CTO_OVERRIDE set — bypassing gate." in messages


async def test_the_gate_does_not_mention_bottlenecks_when_there_are_none(monkeypatch, caplog):
    from pydantic_agents.core import cto_gate
    from pydantic_agents.core.models.core import PipelineState

    monkeypatch.setenv("ORCHESTRATION_CTO_OVERRIDE", "1")
    state = PipelineState(run_id="r", stage="advisory", requirement="x", cto_approved=False)

    with caplog.at_level("WARNING", logger="pydantic_agents.core.cto_gate"):
        assert await cto_gate.apply(state) is True

    messages = [r.getMessage() for r in caplog.records]
    assert "CTO APPROVAL GATE — Implementation blocked" in messages
    assert not any("bottlenecks" in m for m in messages)


async def test_an_approved_state_passes_the_gate_without_logging_a_block(caplog):
    from pydantic_agents.core import cto_gate
    from pydantic_agents.core.models.core import PipelineState

    state = PipelineState(run_id="r", stage="advisory", requirement="x", cto_approved=True)

    with caplog.at_level("INFO", logger="pydantic_agents.core.cto_gate"):
        assert await cto_gate.apply(state) is True

    assert [r.getMessage() for r in caplog.records] == ["CTO approval gate passed (approved_to_proceed=True)."]


async def test_a_stored_run_keeps_its_blueprint_and_framework_for_a_resume(pool):
    await run_store.save_run("pipe_1", _run("running"))

    stored = await run_store.load_run("pipe_1")

    assert (stored["blueprint"], stored["framework"]) == ("langgraph_full", "langgraph")


async def test_two_concurrent_resumes_start_one_task(pool, monkeypatch):
    started = []

    async def fake_background(run_id, *_a, **_k):
        started.append(run_id)
        await asyncio.sleep(0.05)

    monkeypatch.setattr(pipeline_jobs, "_run_pipeline_in_background", fake_background)
    await run_store.save_run("pipe_aaaaaaaaaaaa", _run("failed"))

    first, second = await asyncio.gather(
        pipeline_jobs.resume_pipeline_run("pipe_aaaaaaaaaaaa"),
        pipeline_jobs.resume_pipeline_run("pipe_aaaaaaaaaaaa"),
        return_exceptions=True,
    )
    await asyncio.sleep(0.1)

    assert len(started) == 1
    assert [first, second].count("pipe_aaaaaaaaaaaa") == 1
    assert pipeline_jobs.PIPELINE_RUNS["pipe_aaaaaaaaaaaa"]["resume_attempts"] == 1


async def test_a_write_from_an_older_attempt_does_not_overwrite_a_resumed_run(pool):
    assert await run_store.save_run("pipe_1", _run("running", attempt=2)) is True
    # a task from attempt 1 (still alive somewhere) finishes late and reports failure
    assert await run_store.save_run("pipe_1", _run("failed", attempt=1, error="late")) is False
    assert pool.db["pipe_1"]["status"] == "running"
    assert pool.db["pipe_1"]["error"] is None
    assert await run_store.save_run("pipe_1", _run("completed", attempt=2)) is True
    assert pool.db["pipe_1"]["status"] == "completed"


async def test_resume_claims_the_next_attempt(pool, monkeypatch):
    await run_store.save_run("pipe_abc123def456", _run("running", attempt=3))
    seen = {}

    async def fake_submit(*_args, **kwargs):
        seen.update(kwargs)
        return kwargs["run_id"]

    monkeypatch.setattr(pipeline_jobs, "submit_pipeline_run", fake_submit)
    assert await pipeline_jobs.resume_pipeline_run("pipe_abc123def456") == "pipe_abc123def456"
    assert seen["attempt"] == 4


async def test_load_run_reports_attempt_zero_for_rows_that_predate_the_column(pool):
    await run_store.save_run("pipe_1", _run("running"))
    del pool.db["pipe_1"]["attempt"]
    assert (await run_store.load_run("pipe_1"))["attempt"] == 0


async def test_the_interrupted_status_is_stored_in_the_row(pool):
    await run_store.save_run("pipe_s1", _run("running", attempt=2))
    assert (await pipeline_jobs.get_run("pipe_s1"))["status"] == "interrupted"
    assert pool.db["pipe_s1"]["status"] == "interrupted"
    assert "restarted" in pool.db["pipe_s1"]["error"]
    # Read back from the row as stored, it is still interrupted, and resume accepts it.
    got = await pipeline_jobs.get_run("pipe_s1")
    assert (got["status"], got["attempt"]) == ("interrupted", 2)


async def test_a_resumed_attempt_is_never_marked_interrupted_by_an_older_read(pool):
    await run_store.save_run("pipe_s2", _run("running", attempt=3))
    marked = await run_store.mark_interrupted(
        "pipe_s2",
        attempt=2,
        error="x",
        in_flight=("running",),
        written_before=pipeline_jobs.PROCESS_STARTED_AT,
    )
    assert marked is False and pool.db["pipe_s2"]["status"] == "running"


async def test_a_row_written_since_this_process_started_is_not_stored_as_interrupted(pool):
    await run_store.save_run("pipe_s3", _run("running"))
    pool.db["pipe_s3"]["updated_at"] = datetime.now(UTC)
    assert (await pipeline_jobs.get_run("pipe_s3"))["status"] == "interrupted"  # still reported
    assert pool.db["pipe_s3"]["status"] == "running"  # but the row is left to its live writer


async def test_the_running_process_s_next_write_replaces_a_stored_interrupted(pool):
    await run_store.save_run("pipe_s4", _run("running", attempt=1))
    await pipeline_jobs.get_run("pipe_s4")
    assert await run_store.save_run("pipe_s4", _run("completed", attempt=1)) is True
    assert pool.db["pipe_s4"]["status"] == "completed"


async def test_mark_interrupted_without_a_database(monkeypatch):
    monkeypatch.setattr(settings, "database_url", None)
    marked = await run_store.mark_interrupted(
        "pipe_s5", attempt=0, error="x", in_flight=("running",), written_before=datetime.now(UTC)
    )
    assert marked is None
