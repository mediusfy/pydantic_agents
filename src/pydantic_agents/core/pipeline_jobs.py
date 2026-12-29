"""Pipeline jobs — async background task management for long-running pipelines.

This module provides lightweight in-process background task execution so MCP
tools can submit a pipeline run, return a run_id immediately, and let the
caller poll for completion. No Redis/DB dependency — simple asyncio task + dict.

``PIPELINE_RUNS`` is the process-local view (it holds the task handle). Every status change is also written
to the ``pipeline_runs`` table (``core/run_store.py``, best-effort), so after a restart ``get_run`` still finds
a run and reports one that was in flight as ``interrupted``; ``resume_pipeline_run`` restarts it from its
checkpoints.

A task cancelled by ``cancel_run`` (the admin ``cancel_pipeline_run`` tool) ends ``cancelled``. Any other
cancellation is the server shutting down (a rollout or a pod deletion cancels the tasks still running), so the run
ends ``interrupted`` and ``sre_autopilot`` or ``resume_pipeline_run`` can pick it up again.

A run's final status comes from the pipeline's final state, not from "execute() returned": ``completed`` only
when the gates approved, ``failed`` with the failure report otherwise (no stories, CTO rejection, retries
exhausted, or an exception).
"""

import asyncio
import logging
import re
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import logfire

from pydantic_agents.core import run_store
from pydantic_agents.core.limits import run_id_var
from pydantic_agents.core.models.core import PipelineState
from pydantic_agents.core.pipeline.config import BLUEPRINTS, PipelineConfig
from pydantic_agents.core.pipeline.factory import build_pipeline
from pydantic_agents.core.settings import settings

logger = logging.getLogger(__name__)

# In-memory store of pipeline runs. Keyed by run_id.
# Each entry: { "status": str, "project": str, "result": str | None,
#               "error": str | None, "started_at": str, "completed_at": str | None,
#               "elapsed_seconds": float | None, "_task": asyncio.Task | None }
PIPELINE_RUNS: dict[str, dict[str, Any]] = {}

_RUN_ID = re.compile(r"pipe_[0-9a-f]{12}")

STATUS_WAITING_CTO = "waiting_cto_approval"
_IN_FLIGHT = ("pending", "running", STATUS_WAITING_CTO)
STATUS_INTERRUPTED = "interrupted"
_INTERRUPTED_ERROR = "The server restarted while this run was in flight. Use resume_pipeline_run to continue it."
# A stored in-flight row last written before this moment was cut off by a restart: no task of this process owns it.
PROCESS_STARTED_AT = datetime.now(UTC)


def cancel_run(run_id: str) -> bool:
    """Cancel a live run on request. Returns False when the run has no live task in this process. The request is
    recorded on the run first, so the task's cancellation is stored as ``cancelled`` and not as ``interrupted``."""
    run = PIPELINE_RUNS.get(run_id)
    task = (run or {}).get("_task")
    if run is None or task is None or task.done():
        return False
    run["_cancel_requested"] = True
    task.cancel()
    return True


async def set_run_status(run_id: str, status: str, **fields: Any) -> None:
    """Update a live run's status (and any other fields) in memory and in the store; unknown runs are ignored."""
    run = PIPELINE_RUNS.get(run_id)
    if run is None:
        return
    run["status"] = status
    run.update(fields)
    await run_store.save_run(run_id, run)


async def submit_pipeline_run(
    project_name: str,
    requirement: str,
    *,
    run_id: str | None = None,
    resume: bool = False,
    blueprint: str = "new_feature",
    framework: str | None = None,
    resume_attempts: int = 0,
    attempt: int = 1,
) -> str:
    """Submit a pipeline run as a background asyncio task.

    Creates a new asyncio task running the pipeline the blueprint names (assembled via ``build_pipeline``),
    records its status in ``PIPELINE_RUNS``, and returns the run_id immediately. The caller polls ``get_run``.
    ``attempt`` must be higher than the stored row's (``resume_pipeline_run`` passes the stored one plus 1), so a
    task left over from an earlier attempt can no longer write to the row.
    """
    if run_id is None:
        run_id = f"pipe_{uuid.uuid4().hex[:12]}"
    elif not _RUN_ID.fullmatch(run_id):
        raise ValueError(f"Invalid run id {run_id!r}: expected pipe_ followed by 12 hex characters")
    if blueprint not in BLUEPRINTS:
        raise ValueError(f"Unknown blueprint {blueprint!r}. Available: {', '.join(BLUEPRINTS)}")
    live = PIPELINE_RUNS.get(run_id, {}).get("_task")
    if live is not None and not live.done():
        raise RuntimeError(f"Run {run_id} still has a live task; cancel it before resubmitting")

    PIPELINE_RUNS[run_id] = {
        "status": "pending",
        "project": project_name,
        "requirement": requirement,
        "blueprint": blueprint,
        "framework": framework or BLUEPRINTS[blueprint].get("framework", "legacy"),
        "resume_attempts": resume_attempts,
        "attempt": attempt,
        "result": None,
        "error": None,
        "started_at": datetime.now(UTC).isoformat(),
        "completed_at": None,
        "elapsed_seconds": None,
    }

    # Fire-and-forget background task; stash the handle so cancel_pipeline_run can reach it. The handle is stored
    # before the first await: a second submit of the same id (two concurrent resumes) then sees a live task and is
    # refused, instead of starting a second task whose handle nothing could cancel.
    task = asyncio.create_task(_run_pipeline_in_background(run_id, project_name, requirement, resume))
    PIPELINE_RUNS[run_id]["_task"] = task
    _evict_finished_runs()
    await run_store.save_run(run_id, PIPELINE_RUNS[run_id])

    return run_id


# Finished runs kept in memory (the run store holds them durably); older ones are dropped so a long-lived server
# does not accumulate every requirement and result it ever ran.
MAX_FINISHED_RUNS_IN_MEMORY = 200


def _evict_finished_runs() -> None:
    """Drop the oldest finished runs beyond the cap. ``started_at`` is an ISO string, which sorts chronologically; a
    run without one sorts first and is evicted first, which is fine: it is also the least informative."""
    finished = [
        (run.get("started_at") or "", run_id)
        for run_id, run in PIPELINE_RUNS.items()
        if run.get("_task") is None or run["_task"].done()
    ]
    for _, run_id in sorted(finished)[: max(0, len(finished) - MAX_FINISHED_RUNS_IN_MEMORY)]:
        del PIPELINE_RUNS[run_id]


def _outcome(project_name: str, state: Any) -> tuple[str, str | None, str | None]:
    """(status, result, error) from a pipeline's final state. ``None`` (a pipeline that returns nothing) counts as
    completed for backwards compatibility with wrappers that do not report a state."""
    if not isinstance(state, PipelineState):
        return "completed", f"Pipeline completed for project '{project_name}'.", None
    if state.approved:
        return (
            "completed",
            f"Pipeline completed for project '{project_name}'. Artifacts written to "
            f"{Path(settings.output_dir) / project_name}/.",
            None,
        )
    if state.failure_report is not None:
        return "failed", None, f"{state.failure_report.source}: {state.failure_report.trace}"
    return "failed", None, "The pipeline finished without approval (gate retries exhausted)."


async def _run_pipeline_in_background(run_id: str, project_name: str, requirement: str, resume: bool = False) -> None:
    """Run the pipeline in a background task, updating ``PIPELINE_RUNS`` and the run store."""
    start_time = time.time()
    run = PIPELINE_RUNS[run_id]

    span_attrs: dict[str, Any] = {"run_id": run_id, "project": project_name, "langfuse.session.id": run_id}
    with logfire.span("pipeline.background_run", **span_attrs):
        run["status"] = "running"
        await run_store.save_run(run_id, run)
        run_id_var.set(run_id)  # this task's own context: sent to LiteLLM as the Langfuse session id
        try:
            config = PipelineConfig(
                project=project_name,
                step="all",
                blueprint=run.get("blueprint", "new_feature"),
                framework=run.get("framework") or "legacy",
                resume=resume,
                auto_yes=True,
                requirement=requirement,
                run_id=run_id,
            )
            pipeline = build_pipeline(config)
            final_state = await pipeline.execute()
        except asyncio.CancelledError:
            if run.get("_cancel_requested"):
                run["status"] = "cancelled"
                run["error"] = "Task was cancelled"
            else:
                # Nobody asked: the server is shutting down. Leave the run resumable from its checkpoints.
                logger.warning("Pipeline run %s was cut off by a server shutdown; storing it as interrupted", run_id)
                run["status"] = STATUS_INTERRUPTED
                run["error"] = _INTERRUPTED_ERROR
            # Re-raise so the asyncio task is marked cancelled, not completed.
            raise
        except Exception as e:
            logger.exception("Pipeline run %s failed: %s", run_id, e)
            run["status"] = "failed"
            run["error"] = f"{type(e).__name__}: {e}"
        else:
            run["status"], run["result"], run["error"] = _outcome(project_name, final_state)
        finally:
            elapsed = time.time() - start_time
            if run["status"] != STATUS_INTERRUPTED:
                run["completed_at"] = datetime.now(UTC).isoformat()
            run["elapsed_seconds"] = elapsed
            # Shielded: a cancelled task must still record that it was cancelled.
            await asyncio.shield(run_store.save_run(run_id, run))


async def get_run(run_id: str) -> dict[str, Any] | None:
    """The run from memory, else from the database. A stored run that is still pending/running but has no live
    task in this process was cut off by a restart, so it is reported as ``interrupted``, and that status is stored
    in its row when the row was last written before this process started (``run_store.mark_interrupted``)."""
    run = PIPELINE_RUNS.get(run_id)
    if run is not None:
        return run
    stored = await run_store.load_run(run_id)
    if stored is not None and stored["status"] in _IN_FLIGHT:
        await _store_interrupted(run_id, stored)
        stored["status"] = STATUS_INTERRUPTED
        stored["error"] = _INTERRUPTED_ERROR
    return stored


async def _store_interrupted(run_id: str, stored: dict[str, Any]) -> None:
    await run_store.mark_interrupted(
        run_id,
        attempt=int(stored.get("attempt") or 0),
        error=_INTERRUPTED_ERROR,
        in_flight=_IN_FLIGHT,
        written_before=PROCESS_STARTED_AT,
    )


async def list_interrupted_runs(limit: int = 20) -> dict[str, dict[str, Any]]:
    """Runs ``get_run`` would report as ``interrupted``: already stored as interrupted, or still
    pending/running/waiting-on-CTO in the database, last written before this process started, and unknown to this
    process's ``PIPELINE_RUNS``. The latter are stored as interrupted on the way. Used by ``sre_autopilot`` to find
    runs worth auto-resuming. Like ``get_run``'s report, this assumes one server process per database: a row
    another live process is still running would also look interrupted here (its next write puts its own status
    back, and the attempt guard keeps a resumed run safe from its stale writes)."""
    stored = await run_store.list_runs(
        (*_IN_FLIGHT, STATUS_INTERRUPTED), updated_before=PROCESS_STARTED_AT, limit=limit
    )
    interrupted: dict[str, dict[str, Any]] = {}
    for run in stored:
        run_id = run.pop("run_id")
        if run_id in PIPELINE_RUNS:
            continue
        if run["status"] in _IN_FLIGHT:
            await _store_interrupted(run_id, run)
            run["error"] = _INTERRUPTED_ERROR
        interrupted[run_id] = {**run, "status": STATUS_INTERRUPTED}
    return interrupted


async def resume_pipeline_run(run_id: str) -> str | None:
    """Restart an interrupted or failed run under the same id, resuming from its checkpoints.

    Returns the run id, or None when the run is unknown, still running, or already completed.
    """
    live = PIPELINE_RUNS.get(run_id, {}).get("_task")
    if live is not None and not live.done():
        return None  # a task is still alive (e.g. a cancel not yet reaped): keep its handle reachable
    run = await get_run(run_id)
    if run is None or run["status"] not in (STATUS_INTERRUPTED, "failed", "cancelled"):
        return None
    return await submit_pipeline_run(
        run["project"],
        run.get("requirement") or "",
        run_id=run_id,
        resume=True,
        blueprint=run.get("blueprint") or "new_feature",
        framework=run.get("framework"),
        resume_attempts=int(run.get("resume_attempts") or 0) + 1,
        attempt=int(run.get("attempt") or 0) + 1,
    )
