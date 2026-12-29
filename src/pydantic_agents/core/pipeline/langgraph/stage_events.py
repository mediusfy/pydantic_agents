"""Stage events for the LangGraph coding pipeline.

Each top-level node and each node of the implementation subgraph records one ``pipeline_stage_events`` row
(stage, attempt, verdict, duration) through the recorder ``build_stage_event_recorder`` returns. That is a no-op
unless ``STATE_BACKEND=turso``, and a recorder never raises, so this cannot change or break a run.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic_agents.core.adapters.stage_events import StageEventRecorderPort
from pydantic_agents.core.models.core import FailureReport, PipelineState

_DETAIL_MAX_CHARS = 500

NodeFn = Callable[[PipelineState], Awaitable[dict[str, Any]]]


def _failure_detail(delta: dict[str, Any]) -> str:
    report = delta.get("failure_report")
    if isinstance(report, FailureReport):
        return f"{report.source}/{report.error_type}: {report.trace}"[:_DETAIL_MAX_CHARS]
    return ""


def verdict_for(stage: str, state: PipelineState, delta: dict[str, Any]) -> tuple[str, str]:
    """(verdict, detail) for one node's returned delta. ``error`` when the node caught an exception."""
    report = delta.get("failure_report")
    if isinstance(report, FailureReport) and report.error_type == "runtime_error" and report.source == stage:
        return "error", _failure_detail(delta)
    if stage == "ba":
        stories = delta.get("user_stories") or []
        return ("ok", f"{len(stories)} stories") if stories else ("no_stories", "")
    if stage == "advisory":
        how = str((delta.get("advisory_results") or {}).get("cto_gate", ""))
        if delta.get("cto_approved"):
            return "approved", how
        return ("timed_out" if how == "timed_out" else "rejected"), how
    if stage == "implementation":
        if isinstance(report, FailureReport):
            return "failed", _failure_detail(delta)
        return "ok", f"{len(delta.get('artifacts') or [])} artifacts"
    if stage in ("quality_gate", "merge"):
        approved = bool(delta.get("approved"))
        detail = "" if approved else (_failure_detail(delta) or str(delta.get("feedback") or "")[:_DETAIL_MAX_CHARS])
        return ("passed" if approved else "failed"), detail
    del state
    return "ok", ""


def recorded(stage: str, node: NodeFn, recorder: StageEventRecorderPort) -> NodeFn:
    """Wrap ``node`` so its outcome is recorded as a stage event for ``state.run_id``.

    The attempt is the implementation pass the event belongs to, counted from 0 as in the existing-code pipeline:
    the implementation node increments ``refinement_attempts``, so it records the value before it ran, and the
    gate and merge after it record one less.
    """

    async def _node(state: PipelineState) -> dict[str, Any]:
        start = time.monotonic()
        done = state.refinement_attempts
        attempt = done if stage == "implementation" else max(done - 1, 0)
        try:
            delta = await node(state)
        except BaseException as e:  # the nodes catch their own errors; this is a crash or a cancellation
            detail = f"{type(e).__name__}: {e}"[:_DETAIL_MAX_CHARS]
            recorder.record(state.run_id, stage, attempt, "error", int((time.monotonic() - start) * 1000), detail)
            raise
        verdict, detail = verdict_for(stage, state, delta)
        recorder.record(state.run_id, stage, attempt, verdict, int((time.monotonic() - start) * 1000), detail)
        return delta

    return _node
