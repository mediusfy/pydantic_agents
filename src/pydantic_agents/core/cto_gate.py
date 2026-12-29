"""CTO Approval Gate — blocks implementation until CTO agent approves.

Usage in pipeline (main.py):
    from pydantic_agents.core.gates import CTOApprovalGate
    await CTOApprovalGate.apply(state)
"""

import asyncio
import contextlib
import json
import logging
import os
import re
import tempfile
from contextvars import ContextVar
from pathlib import Path

from pydantic_agents.core.models.core import PipelineState

logger = logging.getLogger(__name__)

_APPROVAL_FILE = ".cto_approved"
# ORCHESTRATION_CTO_OVERRIDE=false (or 0, or empty) must not bypass the gate.
_TRUTHY = frozenset({"1", "true", "yes", "on"})
STATUS_WAITING_CTO = "waiting_cto_approval"
_APPROVAL_FILE_PATH: Path | None = None
_RUN_ID_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
# A consumed decision is kept here, per run, before its marker is deleted (AP-109): a crash or restart after the
# consume no longer loses a human's answer, and a resumed run gets the same answer without asking again.
_DECISION_FILE = ".cto_decision"

# How the gate was passed or not, kept in ``state.advisory_results[GATE_OUTCOME_KEY]`` (checkpointed with the state),
# so a timeout is never reported as a rejection and a bypass by ORCHESTRATION_CTO_OVERRIDE is on the record.
GATE_OUTCOME_KEY = "cto_gate"
OUTCOME_CTO_AGENT = "cto_agent_approved"
OUTCOME_APPROVED = "human_approved"
OUTCOME_REJECTED = "human_rejected"
OUTCOME_TIMED_OUT = "timed_out"
OUTCOME_OVERRIDE = "env_override"


def blocked_reason(state: PipelineState) -> str:
    """Why the gate stopped a run, for its failure report: a timeout reads differently from a rejection."""
    if state.advisory_results.get(GATE_OUTCOME_KEY) == OUTCOME_TIMED_OUT:
        return (
            "The CTO gate timed out waiting for a decision (nobody approved or rejected the run). "
            "resume_pipeline_run asks again."
        )
    return "The CTO gate did not approve the run."


# Per-task context carrying (expected_run_id, run_scoped_marker_path) into _poll_for_file_approval while keeping its
# positional signature unchanged for callers and tests that monkeypatch it. Only the gate's own wait sets it; any
# other caller of the poller gets the default ("", None), which polls just the project marker with no run binding.
_gate_poll_ctx: ContextVar[tuple[str, Path | None, str]] = ContextVar("cto_gate_poll_ctx", default=("", None, ""))


def _marker_filename(run_id: str = "") -> str:
    """Marker filename: ``.cto_approved.<run_id>`` when bound to a run, else ``.cto_approved``."""
    if not run_id:
        return _APPROVAL_FILE
    if not (_RUN_ID_COMPONENT.fullmatch(run_id) and ".." not in run_id):
        from pydantic_agents.core.exceptions import PathTraversalError

        raise PathTraversalError(f"Invalid run_id {run_id!r} for approval marker")
    return f"{_APPROVAL_FILE}.{run_id}"


def _project_approval_path(project: str, run_id: str = "") -> Path:
    """The single place the marker's location is derived.

    ``project`` (and optional ``run_id``) arrive as MCP arguments, so they go through ``safe_path_join``: a
    ``project`` of ``../../tmp/x`` must neither read nor write a marker outside ``output_dir``. Both the read and
    the write path call this one helper, because writing the same path expression twice is what let the read path
    lose the guard the write path had (AP-110). Raises ``PathTraversalError`` on an escape.

    The imports stay function-local: ``settings`` and ``utils`` import back into this package.
    """
    from pydantic_agents.core.settings import settings
    from pydantic_agents.core.utils import safe_path_join

    return safe_path_join(settings.output_dir, project, _marker_filename(run_id))


def _approval_file_path(project: str, run_id: str = "") -> Path:
    """Return path for approval marker file inside the project output dir.

    The directory is created only after the path is checked, so a rejected traversal leaves nothing behind.
    """
    path = _project_approval_path(project, run_id=run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _atomic_write_text(path: Path, payload: str) -> None:
    """Write ``payload`` to ``path`` via sibling tempfile + ``os.replace`` so readers never observe a truncated file."""
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f"{_APPROVAL_FILE}.", suffix=".tmp", text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def _decision_path(project: str, run_id: str) -> Path:
    """The per-run decision record in the project's output directory. Like the marker it goes through
    ``safe_path_join`` on its full path, so neither ``project`` nor a symlink at the record can point it outside
    ``output_dir``. Raises ``PathTraversalError`` on an escape or an invalid ``run_id``."""
    from pydantic_agents.core.settings import settings
    from pydantic_agents.core.utils import safe_path_join

    _marker_filename(run_id)  # validates run_id as a single safe path component
    return safe_path_join(settings.output_dir, project, f"{_DECISION_FILE}.{run_id}")


def _record_decision(project: str, run_id: str, approved: bool) -> None:
    path = _decision_path(project, run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(path, json.dumps({"approved": approved, "run_id": run_id}) + "\n")


def recorded_decision(project: str, run_id: str) -> bool | None:
    """The decision already consumed for ``run_id`` (True/False), or None when the gate never got one."""
    if not run_id:
        return None
    return read_marker(_decision_path(project, run_id), expected_run_id=run_id)


def write_approval(project: str, approved: bool = True, *, run_id: str = "", adr_id: str = "") -> Path:
    """Atomically write the structured approval marker for a project (optionally scoped to ``run_id``)."""
    path = _project_approval_path(project, run_id=run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"approved": bool(approved), "run_id": run_id, "adr_id": adr_id}) + "\n"
    _atomic_write_text(path, payload)
    return path


def consume_marker(filepath: Path, *, expected_run_id: str = "") -> bool | None:
    """``read_marker``, then delete the marker when it held a decision for ``expected_run_id``.

    A marker bound to another ``run_id`` returns ``None`` and is left untouched so concurrent runs on the same
    project cannot steal each other's approvals.
    """
    decision = read_marker(filepath, expected_run_id=expected_run_id)
    if decision is not None:
        with contextlib.suppress(OSError):
            filepath.unlink()
    return decision


def _log_unrecognised_marker(length: int) -> None:
    # The file is outside our control, so its content is not logged (it could forge or flood log lines).
    logger.info("CTO approval marker has unrecognised content (%d characters); still waiting.", length)


def _read_json_marker(raw: str, expected_run_id: str) -> bool | None:
    try:
        data = json.loads(raw)
    except ValueError:
        _log_unrecognised_marker(len(raw))
        return None
    if not isinstance(data, dict):
        _log_unrecognised_marker(len(raw))
        return None
    marker_run_id = data.get("run_id", "")
    if not isinstance(marker_run_id, str):
        _log_unrecognised_marker(len(raw))
        return None
    if marker_run_id and expected_run_id and marker_run_id != expected_run_id:
        return None
    approved = data.get("approved")
    if isinstance(approved, bool):
        return approved
    _log_unrecognised_marker(len(raw))
    return None


def read_marker(filepath: Path, *, expected_run_id: str = "") -> bool | None:
    """The decision in an approval marker: True (approved), False (explicitly rejected), or None.

    Empty files return ``None`` (never ``True``), preventing an in-progress shell truncation (`> .cto_approved`) from
    turning an intended rejection into an approval.

    Run binding is best-effort, not a guarantee: for backward compatibility a plain ``true``/``false`` marker, or a
    JSON marker with an empty ``run_id``, is accepted for any ``expected_run_id``. Only a JSON marker naming a
    different run is ignored. ``approve_cto_gate`` always writes the run-bound JSON form.
    """
    if not filepath.exists():
        return None
    try:
        raw = filepath.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw:
        return None
    if raw.startswith(("{", "[")):
        return _read_json_marker(raw, expected_run_id)
    lowered = raw.lower()
    if lowered in ("true", "1", "yes"):
        return True
    if lowered in ("false", "0", "no"):
        return False
    _log_unrecognised_marker(len(raw))
    return None


def _consume_candidates(candidates: tuple[Path, ...], expected_run_id: str, project: str = "") -> bool | None:
    """The first decision among the markers, consumed. With a run id the decision is written to the run's decision
    record before the marker is deleted, so there is no moment at which the answer exists nowhere."""
    for candidate in candidates:
        decision = read_marker(candidate, expected_run_id=expected_run_id)
        if decision is None:
            continue
        if expected_run_id and project:
            _record_decision(project, expected_run_id, decision)
        with contextlib.suppress(OSError):
            candidate.unlink()
        return decision
    return None


async def _poll_for_file_approval(
    filepath: Path, poll_interval: float = 10.0, timeout_seconds: float = 3600.0
) -> bool | None:
    """Wait for a decision in the run-scoped or project `.cto_approved` marker file.

    True (approved), False (rejected), or None when the wait timed out with no decision: a timeout is not a rejection.
    """
    expected_run_id, run_scoped_path, project = _gate_poll_ctx.get()
    candidates: tuple[Path, ...] = (
        (run_scoped_path, filepath) if run_scoped_path and run_scoped_path != filepath else (filepath,)
    )
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_seconds
    while loop.time() < deadline:
        decision = _consume_candidates(candidates, expected_run_id, project)
        if decision is True:
            logger.info("CTO approval marker file detected — proceeding.")
            return True
        if decision is False:
            logger.warning("CTO rejected the run via the marker file.")
            return False
        await asyncio.sleep(poll_interval)
    logger.warning("CTO approval timed out after %.0fs.", timeout_seconds)
    return None


def _log_gate_blocked(state: PipelineState) -> None:
    """Log that implementation is blocked and list the bottlenecks the CTO identified."""
    logger.warning("=" * 60)
    logger.warning("CTO APPROVAL GATE — Implementation blocked")
    logger.warning("=" * 60)
    blockers = [b.strip() for b in state.advisory_results.get("cto_blockers", "").split("\n") if b.strip()]
    if blockers:
        logger.warning("CTO-identified bottlenecks:")
        for blocker in blockers:
            logger.warning("  • %s", blocker)


async def apply(state: PipelineState, project: str = "default", timeout_seconds: float = 3600.0) -> bool:
    """CTO Approval Gate.

    Returns True if implementation should proceed, False if blocked.
    """
    if state.cto_approved:
        logger.info("CTO approval gate passed (approved_to_proceed=True).")
        state.advisory_results[GATE_OUTCOME_KEY] = OUTCOME_CTO_AGENT
        return True

    _log_gate_blocked(state)

    if os.environ.get("ORCHESTRATION_CTO_OVERRIDE", "").strip().lower() in _TRUTHY:
        logger.warning("ORCHESTRATION_CTO_OVERRIDE set — bypassing gate.")
        state.advisory_results[GATE_OUTCOME_KEY] = OUTCOME_OVERRIDE
        return True

    from pydantic_agents.core.limits import run_id_var

    effective_run_id = state.run_id or run_id_var.get() or ""
    filepath = _approval_file_path(project)
    run_filepath = _approval_file_path(project, run_id=effective_run_id) if effective_run_id else None
    candidates: tuple[Path, ...] = (run_filepath, filepath) if run_filepath else (filepath,)

    decision = _consume_candidates(candidates, effective_run_id, project)
    if decision is None:
        # A resumed run whose decision was consumed before the crash or restart: same answer, no second ask.
        decision = recorded_decision(project, effective_run_id)
        if decision is not None:
            logger.info("Using the CTO decision already recorded for run %s.", effective_run_id)
    if decision is not None:
        state.advisory_results[GATE_OUTCOME_KEY] = OUTCOME_APPROVED if decision else OUTCOME_REJECTED
        if decision:
            logger.info("Approval marker file found — proceeding.")
        else:
            logger.error("CTO rejected the run via the marker file. Pipeline will stop.")
        return decision

    target_display = run_filepath or filepath
    logger.info(
        "Pipeline paused. Approve by:\n"
        "  1. Set env ORCHESTRATION_CTO_OVERRIDE=true and rerun\n"
        "  2. Call approve_cto_gate(project_name=%r, run_id=%r, approved=True, adr_id=...) on /mcp/admin\n"
        "  3. Or write 'true' to %s (polling for %ds)",
        project,
        effective_run_id,
        target_display,
        timeout_seconds,
    )
    await _report_status(STATUS_WAITING_CTO)
    ctx_token = _gate_poll_ctx.set((effective_run_id, run_filepath, project))
    try:
        approved = await _poll_for_file_approval(filepath, timeout_seconds=timeout_seconds)
    finally:
        _gate_poll_ctx.reset(ctx_token)
    await _report_status("running")
    if approved is None:
        logger.error("CTO approval not received within timeout. Pipeline will stop.")
        state.advisory_results[GATE_OUTCOME_KEY] = OUTCOME_TIMED_OUT
        return False
    state.advisory_results[GATE_OUTCOME_KEY] = OUTCOME_APPROVED if approved else OUTCOME_REJECTED
    return approved


async def _report_status(status: str) -> None:
    """Show the wait in the run's status (a poll of check_pipeline_status says why nothing is happening)."""
    from pydantic_agents.core.limits import run_id_var

    run_id = run_id_var.get()
    if run_id is None:
        return
    try:
        from pydantic_agents.core.pipeline_jobs import set_run_status

        await set_run_status(run_id, status)
    except Exception as e:  # best-effort, like the run store itself
        logger.debug("Could not report status %s for run %s: %s", status, run_id, e)
