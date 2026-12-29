import abc
import logging
import os
import time
from dataclasses import dataclass

from pydantic_agents.core.adapters.turso_db import (
    STATE_DB_FILENAME,
    close_state_db,
    ensure_schema,
    open_state_db,
    state_db_path,
)
from pydantic_agents.core.exceptions import PathTraversalError
from pydantic_agents.core.settings import settings
from pydantic_agents.core.utils import safe_path_join

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS pipeline_stage_events (
    id          INTEGER PRIMARY KEY,
    run_id      TEXT NOT NULL,
    stage       TEXT NOT NULL,
    attempt     INTEGER NOT NULL,
    verdict     TEXT NOT NULL,
    duration_ms INTEGER NOT NULL,
    detail      TEXT NOT NULL DEFAULT '',
    created_at  REAL NOT NULL
)
"""
_INDEX = "CREATE INDEX IF NOT EXISTS idx_stage_events_run ON pipeline_stage_events(run_id, id)"


@dataclass(frozen=True)
class StageEvent:
    run_id: str
    stage: str
    attempt: int
    verdict: str
    duration_ms: int
    detail: str = ""


class StageEventRecorderPort(abc.ABC):
    """Port for recording per-stage outcomes (retries, gate verdicts) of a pipeline run.

    Implementations must never raise: recording is best-effort and must not break a run.
    """

    @abc.abstractmethod
    def record(self, run_id: str, stage: str, attempt: int, verdict: str, duration_ms: int, detail: str = "") -> None:
        pass


class NullStageEventRecorder(StageEventRecorderPort):
    def record(self, run_id: str, stage: str, attempt: int, verdict: str, duration_ms: int, detail: str = "") -> None:
        del run_id, stage, attempt, verdict, duration_ms, detail  # intentionally discarded


class TursoStageEventRecorder(StageEventRecorderPort):
    """Appends stage events to the project's embedded Turso database (same file as checkpoints)."""

    def __init__(self, project_name: str, db_path: str | None = None):
        self.db_path = db_path if db_path is not None else state_db_path(project_name)
        db = open_state_db(self.db_path)
        self._conn = db.conn
        self._lock = db.lock
        self._closed = False
        try:
            ensure_schema(db, _SCHEMA, _INDEX)
        except BaseException:
            self.close()  # give the reference back, or the file stays open for good
            raise

    def record(self, run_id: str, stage: str, attempt: int, verdict: str, duration_ms: int, detail: str = "") -> None:
        try:
            with self._lock:
                self._conn.execute(
                    "INSERT INTO pipeline_stage_events "
                    "(run_id, stage, attempt, verdict, duration_ms, detail, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (run_id, stage, attempt, verdict, duration_ms, detail, time.time()),
                )
                self._conn.commit()
        except Exception as e:
            logger.warning(f"Failed to record stage event {stage}/{attempt}: {e}")

    def list_events(self, run_id: str) -> list[StageEvent]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT run_id, stage, attempt, verdict, duration_ms, detail "
                "FROM pipeline_stage_events WHERE run_id = ? ORDER BY id",
                (run_id,),
            ).fetchall()
        return [StageEvent(*row) for row in rows]

    def close(self) -> None:
        """Give back this adapter's reference to the shared connection (closed when no adapter holds it)."""
        if not self._closed:
            self._closed = True
            close_state_db(self.db_path)


def build_stage_event_recorder(project_name: str) -> StageEventRecorderPort:
    """Return the recorder selected by ``settings.state_backend`` (no-op unless "turso")."""
    if settings.state_backend == "turso":
        try:
            return TursoStageEventRecorder(project_name)
        except Exception as e:
            logger.warning(f"Stage event recording disabled, Turso unavailable: {e}")
    return NullStageEventRecorder()


def stage_event_summary(project_name: str, run_id: str, limit: int = 20) -> str:
    """The run's latest stage events as text lines for a status reply; "" when there are none to show.

    Empty unless ``STATE_BACKEND=turso`` and the project's ``state.db`` already exists (this never creates one).
    Never raises: a status call must not fail because the audit log could not be read.
    """
    if settings.state_backend != "turso" or not project_name or not run_id:
        return ""
    try:
        db_path = str(safe_path_join(settings.checkpoint_dir, project_name, STATE_DB_FILENAME))
    except PathTraversalError:
        return ""
    if not os.path.exists(db_path):
        return ""
    recorder: TursoStageEventRecorder | None = None
    try:
        recorder = TursoStageEventRecorder(project_name, db_path=db_path)
        events = recorder.list_events(run_id)
    except Exception as e:
        logger.warning(f"Could not read stage events for run {run_id}: {e}")
        return ""
    finally:
        if recorder is not None:
            recorder.close()  # give back its reference; every status call would otherwise add one
    if not events:
        return ""
    shown = events[-limit:]
    lines = [f"Stages (last {len(shown)} of {len(events)}):"] if len(events) > len(shown) else ["Stages:"]
    for ev in shown:
        detail = f" — {ev.detail[:160]}" if ev.detail else ""
        lines.append(f"- {ev.stage} #{ev.attempt}: {ev.verdict} ({ev.duration_ms / 1000:.1f}s){detail}")
    return "\n".join(lines) + "\n"
