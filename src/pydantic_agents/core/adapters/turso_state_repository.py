import logging
import time

from pydantic import ValidationError

from pydantic_agents.core.adapters.state_repository import StateRepositoryPort
from pydantic_agents.core.adapters.turso_db import close_state_db, ensure_schema, open_state_db, state_db_path
from pydantic_agents.core.models.core import PipelineState

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS pipeline_checkpoints (
    run_id     TEXT NOT NULL,
    stage      TEXT NOT NULL,
    state_json TEXT NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (run_id, stage)
)
"""
_INDEX = "CREATE INDEX IF NOT EXISTS idx_checkpoints_updated ON pipeline_checkpoints(updated_at)"


class TursoStateRepository(StateRepositoryPort):
    """
    Embedded Turso (SQLite-compatible) implementation of the StateRepositoryPort.

    One database file per project, holding every run's checkpoints. Requires the
    optional ``turso`` extra (``pyturso``).
    """

    def __init__(self, project_name: str, db_path: str | None = None):
        self.project_name = project_name
        self.db_path = db_path if db_path is not None else state_db_path(project_name)
        # The connection and lock are shared with every other adapter on this file (see turso_db).
        db = open_state_db(self.db_path)
        self._conn = db.conn
        self._lock = db.lock
        self._closed = False
        try:
            ensure_schema(db, _SCHEMA, _INDEX)
        except BaseException:
            self.close()  # give the reference back, or the file stays open for good
            raise

    def save(self, run_id: str, stage: str, state: PipelineState) -> None:
        data = state.model_dump_json()
        with self._lock:
            self._conn.execute(
                "INSERT INTO pipeline_checkpoints (run_id, stage, state_json, updated_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(run_id, stage) DO UPDATE SET "
                "state_json = excluded.state_json, updated_at = excluded.updated_at",
                (run_id, stage, data, time.time()),
            )
            self._conn.commit()
        logger.info(f"State saved to turso: stage='{stage}' run='{run_id}' db={self.db_path}")

    def load(self, run_id: str, stage: str) -> PipelineState | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT state_json FROM pipeline_checkpoints WHERE run_id = ? AND stage = ?",
                (run_id, stage),
            ).fetchone()
        if row is None:
            return None
        try:
            return PipelineState.model_validate_json(row[0])
        except (ValidationError, ValueError) as e:
            logger.warning(f"Corrupted checkpoint for stage '{stage}': {e}")
            return None

    def exists(self, run_id: str, stage: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM pipeline_checkpoints WHERE run_id = ? AND stage = ?",
                (run_id, stage),
            ).fetchone()
        return row is not None

    def clear(self, run_id: str) -> None:
        with self._lock:
            cursor = self._conn.execute("DELETE FROM pipeline_checkpoints WHERE run_id = ?", (run_id,))
            count = cursor.rowcount
            self._conn.commit()
        logger.info(f"State cleared: {count} rows for run {run_id}")

    def find_latest_run_id(self) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT run_id FROM pipeline_checkpoints ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()
        return row[0] if row else None

    def close(self) -> None:
        """Give back this adapter's reference to the shared connection (closed when no adapter holds it)."""
        if not self._closed:
            self._closed = True
            close_state_db(self.db_path)
