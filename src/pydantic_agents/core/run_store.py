"""Durable record of background pipeline runs, in the pgvector PostgreSQL database (table ``pipeline_runs``).

``PIPELINE_RUNS`` in ``pipeline_jobs`` stays the in-process view (it holds the asyncio task handle); this store
is what survives a restart, so a poll after the pod restarted still finds the run and can say it was interrupted.
The first poll or autopilot scan that finds such a run stores ``interrupted`` in its row (``mark_interrupted``).
Persistence is best-effort, like the other database helpers: with no DATABASE_URL, or an unreachable database,
every call logs and returns None, and runs behave as before (memory only).

Each submit of a run (the first one, and every resume) carries an ``attempt`` number one higher than the stored
row's. A write from an older attempt never overwrites a newer one: a task that outlived a resume elsewhere (another
pod, or a process that was only presumed dead) cannot put its stale ``running`` or ``failed`` back over the resumed
run (ADR 0002, AP-108).
"""

import logging
from datetime import datetime
from typing import Any

from pydantic_agents.core import vector_db
from pydantic_agents.core.settings import settings

logger = logging.getLogger(__name__)

_COLUMNS = (
    "status",
    "project",
    "requirement",
    "blueprint",
    "framework",
    "resume_attempts",
    "result",
    "error",
    "started_at",
    "completed_at",
    "elapsed_seconds",
)
# Per process: skips CREATE TABLE IF NOT EXISTS after the first success. Two concurrent first calls both run it,
# which is harmless because the statement is idempotent.
_table_ready = False


def enabled() -> bool:
    return bool(settings.database_url)


async def _ensure_table(conn: Any) -> None:
    global _table_ready
    if _table_ready:
        return
    await conn.execute(
        """
        CREATE TABLE IF NOT EXISTS pipeline_runs (
            run_id          TEXT PRIMARY KEY,
            status          TEXT NOT NULL,
            project         TEXT NOT NULL,
            requirement     TEXT,
            result          TEXT,
            error           TEXT,
            started_at      TIMESTAMPTZ,
            completed_at    TIMESTAMPTZ,
            elapsed_seconds DOUBLE PRECISION,
            updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    # Added later: a resume after a restart must rebuild the same pipeline (blueprint, framework), and the autopilot
    # must be able to stop resuming a run that keeps getting interrupted. Idempotent for tables that predate them.
    await conn.execute("ALTER TABLE pipeline_runs ADD COLUMN IF NOT EXISTS blueprint TEXT")
    await conn.execute("ALTER TABLE pipeline_runs ADD COLUMN IF NOT EXISTS framework TEXT")
    await conn.execute("ALTER TABLE pipeline_runs ADD COLUMN IF NOT EXISTS resume_attempts INTEGER NOT NULL DEFAULT 0")
    await conn.execute("ALTER TABLE pipeline_runs ADD COLUMN IF NOT EXISTS attempt INTEGER NOT NULL DEFAULT 0")
    await conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_pipeline_runs_status_updated ON pipeline_runs (status, updated_at)"
    )
    _table_ready = True


def _ts(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


async def save_run(run_id: str, run: dict[str, Any]) -> bool | None:
    """Upsert the persistable fields of a run. Never raises.

    Returns False when the stored row belongs to a newer attempt (``run["attempt"]`` is lower), so nothing was
    written; True when written; None with no database or on a database error.
    """
    if not enabled():
        return None

    async def _op(conn: Any) -> Any:
        await _ensure_table(conn)
        return await conn.execute(
            """
            INSERT INTO pipeline_runs
                (run_id, status, project, requirement, result, error, started_at, completed_at, elapsed_seconds,
                 blueprint, framework, resume_attempts, attempt)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
            ON CONFLICT (run_id) DO UPDATE SET
                status = EXCLUDED.status, result = EXCLUDED.result, error = EXCLUDED.error,
                resume_attempts = EXCLUDED.resume_attempts, attempt = EXCLUDED.attempt,
                completed_at = EXCLUDED.completed_at, elapsed_seconds = EXCLUDED.elapsed_seconds,
                updated_at = now()
            WHERE pipeline_runs.attempt <= EXCLUDED.attempt
            """,
            run_id,
            run.get("status"),
            run.get("project"),
            run.get("requirement"),
            run.get("result"),
            run.get("error"),
            _ts(run.get("started_at")),
            _ts(run.get("completed_at")),
            run.get("elapsed_seconds"),
            run.get("blueprint"),
            run.get("framework"),
            int(run.get("resume_attempts") or 0),
            int(run.get("attempt") or 0),
        )

    try:
        status = await vector_db.with_connection(_op)
    except Exception as exc:  # best-effort by design
        logger.warning("Could not persist pipeline run %s (%s: %s)", run_id, type(exc).__name__, exc)
        return None
    # asyncpg reports "INSERT 0 <rows>"; 0 rows means the conflict's WHERE refused the update.
    if isinstance(status, str) and status.endswith(" 0"):
        logger.warning(
            "Ignored a stale write to pipeline run %s: attempt %s is older than the stored one",
            run_id,
            run.get("attempt"),
        )
        return False
    return True


async def mark_interrupted(
    run_id: str, *, attempt: int, error: str, in_flight: tuple[str, ...], written_before: datetime
) -> bool | None:
    """Store ``interrupted`` for a run whose process died, so the row itself says so (ADR 0002, AP-108).

    Compare-and-set: only a row still in one of ``in_flight``, at the same ``attempt``, and last written before
    ``written_before`` (this process's start) changes. A resume (a newer attempt) or any write since this process
    started wins. ``updated_at`` is left alone: it records the run's own last write, which the interrupted-run scan
    compares against. If the run was in fact alive in another process, its next write (same attempt) replaces this
    status again. Never raises; True when the row changed, False when the guard refused it, None with no database.
    """
    if not enabled():
        return None

    async def _op(conn: Any) -> Any:
        await _ensure_table(conn)
        return await conn.execute(
            "UPDATE pipeline_runs SET status = 'interrupted', error = $2 "
            "WHERE run_id = $1 AND attempt = $3 AND status = ANY($4::text[]) AND updated_at < $5",
            run_id,
            error,
            attempt,
            list(in_flight),
            written_before,
        )

    try:
        status = await vector_db.with_connection(_op)
    except Exception as exc:
        logger.warning("Could not mark pipeline run %s interrupted (%s: %s)", run_id, type(exc).__name__, exc)
        return None
    return status == "UPDATE 1" if isinstance(status, str) else None


async def list_runs(statuses: tuple[str, ...], *, updated_before: datetime, limit: int = 20) -> list[dict[str, Any]]:
    """Stored runs in one of ``statuses`` whose row was last written before ``updated_before``, oldest first, as
    ``PIPELINE_RUNS``-shaped dicts plus ``run_id`` (ISO timestamps). Never raises; [] with no database."""
    if not enabled():
        return []

    async def _op(conn: Any) -> Any:
        await _ensure_table(conn)
        return await conn.fetch(
            "SELECT * FROM pipeline_runs WHERE status = ANY($1::text[]) AND updated_at < $2 "
            "ORDER BY updated_at LIMIT $3",
            list(statuses),
            updated_before,
            limit,
        )

    try:
        rows = await vector_db.with_connection(_op)
    except Exception as exc:
        logger.warning("Could not list pipeline runs (%s: %s)", type(exc).__name__, exc)
        return []
    out = []
    for row in rows:
        run = {"run_id": row["run_id"], **{k: row[k] for k in _COLUMNS}}
        for key in ("started_at", "completed_at"):
            run[key] = run[key].isoformat() if run[key] else None
        run["attempt"] = int(row.get("attempt") or 0)
        out.append(run)
    return out


async def recent_requirements(limit: int = 50) -> list[dict[str, Any]]:
    """Recent requirements across pipeline runs (run_id, project, requirement, status, completed_at), newest
    first, as plain dicts (ISO timestamps). Read-only, for the `product_strategist` agent's requirement-history
    signal (ADR-0001 / AP-82). Never raises; [] with no database or on error.
    """
    if not enabled():
        return []

    async def _op(conn: Any) -> Any:
        await _ensure_table(conn)
        return await conn.fetch(
            """
            SELECT run_id, project, requirement, status, completed_at
            FROM pipeline_runs
            WHERE requirement IS NOT NULL
            ORDER BY completed_at DESC NULLS LAST
            LIMIT $1
            """,
            limit,
        )

    try:
        rows = await vector_db.with_connection(_op)
    except Exception as exc:
        logger.warning("Could not load recent requirements (%s: %s)", type(exc).__name__, exc)
        return []
    out = []
    for row in rows:
        item = dict(row)
        item["completed_at"] = item["completed_at"].isoformat() if item.get("completed_at") else None
        out.append(item)
    return out


async def load_run(run_id: str) -> dict[str, Any] | None:
    """The stored run as a ``PIPELINE_RUNS``-shaped dict (ISO timestamps), or None. Never raises."""
    if not enabled():
        return None

    async def _op(conn: Any) -> Any:
        await _ensure_table(conn)
        return await conn.fetchrow("SELECT * FROM pipeline_runs WHERE run_id = $1", run_id)

    try:
        row = await vector_db.with_connection(_op)
    except Exception as exc:
        logger.warning("Could not load pipeline run %s (%s: %s)", run_id, type(exc).__name__, exc)
        return None
    if row is None:
        return None
    run = {k: row[k] for k in _COLUMNS}
    for key in ("started_at", "completed_at"):
        run[key] = run[key].isoformat() if run[key] else None
    run["attempt"] = int(row.get("attempt") or 0)
    return run
