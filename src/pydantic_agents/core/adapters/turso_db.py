"""One shared connection per embedded Turso database file.

A project's ``state.db`` holds checkpoints, stage events and LangGraph threads, written by three different
adapters. pyturso connections to the same file do not wait for each other: a write on a second connection while
the first has an open transaction fails at once with ``database is locked``. So every adapter in the process goes
through the same connection and the same lock, taken from this registry, instead of opening its own.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Any

from pydantic_agents.core.settings import settings

STATE_DB_FILENAME = "state.db"


@dataclass(frozen=True)
class SharedTursoDB:
    """A connection and the lock every caller holds around its statements and commit."""

    path: str
    conn: Any
    lock: threading.RLock


_registry: dict[str, SharedTursoDB] = {}
_registry_lock = threading.Lock()


def state_db_path(project_name: str) -> str:
    """``CHECKPOINT_DIR/<project>/state.db``, creating the directory."""
    directory = os.path.join(str(settings.checkpoint_dir), project_name)
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, STATE_DB_FILENAME)


def _import_turso() -> Any:
    try:
        import turso
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise RuntimeError(
            "state_backend='turso' requires the 'turso' extra: pip install pydantic-agents[turso]"
        ) from e
    return turso


def open_state_db(db_path: str) -> SharedTursoDB:
    """Return the process-wide connection for ``db_path``, opening it on first use."""
    key = os.path.realpath(db_path)
    with _registry_lock:
        db = _registry.get(key)
        if db is None:
            db = SharedTursoDB(path=db_path, conn=_import_turso().connect(db_path), lock=threading.RLock())
            _registry[key] = db
        return db


def ensure_schema(db: SharedTursoDB, *statements: str) -> None:
    """Run idempotent ``CREATE ... IF NOT EXISTS`` statements and commit."""
    with db.lock:
        for statement in statements:
            db.conn.execute(statement)
        db.conn.commit()


def close_state_db(db_path: str) -> None:
    """Close and forget the connection for ``db_path``; every adapter using it must be done with it."""
    key = os.path.realpath(db_path)
    with _registry_lock:
        db = _registry.pop(key, None)
    if db is not None:
        with db.lock:
            db.conn.close()
