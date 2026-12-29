"""One shared connection per embedded Turso database file.

A project's ``state.db`` holds checkpoints, stage events and LangGraph threads, written by three different
adapters. pyturso connections to the same file do not wait for each other: a write on a second connection while
the first has an open transaction fails at once with ``database is locked``. So every adapter in the process goes
through the same connection and the same lock, taken from this registry, instead of opening its own.

Each adapter holds one reference: ``open_state_db`` takes it and ``close_state_db`` gives it back, and the connection
closes when the last holder gives its reference back. So one adapter's ``close()`` never closes the file under another.
Adapters that are never closed keep their file open for the life of the process, which is what the server wants
(one ``state.db`` per project) and is bounded by the number of projects.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Any

from pydantic_agents.core.settings import settings
from pydantic_agents.core.utils import safe_path_join

STATE_DB_FILENAME = "state.db"


@dataclass(frozen=True)
class SharedTursoDB:
    """A connection and the lock every caller holds around its statements and commit."""

    path: str
    conn: Any
    lock: threading.RLock


_registry: dict[str, SharedTursoDB] = {}
_refcounts: dict[str, int] = {}
_registry_lock = threading.Lock()


def state_db_path(project_name: str) -> str:
    """``CHECKPOINT_DIR/<project>/state.db``, creating the directory.

    ``project_name`` can come from an MCP argument, so it goes through ``safe_path_join``: a name with ``..`` or an
    absolute path raises ``PathTraversalError`` instead of opening a database outside ``CHECKPOINT_DIR``.
    """
    directory = safe_path_join(settings.checkpoint_dir, project_name)
    os.makedirs(directory, exist_ok=True)
    return str(directory / STATE_DB_FILENAME)


def _import_turso() -> Any:
    try:
        import turso
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise RuntimeError(
            "state_backend='turso' requires the 'turso' extra: pip install pydantic-agents[turso]"
        ) from e
    return turso


def open_state_db(db_path: str) -> SharedTursoDB:
    """Take a reference to the process-wide connection for ``db_path``, opening it on first use.

    Give it back with ``close_state_db`` once, when the caller is done.
    """
    key = os.path.realpath(db_path)
    with _registry_lock:
        db = _registry.get(key)
        if db is None:
            db = SharedTursoDB(path=db_path, conn=_import_turso().connect(db_path), lock=threading.RLock())
            _registry[key] = db
        _refcounts[key] = _refcounts.get(key, 0) + 1
        return db


def ensure_schema(db: SharedTursoDB, *statements: str) -> None:
    """Run idempotent ``CREATE ... IF NOT EXISTS`` statements and commit."""
    with db.lock:
        for statement in statements:
            db.conn.execute(statement)
        db.conn.commit()


def close_state_db(db_path: str) -> None:
    """Give back one reference to ``db_path``'s connection; the last one closes it. Unknown paths are ignored."""
    key = os.path.realpath(db_path)
    with _registry_lock:
        remaining = _refcounts.get(key, 0) - 1
        if remaining > 0:
            _refcounts[key] = remaining
            return
        _refcounts.pop(key, None)
        db = _registry.pop(key, None)
        # Closed under the registry lock, so an open_state_db for the same file cannot reopen it mid-close.
        if db is not None:
            with db.lock:
                db.conn.close()
