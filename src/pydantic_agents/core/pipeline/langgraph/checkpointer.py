"""Persistent disk-backed LangGraph checkpointer.

Subclasses LangGraph's ``InMemorySaver`` (``MemorySaver``) and mirrors each thread's serialized
``storage``, ``writes`` and ``blobs`` entries to ``<checkpoint_dir>/<project>/<thread_id>__langgraph.ckpt``
as JSON + base64 (never ``pickle``), using atomic temp-file replacement. That lets ``resume=True``
continue a LangGraph pipeline across process restarts when ``CHECKPOINT_DIR`` is on persistent storage,
without requiring an external Postgres checkpointer service.

With ``STATE_BACKEND=turso`` the same payloads go to the ``langgraph_threads`` table of the project's
``state.db`` instead (``TursoCheckpointSaver``), next to the stage checkpoints and stage events.
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.checkpoint.memory import MemorySaver

from pydantic_agents.core.settings import settings

logger = logging.getLogger(__name__)

_FILE_SUFFIX = "__langgraph.ckpt"


def _enc_typed(pair: tuple[str, bytes]) -> list[str]:
    return [pair[0], base64.b64encode(pair[1]).decode("ascii")]


def _dec_typed(raw: Sequence[Any]) -> tuple[str, bytes]:
    return (str(raw[0]), base64.b64decode(str(raw[1])))


class DiskCheckpointSaver(MemorySaver):
    """``MemorySaver`` backed by atomic per-thread files under ``settings.checkpoint_dir/<project>``."""

    def __init__(self, project_name: str = "default", base_dir: str | Path | None = None) -> None:
        super().__init__()
        self.project_name = project_name
        self._base_dir = Path(base_dir) if base_dir is not None else None
        self._load_all()

    @property
    def checkpoint_dir(self) -> str:
        root = self._base_dir if self._base_dir is not None else settings.checkpoint_dir
        path = os.path.join(str(root), self.project_name)
        os.makedirs(path, exist_ok=True)
        return path

    def _filepath(self, thread_id: str) -> str:
        safe = thread_id.replace("/", "_").replace(" ", "_").replace("..", "_")
        return os.path.join(self.checkpoint_dir, f"{safe}{_FILE_SUFFIX}")

    def _serialize_thread(self, thread_id: str) -> dict[str, Any]:
        storage_out: dict[str, dict[str, Any]] = {}
        for ns, ns_map in self.storage.get(thread_id, {}).items():
            storage_out[ns] = {
                cid: [_enc_typed(ckpt), _enc_typed(meta), parent_id] for cid, (ckpt, meta, parent_id) in ns_map.items()
            }
        writes_out = [
            {
                "ns": ns,
                "cid": cid,
                "items": [
                    [task_id, idx, w_task_id, channel, _enc_typed(val), task_path]
                    for (task_id, idx), (w_task_id, channel, val, task_path) in inner.items()
                ],
            }
            for (tid, ns, cid), inner in self.writes.items()
            if tid == thread_id
        ]
        blobs_out = [
            [ns, channel, version, _enc_typed(val)]
            for (tid, ns, channel, version), val in self.blobs.items()
            if tid == thread_id
        ]
        return {"thread_id": thread_id, "storage": storage_out, "writes": writes_out, "blobs": blobs_out}

    def _persist_thread(self, thread_id: str) -> None:
        self._write_payload(thread_id, json.dumps(self._serialize_thread(thread_id)))

    # --- Storage hooks: one serialized payload per thread. TursoCheckpointSaver overrides these five. ---

    def _write_payload(self, thread_id: str, payload: str) -> None:
        filepath = self._filepath(thread_id)
        tmp_path = f"{filepath}.tmp"
        with open(tmp_path, "w") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, filepath)

    def _read_payload(self, thread_id: str) -> str | None:
        fpath = self._filepath(thread_id)
        if not os.path.exists(fpath):
            return None
        with open(fpath) as f:
            return f.read()

    def _iter_payloads(self) -> Iterator[tuple[str, str]]:
        """(label for logs, payload) for every stored thread."""
        d = self.checkpoint_dir
        try:
            names = os.listdir(d)
        except FileNotFoundError:  # removed while the saver is alive
            return
        for fname in names:
            if not fname.endswith(_FILE_SUFFIX):
                continue
            fpath = os.path.join(d, fname)
            try:
                with open(fpath) as f:
                    yield fpath, f.read()
            except OSError as exc:
                logger.warning("Unreadable LangGraph checkpoint %s: %s", fpath, exc)

    def _delete_payload(self, thread_id: str) -> None:
        fpath = self._filepath(thread_id)
        if os.path.exists(fpath):
            with contextlib.suppress(OSError):
                os.remove(fpath)

    def _latest_thread_id(self) -> str | None:
        d = self.checkpoint_dir
        try:
            files = [f for f in os.listdir(d) if f.endswith(_FILE_SUFFIX)]
            files.sort(key=lambda f: os.path.getmtime(os.path.join(d, f)), reverse=True)
        except FileNotFoundError:  # the directory or a file was removed while the saver is alive
            return None
        return files[0][: -len(_FILE_SUFFIX)] if files else None

    def _restore_text(self, label: str, payload: str) -> None:
        try:
            self._restore_payload(json.loads(payload))
        except (ValueError, KeyError, TypeError) as exc:
            logger.warning("Corrupted LangGraph checkpoint %s: %s", label, exc)

    def _restore_payload(self, data: dict[str, Any]) -> None:
        thread_id = str(data.get("thread_id") or "")
        if not thread_id:
            return
        for ns, ns_map in (data.get("storage") or {}).items():
            for cid, triple in ns_map.items():
                self.storage[thread_id][ns][cid] = (
                    _dec_typed(triple[0]),
                    _dec_typed(triple[1]),
                    triple[2],
                )
        for entry in data.get("writes") or []:
            outer_key = (thread_id, str(entry["ns"]), str(entry["cid"]))
            for item in entry.get("items") or []:
                task_id, idx, w_task_id, channel, val, task_path = item
                self.writes[outer_key][(str(task_id), int(idx))] = (
                    str(w_task_id),
                    str(channel),
                    _dec_typed(val),
                    str(task_path),
                )
        for ns, channel, version, val in data.get("blobs") or []:
            self.blobs[(thread_id, str(ns), str(channel), version)] = _dec_typed(val)

    def _load_all(self) -> None:
        for label, payload in self._iter_payloads():
            self._restore_text(label, payload)

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id = str(config.get("configurable", {}).get("thread_id") or "")
        if thread_id and thread_id not in self.storage:
            try:
                payload = self._read_payload(thread_id)
            except OSError as exc:
                logger.warning("Unreadable LangGraph checkpoint for thread %s: %s", thread_id, exc)
                payload = None
            if payload is not None:
                self._restore_text(thread_id, payload)
        return super().get_tuple(config)

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        saved = super().put(config, checkpoint, metadata, new_versions)
        thread_id = str(config.get("configurable", {}).get("thread_id") or "")
        if thread_id:
            self._persist_thread(thread_id)
        return saved

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        super().put_writes(config, writes, task_id, task_path)
        thread_id = str(config.get("configurable", {}).get("thread_id") or "")
        if thread_id:
            self._persist_thread(thread_id)

    def delete_thread(self, thread_id: str) -> None:
        super().delete_thread(thread_id)
        self._delete_payload(thread_id)

    def find_latest_run_id(self) -> str | None:
        """Most recently written thread id, or None."""
        return self._latest_thread_id()

    def close(self) -> None:
        """Release storage resources: nothing to do for files (the Turso saver gives back its connection)."""


_THREADS_SCHEMA = """
CREATE TABLE IF NOT EXISTS langgraph_threads (
    thread_id  TEXT PRIMARY KEY,
    payload    TEXT NOT NULL,
    updated_at REAL NOT NULL
)
"""
_THREADS_INDEX = "CREATE INDEX IF NOT EXISTS idx_langgraph_threads_updated ON langgraph_threads(updated_at)"


class TursoCheckpointSaver(DiskCheckpointSaver):
    """The same per-thread payloads, stored as rows of ``langgraph_threads`` in the project's ``state.db``.

    Selected with ``STATE_BACKEND=turso``. The payload format is the disk one, so only where it is kept differs;
    the connection is shared with the checkpoint repository and stage-event recorder on the same file.
    """

    def __init__(self, project_name: str = "default", db_path: str | None = None) -> None:
        from pydantic_agents.core.adapters.turso_db import ensure_schema, open_state_db, state_db_path

        self.db_path = db_path if db_path is not None else state_db_path(project_name)
        self._db = open_state_db(self.db_path)
        self._closed = False
        try:
            ensure_schema(self._db, _THREADS_SCHEMA, _THREADS_INDEX)
            super().__init__(project_name)
        except BaseException:
            self.close()  # give the reference back, or the file stays open for good
            raise

    def _write_payload(self, thread_id: str, payload: str) -> None:
        with self._db.lock:
            self._db.conn.execute(
                "INSERT INTO langgraph_threads (thread_id, payload, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(thread_id) DO UPDATE SET payload = excluded.payload, updated_at = excluded.updated_at",
                (thread_id, payload, time.time()),
            )
            self._db.conn.commit()

    def _read_payload(self, thread_id: str) -> str | None:
        with self._db.lock:
            row = self._db.conn.execute(
                "SELECT payload FROM langgraph_threads WHERE thread_id = ?", (thread_id,)
            ).fetchone()
        return None if row is None else str(row[0])

    def _iter_payloads(self) -> Iterator[tuple[str, str]]:
        with self._db.lock:
            rows = self._db.conn.execute("SELECT thread_id, payload FROM langgraph_threads").fetchall()
        for thread_id, payload in rows:
            yield f"{self.db_path}#{thread_id}", str(payload)

    def _delete_payload(self, thread_id: str) -> None:
        with self._db.lock:
            self._db.conn.execute("DELETE FROM langgraph_threads WHERE thread_id = ?", (thread_id,))
            self._db.conn.commit()

    def close(self) -> None:
        """Give back this saver's reference to the shared connection (closed when no adapter holds it)."""
        # Imported here like open_state_db in __init__: the disk saver must not import the Turso adapters.
        from pydantic_agents.core.adapters.turso_db import close_state_db

        if not self._closed:
            self._closed = True
            close_state_db(self.db_path)

    def _latest_thread_id(self) -> str | None:
        with self._db.lock:
            row = self._db.conn.execute(
                "SELECT thread_id FROM langgraph_threads ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()
        return None if row is None else str(row[0])


def build_checkpoint_saver(project_name: str) -> DiskCheckpointSaver:
    """The LangGraph checkpointer selected by ``settings.state_backend`` (default: disk files)."""
    if settings.state_backend == "turso":
        return TursoCheckpointSaver(project_name)
    return DiskCheckpointSaver(project_name)
