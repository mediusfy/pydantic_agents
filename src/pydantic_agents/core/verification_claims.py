"""Mac-only job admission. The gateway and models never open this database."""

import json
import re
import sqlite3
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

from pydantic_agents.core.models.execution import CheckID

_CHECK_IDS = frozenset(get_args(CheckID))

_TOKEN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}")
_SCHEMA = (
    """
CREATE TABLE IF NOT EXISTS attempts (
    id TEXT PRIMARY KEY, scope TEXT NOT NULL, job_key TEXT NOT NULL,
    owner TEXT NOT NULL, state TEXT NOT NULL, provider_id TEXT,
    result INTEGER, released INTEGER NOT NULL DEFAULT 0
)""",
    """CREATE UNIQUE INDEX IF NOT EXISTS active_job ON attempts(scope, job_key) WHERE released = 0""",
    """CREATE TABLE IF NOT EXISTS requests (
    scope TEXT NOT NULL, request_id TEXT NOT NULL, attempt TEXT NOT NULL REFERENCES attempts(id),
    attached INTEGER NOT NULL DEFAULT 1, PRIMARY KEY(scope, request_id)
)""",
)


def _validate_id(value: str) -> None:
    if not isinstance(value, str) or not _TOKEN.fullmatch(value):
        raise ValueError("Invalid local identifier")


def execution_key(project: str, revision: str, tasks: Sequence[str], policy: str) -> str:
    """Return canonical JSON for an immutable, previously authorized checkout."""
    _validate_id(project)
    _validate_id(policy)
    if not re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})", revision):
        raise ValueError("Expected a complete lowercase Git revision")
    approved = sorted(set(tasks))
    if "go_test" not in approved or not _CHECK_IDS.issuperset(approved):
        raise ValueError("Invalid set of approved tasks")
    return json.dumps(["devbox-v1", project, revision, approved, policy], separators=(",", ":"))


def _validate_key(key: str) -> None:
    if type(key) is not str or len(key) > 512:
        raise ValueError("Invalid execution key")
    try:
        version, project, revision, tasks, policy = json.loads(key)
        if (
            version == "devbox-v1"
            and isinstance(tasks, list)
            and key == execution_key(project, revision, tasks, policy)
        ):
            return
    except (TypeError, ValueError, RecursionError) as error:
        raise ValueError("Invalid execution key") from error
    raise ValueError("Expected a canonical execution key")


@dataclass(frozen=True)
class Claim:
    attempt: str
    start: bool
    state: str
    provider_id: str | None
    result: int | None
    attached: bool


class ClaimStore:
    """One local file per trusted dispatcher. No transaction spans a provider call."""

    def __init__(self, path: Path) -> None:
        self.path = path
        with self._connect() as db:
            for statement in _SCHEMA:
                db.execute(statement)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, isolation_level=None, timeout=10)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def claim(self, scope: str, request: str, key: str) -> Claim:
        """Only a successful insert authorizes a start, including after a crash."""
        _validate_id(scope)
        _validate_id(request)
        _validate_key(key)
        with self._connect() as db:
            previous = db.execute(
                "SELECT a.*, r.attached FROM requests r JOIN attempts a ON a.id=r.attempt "
                "WHERE r.scope=? AND r.request_id=?",
                (scope, request),
            ).fetchone()
            if previous:
                if previous["job_key"] != key:
                    raise ValueError("Request already bound to another job")
                return self._receipt(previous, attached=bool(previous["attached"]))

            active = db.execute(
                "SELECT * FROM attempts WHERE scope=? AND job_key=? AND released=0", (scope, key)
            ).fetchone()
            attempt = active["id"] if active else uuid.uuid4().hex
            if not active:
                db.execute(
                    "INSERT INTO attempts(id,scope,job_key,owner,state) VALUES(?,?,?,?,'claimed')",
                    (attempt, scope, key, request),
                )
            db.execute("INSERT INTO requests(scope,request_id,attempt) VALUES(?,?,?)", (scope, request, attempt))
            return self._receipt(active) if active else Claim(attempt, True, "claimed", None, None, True)

    @staticmethod
    def _receipt(row: sqlite3.Row, *, attached: bool = True) -> Claim:
        return Claim(row["id"], False, row["state"], row["provider_id"], row["result"], attached)

    def detach(self, scope: str, request: str) -> None:
        """A follower cannot cancel the underlying job."""
        _validate_id(scope)
        _validate_id(request)
        with self._connect() as db:
            changed = db.execute(
                "UPDATE requests SET attached=0 WHERE scope=? AND request_id=? AND attached=1 "
                "AND attempt IN (SELECT id FROM attempts WHERE scope=? AND owner<>?)",
                (scope, request, scope, request),
            )
            if not changed.rowcount:
                raise ValueError("No attached follower")

    def record(
        self,
        scope: str,
        owner: str,
        attempt: str,
        state: Literal["running", "uncertain", "released"],
        *,
        provider_id: str | None = None,
        exit_code: int | None = None,
    ) -> None:
        """Only mark released after independent release confirmation or a confirmed local completion."""
        _validate_id(scope)
        _validate_id(owner)
        _validate_id(attempt)
        if provider_id is not None:
            _validate_id(provider_id)
        if state not in {"running", "uncertain", "released"}:
            raise ValueError("Invalid claim state")
        if exit_code is not None and (state != "released" or type(exit_code) is not int):
            raise ValueError("Only confirmed outcomes can carry an exit code")
        with self._connect() as db:
            current = db.execute(
                "SELECT * FROM attempts WHERE scope=? AND id=? AND owner=? AND released=0", (scope, attempt, owner)
            ).fetchone()
            if not current or (state == "running" and current["state"] != "claimed"):
                raise ValueError("Attempt is not owned or transition is stale")
            if current["provider_id"] and provider_id != current["provider_id"]:
                raise ValueError("Provider identity mismatch")
            db.execute(
                "UPDATE attempts SET state=?,provider_id=?,result=?,released=? WHERE id=?",
                (state, provider_id, exit_code, state == "released", attempt),
            )
