"""Offline contract for one independent Devbox expiry slot. No cloud credentials or API calls."""

import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

MAX_AGE = 55 * 60


class LeaseHoldError(RuntimeError):
    """Stop admission or cleanup and reconcile the existing attempt."""


@dataclass(frozen=True)
class Inventory:
    """Complete, fresh inventory for one project, indexed by provider ID with lease markers as values."""

    project: str
    servers: dict[str, str]
    primary_ips: dict[str, str]
    complete: bool

    def owned(self, marker: str) -> tuple[set[str], set[str]]:
        if self.complete is not True:
            raise LeaseHoldError("Incomplete provider inventory")
        return (
            {key for key, value in self.servers.items() if value == marker},
            {key for key, value in self.primary_ips.items() if value == marker},
        )


@dataclass(frozen=True)
class Release:
    """Revalidate ownership with the provider before each action. Never match by slot name."""

    project: str
    marker: str
    kind: Literal["server", "primary_ip"]
    resource_id: str


class LeaseBook:
    """A private ledger on the independent host. Keep every attempt ID as a replay tombstone."""

    def __init__(self, path: Path):
        self.path = path
        with self._transaction() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS leases (marker TEXT PRIMARY KEY, project TEXT NOT NULL, "
                "deadline INTEGER NOT NULL, latest_start INTEGER NOT NULL, server TEXT, "
                "ips TEXT, released INTEGER NOT NULL DEFAULT 0)"
            )
            db.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_slot ON leases(released) WHERE released=0")

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, isolation_level=None)
        try:
            db.row_factory = sqlite3.Row
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def register(
        self, project: str, marker: str, *, now: int, deadline: int, timeout: int, cleanup_margin: int
    ) -> None:
        """Register before allocation, after the Mac has authorized and reserved the spend."""
        if not isinstance(project, str) or not isinstance(marker, str):
            raise LeaseHoldError("Invalid project or attempt")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", project) or not re.fullmatch(r"[0-9a-f]{32}", marker):
            raise LeaseHoldError("Invalid project or attempt")
        if any(type(n) is not int or not 0 < n <= 2**63 - 1 for n in (now, deadline, timeout, cleanup_margin)):
            raise LeaseHoldError("Invalid lease times")
        if not timeout + cleanup_margin <= deadline - now <= MAX_AGE:
            raise LeaseHoldError("Job does not fit the lease")
        try:
            with self._transaction() as db:
                db.execute(
                    "INSERT INTO leases(project,marker,deadline,latest_start) VALUES(?,?,?,?)",
                    (project, marker, deadline, deadline - timeout - cleanup_margin),
                )
        except sqlite3.IntegrityError as exc:
            raise LeaseHoldError("Occupied slot or replayed attempt") from exc

    def pending(self) -> tuple[str, str, int] | None:
        """Recover the independent schedule after restart, including unbound attempts."""
        with self._transaction() as db:
            row = db.execute("SELECT project,marker,deadline FROM leases WHERE released=0").fetchone()
            return (row["project"], row["marker"], row["deadline"]) if row else None

    @staticmethod
    def _current(db: sqlite3.Connection, marker: str, project: str) -> sqlite3.Row:
        row = db.execute(
            "SELECT * FROM leases WHERE marker=? AND project=? AND released=0", (marker, project)
        ).fetchone()
        if not row:
            raise LeaseHoldError("Stale or unknown attempt")
        return row

    def bind(self, marker: str, server: str, inventory: Inventory, *, now: int) -> None:
        """Record the exact allocation. Only a timely acknowledgment permits upload."""
        if type(now) is not int or now <= 0:
            raise LeaseHoldError("Invalid binding time")
        with self._transaction() as db:
            row = self._current(db, marker, inventory.project)
            servers, ips = inventory.owned(marker)
            if row["server"] is not None or not server or servers != {server} or "" in ips:
                raise LeaseHoldError("Ambiguous allocation or duplicate binding")
            db.execute("UPDATE leases SET server=?,ips=? WHERE marker=?", (server, json.dumps(sorted(ips)), marker))
        if now > row["latest_start"]:
            raise LeaseHoldError("Late binding recorded for release only")

    def reconcile(self, marker: str, inventory: Inventory, *, now: int, finished: bool = False) -> Release | None:
        """Return at most one action. A subsequent provider read must confirm its effect."""
        if type(now) is not int or now <= 0 or type(finished) is not bool:
            raise LeaseHoldError("Invalid release event")
        with self._transaction() as db:
            row = self._current(db, marker, inventory.project)
            servers, ips = inventory.owned(marker)
            if row["server"] is None:
                raise LeaseHoldError("Unbound attempt requires marker reconciliation")
            if not finished and now < row["deadline"]:
                raise LeaseHoldError("Lease has not expired")
            server = row["server"]
            expected_ips = set(json.loads(row["ips"]))
            if servers - {server} or ips - expected_ips:
                raise LeaseHoldError("Unexpected resources bearing this marker")
            if server in inventory.servers and server not in servers:
                raise LeaseHoldError("Server ownership changed")
            if (expected_ips & inventory.primary_ips.keys()) != ips:
                raise LeaseHoldError("IP ownership changed")
            if servers:
                return Release(row["project"], marker, "server", server)
            if ips:
                return Release(row["project"], marker, "primary_ip", min(ips))
            db.execute("UPDATE leases SET released=1 WHERE marker=?", (marker,))
            return None
