"""Exercise the independent expiry contract without touching provider resources."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest

from scripts.devbox_lease import MAX_AGE, Inventory, LeaseBook, LeaseHoldError, Release

MARKER = "a" * 32
NEXT = "b" * 32
PROJECT = "pilot"
LIVE = Inventory(PROJECT, {"ours": MARKER, "other": NEXT}, {"ip": MARKER, "unrelated": NEXT}, True)
NO_SERVER = replace(LIVE, servers={"other": NEXT})
GONE = replace(NO_SERVER, primary_ips={"unrelated": NEXT})


def reserve(book, marker=MARKER, **overrides):
    options = {"now": 100, "deadline": 200, "timeout": 60, "cleanup_margin": 10} | overrides
    book.register(PROJECT, marker, **options)


@pytest.mark.parametrize(
    "change",
    [
        {"deadline": 100 + MAX_AGE + 1},
        {"deadline": 169},
        {"timeout": 0},
        {"cleanup_margin": -1},
        {"cleanup_margin": False},
        {"now": float("nan")},
        {"deadline": 10**30},
    ],
)
def test_admission_limits(tmp_path, change):
    book = LeaseBook(tmp_path / "leases")
    with pytest.raises(LeaseHoldError):
        reserve(book, **change)
    assert book.pending() is None


def test_one_slot_is_durable_and_atomic(tmp_path):
    path = tmp_path / "leases"
    barrier = Barrier(2)

    def register(marker):
        book = LeaseBook(path)
        barrier.wait(timeout=10)
        try:
            reserve(book, marker)
        except LeaseHoldError as error:
            assert "Occupied" in str(error)
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(register, [MARKER, NEXT])) == 1
    assert LeaseBook(path).pending() in [(PROJECT, MARKER, 200), (PROJECT, NEXT, 200)]


def test_restart_after_lost_allocation_response(tmp_path):
    path = tmp_path / "leases"
    reserve(LeaseBook(path))
    monitor = LeaseBook(path)
    assert monitor.pending() == (PROJECT, MARKER, 200)
    with pytest.raises(LeaseHoldError, match="Unbound"):
        monitor.reconcile(MARKER, LIVE, now=200)
    with pytest.raises(LeaseHoldError, match="Occupied"):
        reserve(monitor, NEXT)
    with pytest.raises(LeaseHoldError, match="Ambiguous"):
        monitor.bind(MARKER, "ours", replace(LIVE, servers={"ours": MARKER, "copy": MARKER}), now=201)
    with pytest.raises(LeaseHoldError, match="Late binding"):
        monitor.bind(MARKER, "ours", LIVE, now=201)
    assert LeaseBook(path).reconcile(MARKER, LIVE, now=202) == Release(PROJECT, MARKER, "server", "ours")


def test_offline_expiry_requires_both_server_and_ip_absent(tmp_path):
    path = tmp_path / "leases"
    book = LeaseBook(path)
    reserve(book)
    book.bind(MARKER, "ours", LIVE, now=130)
    with pytest.raises(LeaseHoldError, match="not expired"):
        book.reconcile(MARKER, LIVE, now=199)
    for now in (200, 201):
        # Even a successful delete response is insufficient while inventory still shows the server.
        assert LeaseBook(path).reconcile(MARKER, LIVE, now=now) == Release(PROJECT, MARKER, "server", "ours")
    assert book.reconcile(MARKER, NO_SERVER, now=202) == Release(PROJECT, MARKER, "primary_ip", "ip")
    with pytest.raises(LeaseHoldError, match="Occupied"):
        reserve(book, NEXT)
    assert book.reconcile(MARKER, GONE, now=203) is None
    assert LeaseBook(path).pending() is None


def test_early_release_and_slot_reuse(tmp_path):
    book = LeaseBook(tmp_path / "leases")
    reserve(book)
    book.bind(MARKER, "ours", LIVE, now=105)
    assert book.reconcile(MARKER, LIVE, now=110, finished=True).resource_id == "ours"
    assert book.reconcile(MARKER, GONE, now=111, finished=True) is None
    with pytest.raises(LeaseHoldError, match="replayed"):
        reserve(book)
    reserve(book, NEXT, now=120, deadline=220)
    book.bind(NEXT, "other", GONE, now=121)
    with pytest.raises(LeaseHoldError, match="Stale"):
        book.reconcile(MARKER, GONE, now=200)
    assert book.pending() == (PROJECT, NEXT, 220)


@pytest.mark.parametrize(
    "suspect",
    [
        replace(LIVE, project="another"),
        replace(LIVE, complete=False),
        replace(LIVE, servers={"ours": NEXT}),
        replace(LIVE, primary_ips={"ip": NEXT}),
        replace(LIVE, servers={"additional": MARKER}),
        replace(LIVE, primary_ips={"extra": MARKER}),
    ],
)
def test_incomplete_or_conflicting_inventory_permits_no_action(tmp_path, suspect):
    book = LeaseBook(tmp_path / "leases")
    reserve(book)
    book.bind(MARKER, "ours", LIVE, now=102)
    with pytest.raises(LeaseHoldError):
        book.reconcile(MARKER, suspect, now=201)
    assert book.pending() == (PROJECT, MARKER, 200)


@pytest.mark.parametrize("now", [True, 0, -1, 0.1, None])
def test_bad_bind_time_does_not_consume_binding(tmp_path, now):
    book = LeaseBook(tmp_path / "leases")
    reserve(book)
    with pytest.raises(LeaseHoldError, match="Invalid binding time"):
        book.bind(MARKER, "ours", LIVE, now=now)
    book.bind(MARKER, "ours", LIVE, now=105)
    assert book.pending() == (PROJECT, MARKER, 200)
