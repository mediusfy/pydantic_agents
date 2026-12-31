"""Independent clients share a single admission and cannot replay a lost provider response."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from pydantic_agents.core.models.execution import ExecutionAdvice, VerificationRun
from pydantic_agents.core.verification_claims import ClaimStore, execution_key

SHA = "1" * 40
TASKS = ["go_race", "go_test"]


def test_every_manager_check_can_be_claimed_with_the_baseline():
    checks = VerificationRun.model_json_schema()["properties"]["approved"]["items"]["enum"]
    for check in checks:
        key = execution_key("pilot", SHA, ["go_test", check], "v1")
        assert json.loads(key)[3] == sorted({"go_test", check})


def test_manager_and_advice_accept_the_full_catalogue():
    for model, field in ((VerificationRun, "approved"), (ExecutionAdvice, "order")):
        schema = model.model_json_schema()["properties"][field]
        assert schema["maxItems"] == len(schema["items"]["enum"])


def test_canonical_identity():
    key = execution_key("pilot", SHA, TASKS, "v1")
    assert key == f'["devbox-v1","pilot","{SHA}",["go_race","go_test"],"v1"]'
    assert key == execution_key("pilot", SHA, TASKS[::-1] + TASKS, "v1")
    assert key != execution_key("second", SHA, TASKS, "v1")
    assert key != execution_key("pilot", "f" * 64, TASKS, "v1")
    assert key != execution_key("pilot", SHA, ["go_test"], "v1")
    assert key != execution_key("pilot", SHA, TASKS, "v2")


@pytest.mark.parametrize(
    "project,revision,tasks",
    [
        ("../escape", SHA, TASKS),
        ("project", "HEAD", TASKS),
        ("project", SHA, ["go_race"]),
        ("project", SHA, ["go_test", "sh"]),
    ],
)
def test_reject_unapproved_inputs(project, revision, tasks):
    with pytest.raises(ValueError):
        execution_key(project, revision, tasks, "v1")


def test_two_clients_share_one_reservation(tmp_path):
    path = tmp_path / "jobs.db"
    barrier = Barrier(2)
    key = execution_key("pilot", SHA, TASKS, "v1")

    def submit(name):
        db = ClaimStore(path)
        barrier.wait(timeout=10)
        receipt = db.claim("scope", name, key)
        if receipt.start:
            with (tmp_path / "reservations").open("a") as out:
                out.write(name + "\n")
        return name, receipt

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = sorted(pool.map(submit, ["agentA", "agentB"]), key=lambda pair: pair[1].start)
    assert a[1].attempt == b[1].attempt
    assert (tmp_path / "reservations").read_text().splitlines() == [b[0]]
    db = ClaimStore(path)
    db.detach("scope", a[0])
    assert not db.claim("scope", a[0], key).attached
    with pytest.raises(ValueError):
        db.detach("scope", b[0])
    with pytest.raises(ValueError):
        db.record("scope", a[0], a[1].attempt, "released")
    with pytest.raises(ValueError):
        db.claim("scope", b[0], execution_key("different", SHA, TASKS, "v1"))
    assert db.claim("scope", b[0], key).state == "claimed"


def test_recover_crash_without_reallocating(tmp_path):
    path = tmp_path / "jobs.db"
    key = execution_key("pilot", SHA, TASKS, "v1")
    attempt = ClaimStore(path).claim("mac", "request", key)
    # Provider allocated; process died before the receipt was recorded.
    db = ClaimStore(path)
    assert not db.claim("mac", "new", key).start
    assert not db.claim("mac", "request", key).start
    assert db.claim("different-scope", "request", key).start
    db.record("mac", "request", attempt.attempt, "uncertain", provider_id="server1")
    unknown = ClaimStore(path).claim("mac", "new", key)
    assert not unknown.start and unknown.provider_id == "server1" and unknown.state == "uncertain"
    with pytest.raises(ValueError):
        db.record("mac", "request", attempt.attempt, "released", provider_id="server2")
    with pytest.raises(ValueError):
        db.record("mac", "request", attempt.attempt, "running", provider_id="server1")
    db.record("mac", "request", attempt.attempt, "released", provider_id="server1", exit_code=17)
    assert db.claim("mac", "new", key).result == 17
    retry = db.claim("mac", "explicit-rerun", key)
    assert retry.start and retry.attempt != attempt.attempt
    assert not db.claim("mac", "request", key).start
    with pytest.raises(ValueError):
        db.record("mac", "request", attempt.attempt, "released", provider_id="server1")


def test_local_completion(tmp_path):
    db = ClaimStore(tmp_path / "local.db")
    key = execution_key("pilot", SHA, TASKS, "v1")
    attempt = db.claim("local", "r", key).attempt
    with pytest.raises(ValueError):
        db.record("local", "r", attempt, "running", exit_code=0)
    with pytest.raises(ValueError):
        db.record("local", "r", attempt, "bogus")
    db.record("local", "r", attempt, "running")
    db.record("local", "r", attempt, "released", exit_code=0)
    assert db.claim("local", "r", key).result == 0


def test_admission_rejects_noncanonical_key(tmp_path):
    db = ClaimStore(tmp_path / "jobs.db")
    key = execution_key("pilot", SHA, TASKS, "v1")
    for invalid in ("", " " + key, "null", key.replace("devbox-v1", "other"), key.replace('"pilot"', '[]')):
        with pytest.raises(ValueError):
            db.claim("scope", "request", invalid)
    assert db.claim("scope", "request", key).start


def test_schema_error_rolls_back_initialization(tmp_path):
    import sqlite3
    from contextlib import closing

    path = tmp_path / "jobs.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE active_job (data TEXT)")
        with pytest.raises(sqlite3.OperationalError, match="active_job"):
            ClaimStore(path)
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='attempts'").fetchall()


@pytest.mark.parametrize("bad", ["", "../escape", None, "a" * 129])
def test_invalid_claim_identifiers_fail_before_lookup(tmp_path, bad):
    db = ClaimStore(tmp_path / "claims.db")
    for args in [(bad, "user"), ("scope", bad)]:
        with pytest.raises(ValueError, match="Invalid local identifier"):
            db.detach(*args)
    for args in [(bad, "user", "attempt"), ("scope", bad, "attempt"), ("scope", "user", bad)]:
        with pytest.raises(ValueError, match="Invalid local identifier"):
            db.record(*args, state="running")
