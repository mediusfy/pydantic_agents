"""LangGraph checkpointer parity between the disk files and the Turso ``langgraph_threads`` table."""

import threading

import pytest
from langgraph.checkpoint.base import empty_checkpoint

from pydantic_agents.core.adapters.turso_db import close_state_db, open_state_db, state_db_path
from pydantic_agents.core.pipeline.langgraph.checkpointer import (
    DiskCheckpointSaver,
    TursoCheckpointSaver,
    build_checkpoint_saver,
)
from pydantic_agents.core.settings import settings

BACKENDS = ["disk", "turso"]


@pytest.fixture
def make_saver(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "checkpoint_dir", tmp_path)

    def _make(backend: str, project: str = "proj"):
        if backend == "turso":
            pytest.importorskip("turso")
            return TursoCheckpointSaver(project)
        return DiskCheckpointSaver(project)

    return _make


def _put(saver, thread_id: str, step: int = 1):
    config = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {"stage": f"s{step}"}
    checkpoint["channel_versions"] = {"stage": step}
    return saver.put(config, checkpoint, {"source": "loop", "step": step}, {"stage": step})


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_new_saver_sees_the_threads_an_earlier_one_wrote(make_saver, backend):
    first = make_saver(backend)
    saved = _put(first, "run-a")
    first.put_writes(saved, [("stage", "w")], task_id="t1")

    second = make_saver(backend)  # what a restarted process builds
    restored = second.get_tuple({"configurable": {"thread_id": "run-a", "checkpoint_ns": ""}})
    assert restored is not None
    assert restored.checkpoint["id"] == saved["configurable"]["checkpoint_id"]
    assert restored.pending_writes == [("t1", "stage", "w")]


@pytest.mark.parametrize("backend", BACKENDS)
def test_get_tuple_loads_a_thread_written_after_the_saver_started(make_saver, backend):
    reader = make_saver(backend)
    writer = make_saver(backend)
    _put(writer, "late")
    assert reader.get_tuple({"configurable": {"thread_id": "late", "checkpoint_ns": ""}}) is not None


@pytest.mark.parametrize("backend", BACKENDS)
def test_find_latest_run_id_and_delete_thread(make_saver, backend, monkeypatch):
    saver = make_saver(backend)
    assert saver.find_latest_run_id() is None
    clock = iter([100.0, 200.0])
    monkeypatch.setattr("pydantic_agents.core.pipeline.langgraph.checkpointer.time.time", lambda: next(clock))
    _put(saver, "older")
    _put(saver, "newer")
    if backend == "disk":  # disk orders by mtime; make it deterministic
        import os

        os.utime(saver._filepath("older"), (100, 100))
        os.utime(saver._filepath("newer"), (200, 200))
    assert saver.find_latest_run_id() == "newer"

    saver.delete_thread("newer")
    assert saver.find_latest_run_id() == "older"
    assert make_saver(backend).get_tuple({"configurable": {"thread_id": "newer", "checkpoint_ns": ""}}) is None


def test_a_corrupt_turso_payload_is_skipped(make_saver):
    saver = make_saver("turso")
    _put(saver, "good")
    db = open_state_db(saver.db_path)
    with db.lock:
        db.conn.execute("INSERT INTO langgraph_threads (thread_id, payload, updated_at) VALUES ('bad', '{not json', 0)")
        db.conn.commit()

    fresh = make_saver("turso")
    assert fresh.get_tuple({"configurable": {"thread_id": "good", "checkpoint_ns": ""}}) is not None
    assert fresh.get_tuple({"configurable": {"thread_id": "bad", "checkpoint_ns": ""}}) is None


@pytest.mark.parametrize("backend, expected", [("disk", DiskCheckpointSaver), ("turso", TursoCheckpointSaver)])
def test_build_checkpoint_saver_follows_state_backend(tmp_path, monkeypatch, backend, expected):
    if backend == "turso":
        pytest.importorskip("turso")
    monkeypatch.setattr(settings, "checkpoint_dir", tmp_path)
    monkeypatch.setattr(settings, "state_backend", backend)
    assert type(build_checkpoint_saver("proj")) is expected


def test_all_turso_adapters_share_one_connection_so_writes_never_hit_database_is_locked(tmp_path, monkeypatch):
    """Separate pyturso connections fail with 'database is locked' while another holds a write transaction."""
    pytest.importorskip("turso")
    from pydantic_agents.core.adapters.stage_events import TursoStageEventRecorder
    from pydantic_agents.core.adapters.turso_state_repository import TursoStateRepository
    from pydantic_agents.core.models.core import PipelineState

    monkeypatch.setattr(settings, "checkpoint_dir", tmp_path)
    repo = TursoStateRepository("proj")
    recorder = TursoStageEventRecorder("proj")
    saver = TursoCheckpointSaver("proj")
    assert repo._conn is recorder._conn is saver._db.conn

    errors: list[BaseException] = []

    def work(i: int) -> None:
        try:
            repo.save(f"run{i}", "s", PipelineState(run_id=f"run{i}", stage="s"))
            recorder.record(f"run{i}", "s", 1, "passed", 1)
            _put(saver, f"run{i}")
        except BaseException as e:  # noqa: BLE001 - collected for the assertion below
            errors.append(e)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert len(recorder.list_events("run3")) == 1
    assert repo.load("run5", "s") is not None
    assert TursoCheckpointSaver("proj").get_tuple({"configurable": {"thread_id": "run7", "checkpoint_ns": ""}})


def test_the_connection_closes_only_when_the_last_holder_gives_it_back(tmp_path, monkeypatch):
    pytest.importorskip("turso")
    monkeypatch.setattr(settings, "checkpoint_dir", tmp_path)
    path = state_db_path("proj")
    first = open_state_db(path)
    assert open_state_db(path) is first  # two references
    close_state_db(path)
    assert open_state_db(path) is first  # still open: one reference was left (now two again)
    close_state_db(path)
    close_state_db(path)  # last reference: closed
    close_state_db(path)  # an extra close is ignored
    assert open_state_db(path) is not first
    close_state_db(path)


def test_closing_one_adapter_leaves_the_others_working(tmp_path, monkeypatch):
    pytest.importorskip("turso")
    from pydantic_agents.core.adapters.stage_events import TursoStageEventRecorder
    from pydantic_agents.core.adapters.turso_state_repository import TursoStateRepository

    monkeypatch.setattr(settings, "checkpoint_dir", tmp_path)
    repo = TursoStateRepository("proj")
    recorder = TursoStageEventRecorder("proj")
    saver = TursoCheckpointSaver("proj")

    repo.close()
    repo.close()  # a second close does not give back another adapter's reference
    recorder.record("r", "ba", 0, "ok", 1)
    assert len(recorder.list_events("r")) == 1
    _put(saver, "r")

    recorder.close()
    saver.close()
    saver.close()
    assert open_state_db(saver.db_path).conn is not saver._db.conn  # the last close closed it
    close_state_db(saver.db_path)


@pytest.mark.parametrize("project", ["../outside", "/etc", "a/../../b"])
def test_state_db_path_refuses_a_project_outside_checkpoint_dir(tmp_path, monkeypatch, project):
    from pydantic_agents.core.exceptions import PathTraversalError

    monkeypatch.setattr(settings, "checkpoint_dir", tmp_path / "ckpt")
    with pytest.raises(PathTraversalError):
        state_db_path(project)


def test_disk_saver_copes_with_its_directory_disappearing(make_saver, monkeypatch, tmp_path):
    saver = make_saver("disk")
    _put(saver, "t")
    # checkpoint_dir recreates the directory, so the guard only matters in the window after it: simulate that.
    gone = str(tmp_path / "gone")
    monkeypatch.setattr(DiskCheckpointSaver, "checkpoint_dir", property(lambda _self: gone))
    assert saver.find_latest_run_id() is None
    assert DiskCheckpointSaver("proj").get_tuple({"configurable": {"thread_id": "t", "checkpoint_ns": ""}}) is None
    saver.close()  # a no-op for files, so callers can close either backend


def test_a_failed_construction_gives_its_reference_back(tmp_path, monkeypatch):
    import os

    pytest.importorskip("turso")
    from pydantic_agents.core.adapters import stage_events, turso_db, turso_state_repository
    from pydantic_agents.core.adapters.stage_events import TursoStageEventRecorder
    from pydantic_agents.core.adapters.turso_state_repository import TursoStateRepository

    monkeypatch.setattr(settings, "checkpoint_dir", tmp_path)

    def boom(*_a, **_k):
        raise RuntimeError("schema")

    # The repository and recorder import ensure_schema by name; the saver looks it up on turso_db when built.
    for module in (turso_db, stage_events, turso_state_repository):
        monkeypatch.setattr(module, "ensure_schema", boom)
    key = os.path.realpath(state_db_path("proj"))
    for cls in (TursoStateRepository, TursoStageEventRecorder, TursoCheckpointSaver):
        with pytest.raises(RuntimeError, match="schema"):
            cls("proj")
        assert key not in turso_db._refcounts and key not in turso_db._registry
