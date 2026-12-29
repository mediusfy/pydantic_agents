"""Stage events recorded by the LangGraph coding pipeline, and their summary in check_pipeline_status."""

from unittest.mock import patch

import pytest

pytest.importorskip("turso")

from pydantic_agents.core.adapters.stage_events import (  # noqa: E402
    StageEventRecorderPort,
    TursoStageEventRecorder,
    stage_event_summary,
)
from pydantic_agents.core.models.core import Artifact, FailureReport, PipelineState, UserStory  # noqa: E402
from pydantic_agents.core.pipeline.config import PipelineConfig  # noqa: E402
from pydantic_agents.core.pipeline.langgraph.stage_events import recorded, verdict_for  # noqa: E402
from pydantic_agents.core.settings import settings  # noqa: E402


class _ListRecorder(StageEventRecorderPort):
    def __init__(self):
        self.events = []

    def record(self, run_id, stage, attempt, verdict, duration_ms, detail=""):
        self.events.append((run_id, stage, attempt, verdict, detail))


def _state(**kw):
    return PipelineState(run_id="r1", stage="x", **kw)


def _runtime(source):
    return FailureReport(source=source, error_type="runtime_error", trace="boom")


@pytest.mark.parametrize(
    "stage, delta, expected",
    [
        ("ba", {"user_stories": [UserStory(id="1", title="t", gherkin="g")]}, ("ok", "1 stories")),
        ("ba", {"user_stories": []}, ("no_stories", "")),
        ("ba", {"failure_report": _runtime("ba")}, ("error", "ba/runtime_error: boom")),
        ("advisory", {"cto_approved": True}, ("approved", "")),
        ("advisory", {"cto_approved": False}, ("rejected", "")),
        (
            "advisory",
            {"cto_approved": False, "advisory_results": {"cto_gate": "timed_out"}},
            ("timed_out", "timed_out"),
        ),
        (
            "advisory",
            {"cto_approved": True, "advisory_results": {"cto_gate": "env_override"}},
            ("approved", "env_override"),
        ),
        ("implementation", {"artifacts": [Artifact(agent_name="b", files={})]}, ("ok", "1 artifacts")),
        (
            "implementation",
            {"failure_report": FailureReport(source="test_suite", error_type="test_failure", trace="t")},
            ("failed", "test_suite/test_failure: t"),
        ),
        ("quality_gate", {"approved": True}, ("passed", "")),
        ("quality_gate", {"approved": False, "feedback": "too clever"}, ("failed", "too clever")),
        ("merge", {"approved": False, "failure_report": _runtime("merge")}, ("error", "merge/runtime_error: boom")),
        ("other", {}, ("ok", "")),
    ],
)
def test_verdict_for(stage, delta, expected):
    assert verdict_for(stage, _state(), delta) == expected


async def test_recorded_numbers_the_gate_with_the_implementation_pass_it_checks():
    rec = _ListRecorder()

    async def gate(_state):
        return {"approved": True}

    await recorded("quality_gate", gate, rec)(_state(refinement_attempts=2))
    await recorded("ba", gate, rec)(_state())
    assert [(e[1], e[2]) for e in rec.events] == [("quality_gate", 1), ("ba", 0)]


async def test_a_node_that_raises_records_an_error_and_reraises():
    rec = _ListRecorder()

    async def crash(_state):
        raise RuntimeError("kaboom")

    with pytest.raises(RuntimeError):
        await recorded("merge", crash, rec)(_state(refinement_attempts=1))
    assert rec.events == [("r1", "merge", 0, "error", "RuntimeError: kaboom")]


def test_summary_gives_back_its_connection_reference(turso_dir):
    import os

    from pydantic_agents.core.adapters import turso_db

    TursoStageEventRecorder("proj").record("r1", "ba", 0, "ok", 1)  # holds one reference (never closed)
    key = os.path.realpath(turso_db.state_db_path("proj"))
    before = turso_db._refcounts[key]
    for _ in range(3):
        assert stage_event_summary("proj", "r1")
    assert turso_db._refcounts[key] == before


async def test_recorded_records_the_attempt_before_the_node_ran():
    rec = _ListRecorder()

    async def node(state):
        return {"artifacts": [], "refinement_attempts": state.refinement_attempts + 1}

    delta = await recorded("implementation", node, rec)(_state(refinement_attempts=2))
    assert delta["refinement_attempts"] == 3
    assert rec.events == [("r1", "implementation", 2, "ok", "0 artifacts")]


async def test_a_turso_langgraph_run_records_every_stage(tmp_path, monkeypatch):
    from pydantic_agents.core.pipeline.factory import build_pipeline

    monkeypatch.setattr(settings, "checkpoint_dir", tmp_path / "ckpts")
    monkeypatch.setattr(settings, "state_backend", "turso")
    monkeypatch.chdir(tmp_path)
    story = UserStory(id="US-1", title="Health", gherkin="Given /healthz")
    qg_results = iter([False, True])

    async def fake_ba(_self, state, _cfg):
        return state.model_copy(update={"user_stories": [story]})

    async def fake_adv(_self, state, _cfg):
        return state.model_copy(update={"cto_approved": True})

    async def fake_impl(_self, state, _cfg):
        return state.model_copy(update={"artifacts": [Artifact(agent_name="backend", files={"main.go": "x"})]})

    async def fake_qg(_self, state, _cfg):
        ok = next(qg_results)
        return state.model_copy(update={"approved": ok, "feedback": "" if ok else "simplify"})

    async def fake_merge(_self, state, _cfg):
        return state.model_copy(update={"stage": "merge", "approved": True})

    with (
        patch("pydantic_agents.core.stages.ba_stage.BAStage.run", fake_ba),
        patch("pydantic_agents.core.stages.advisory_stage.AdvisoryStage.run", fake_adv),
        patch("pydantic_agents.core.stages.implementation_stage.ImplementationStage.run", fake_impl),
        patch("pydantic_agents.core.stages.quality_gate_stage.QualityGateStage.run", fake_qg),
        patch("pydantic_agents.core.stages.merge_stage.MergeStage.run", fake_merge),
    ):
        cfg = PipelineConfig(
            project="evproj",
            blueprint="langgraph_full",
            framework="langgraph",
            requirement="Add GET /healthz",
            run_id="pipe_aabbccddeeff",
        )
        result = await build_pipeline(cfg).execute()

    assert result.approved is True
    events = TursoStageEventRecorder("evproj").list_events("pipe_aabbccddeeff")
    assert [(e.stage, e.attempt, e.verdict) for e in events] == [
        ("ba", 0, "ok"),
        ("advisory", 0, "approved"),
        ("implementation", 0, "ok"),
        ("quality_gate", 0, "failed"),
        ("implementation", 1, "ok"),
        ("quality_gate", 1, "passed"),
        ("merge", 1, "passed"),
    ]
    assert events[3].detail == "simplify"


@pytest.fixture
def turso_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "checkpoint_dir", tmp_path)
    monkeypatch.setattr(settings, "state_backend", "turso")
    return tmp_path


def test_summary_is_empty_without_turso_a_db_or_events(turso_dir, monkeypatch):
    assert stage_event_summary("proj", "r1") == ""  # no state.db yet
    assert not (turso_dir / "proj").exists()  # and none was created
    TursoStageEventRecorder("proj").record("other", "ba", 0, "ok", 5)
    assert stage_event_summary("proj", "r1") == ""  # no events for this run
    assert stage_event_summary("", "r1") == ""
    assert stage_event_summary("../outside", "r1") == ""  # never resolves outside CHECKPOINT_DIR
    monkeypatch.setattr(settings, "state_backend", "disk")
    assert stage_event_summary("proj", "other") == ""


def test_summary_lists_the_latest_events(turso_dir):
    rec = TursoStageEventRecorder("proj")
    rec.record("r1", "ba", 0, "ok", 1500, "2 stories")
    for attempt in range(3):
        rec.record("r1", "quality_gate", attempt, "failed", 10, "x" * 300)
    text = stage_event_summary("proj", "r1", limit=2)
    assert text.startswith("Stages (last 2 of 4):")
    assert "- quality_gate #2: failed (0.0s) — " + "x" * 160 + "\n" in text
    assert "ba #0" not in text
    assert stage_event_summary("proj", "r1").startswith("Stages:\n- ba #0: ok (1.5s) — 2 stories\n")


def test_summary_swallows_read_errors(turso_dir, monkeypatch):
    TursoStageEventRecorder("proj").record("r1", "ba", 0, "ok", 1)

    def boom(self, run_id):
        raise RuntimeError("db gone")

    monkeypatch.setattr(TursoStageEventRecorder, "list_events", boom)
    assert stage_event_summary("proj", "r1") == ""


async def test_check_pipeline_status_appends_stage_events(turso_dir, monkeypatch):
    from pydantic_agents import mcp_server
    from pydantic_agents.core import pipeline_jobs

    TursoStageEventRecorder("proj").record("r1", "advisory", 0, "rejected", 20)

    async def fake_get_run(run_id):
        return {"status": "failed", "project": "proj", "error": "CTO gate"}

    monkeypatch.setattr(pipeline_jobs, "get_run", fake_get_run)
    text = await mcp_server.check_pipeline_status("r1")
    assert "Status: failed" in text
    assert text.endswith("Stages:\n- advisory #0: rejected (0.0s)\n")
