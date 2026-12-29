"""AP-109: a timeout is not a rejection, a consumed decision survives a crash, an override is on the record."""

import json

import pytest

from pydantic_agents.core import cto_gate
from pydantic_agents.core.cto_gate import write_approval
from pydantic_agents.core.models.core import PipelineState
from pydantic_agents.core.settings import settings

RUN = "pipe_abcdefabcdef"


@pytest.fixture(autouse=True)
def _out(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "output_dir", tmp_path)
    monkeypatch.delenv("ORCHESTRATION_CTO_OVERRIDE", raising=False)


def _state(**kw) -> PipelineState:
    return PipelineState(run_id=RUN, stage="advisory", cto_approved=False, **kw)


async def test_a_timeout_is_not_a_rejection():
    state = _state()
    assert await cto_gate.apply(state, project="svc", timeout_seconds=0.01) is False
    assert state.advisory_results["cto_gate"] == "timed_out"
    assert "timed out" in cto_gate.blocked_reason(state)
    assert cto_gate.recorded_decision("svc", RUN) is None  # nothing decided, so a resume asks again


async def test_poll_returns_none_on_timeout(tmp_path):
    assert await cto_gate._poll_for_file_approval(tmp_path / ".cto_approved", 0.01, 0.03) is None


async def test_a_rejection_is_reported_as_one():
    write_approval("svc", False, run_id=RUN)
    state = _state()
    assert await cto_gate.apply(state, project="svc", timeout_seconds=0.01) is False
    assert state.advisory_results["cto_gate"] == "human_rejected"
    assert cto_gate.blocked_reason(state) == "The CTO gate did not approve the run."


@pytest.mark.parametrize("run_scoped", [True, False])
async def test_a_consumed_approval_survives_a_crash_and_is_not_asked_again(run_scoped):
    marker = write_approval("svc", True, run_id=RUN if run_scoped else "")
    first = _state()
    assert await cto_gate.apply(first, project="svc", timeout_seconds=0.01) is True
    assert not marker.exists()  # consumed: it answers this gate only
    assert cto_gate.recorded_decision("svc", RUN) is True

    # The process dies before the advisory stage is checkpointed; the resumed run re-runs advisory and the gate.
    resumed = _state()
    assert await cto_gate.apply(resumed, project="svc", timeout_seconds=0.01) is True
    assert resumed.advisory_results["cto_gate"] == "human_approved"


async def test_the_decision_is_recorded_before_the_marker_is_deleted(monkeypatch):
    marker = write_approval("svc", True, run_id=RUN)
    seen = []
    real_record = cto_gate._record_decision

    def record(project, run_id, approved):
        seen.append(marker.exists())  # the marker is still there while the record is written
        real_record(project, run_id, approved)

    monkeypatch.setattr(cto_gate, "_record_decision", record)
    assert await cto_gate.apply(_state(), project="svc", timeout_seconds=0.01) is True
    assert seen == [True]


async def test_a_new_marker_wins_over_a_recorded_decision():
    write_approval("svc", False, run_id=RUN)
    assert await cto_gate.apply(_state(), project="svc", timeout_seconds=0.01) is False
    write_approval("svc", True, run_id=RUN)
    state = _state()
    assert await cto_gate.apply(state, project="svc", timeout_seconds=0.01) is True
    assert cto_gate.recorded_decision("svc", RUN) is True


async def test_two_runs_of_one_project_need_two_markers():
    other = "pipe_111111111111"
    write_approval("svc", True, run_id=RUN)
    assert await cto_gate.apply(_state(), project="svc", timeout_seconds=0.01) is True
    state_b = PipelineState(run_id=other, stage="advisory", cto_approved=False)
    assert await cto_gate.apply(state_b, project="svc", timeout_seconds=0.01) is False
    assert state_b.advisory_results["cto_gate"] == "timed_out"


async def test_the_env_override_is_recorded(monkeypatch):
    monkeypatch.setenv("ORCHESTRATION_CTO_OVERRIDE", "true")
    state = _state()
    assert await cto_gate.apply(state, project="svc") is True
    assert state.advisory_results["cto_gate"] == "env_override"


async def test_a_cto_agent_approval_is_recorded():
    state = PipelineState(run_id=RUN, stage="advisory", cto_approved=True)
    assert await cto_gate.apply(state, project="svc") is True
    assert state.advisory_results["cto_gate"] == "cto_agent_approved"


def test_recorded_decision_rejects_a_bad_run_id():
    from pydantic_agents.core.exceptions import PathTraversalError

    with pytest.raises(PathTraversalError):
        cto_gate.recorded_decision("svc", "../x")
    assert cto_gate.recorded_decision("svc", "") is None


def test_a_symlinked_decision_record_outside_output_dir_is_refused(tmp_path):
    from pydantic_agents.core.exceptions import PathTraversalError

    outside = tmp_path.parent / f"{tmp_path.name}-outside.json"
    outside.write_text(json.dumps({"approved": True, "run_id": RUN}))
    (tmp_path / "svc").mkdir()
    (tmp_path / "svc" / f".cto_decision.{RUN}").symlink_to(outside)
    with pytest.raises(PathTraversalError):
        cto_gate.recorded_decision("svc", RUN)
