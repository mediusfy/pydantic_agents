"""Tests for blueprint-scoped execution in ImplementationStage and QualityGateStage."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from pydantic_agents.core.models.core import Artifact, PipelineState, UserStory
from pydantic_agents.core.pipeline.config import PipelineConfig
from pydantic_agents.core.stages.implementation_stage import ImplementationStage
from pydantic_agents.core.stages.quality_gate_stage import QualityGateStage
from pydantic_agents.core.verifier import VerificationReport


@pytest.mark.asyncio
async def test_docs_update_runs_only_docs_agent_and_skips_test_phase(monkeypatch):
    stage = ImplementationStage()
    called: list[str] = []

    async def fake_run_tagged(run, agent_name, prompt, story_id=None, deps=None):
        called.append(agent_name)
        return Artifact(agent_name=agent_name, files={"README.md": "# Docs"})

    monkeypatch.setattr(stage, "_run_tagged", fake_run_tagged)
    test_phase = AsyncMock()
    monkeypatch.setattr(stage, "_run_test_phase", test_phase)
    monkeypatch.setattr(stage, "_new_run", lambda s, c: MagicMock(state=s, config=c, is_retry=False))

    state = PipelineState(
        run_id="r1",
        stage="init",
        requirement="Update API docs",
        user_stories=[UserStory(id="US-001", title="Docs", gherkin="Update API docs")],
    )
    out = await stage.run(state, PipelineConfig(blueprint="docs_update", requirement="Update API docs"))

    assert called == ["docs"]
    test_phase.assert_not_awaited()
    assert len(out.artifacts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("blueprint", ["quick_backend", "langgraph_quick"])
async def test_quick_backend_blueprints_run_only_backend_generation(monkeypatch, blueprint):
    stage = ImplementationStage()
    called: list[str] = []

    async def fake_backend(run, us, idx):
        called.append("backend")
        return Artifact(agent_name="backend", files={"main.go": "package main\n"})

    async def fake_tagged(run, agent_name, prompt, story_id=None, deps=None):
        called.append(agent_name)
        return Artifact(agent_name=agent_name, files={"f.txt": "x"})

    monkeypatch.setattr(stage, "_run_backend", fake_backend)
    monkeypatch.setattr(stage, "_run_tagged", fake_tagged)
    monkeypatch.setattr(
        stage,
        "_run_test_phase",
        AsyncMock(return_value=([Artifact(agent_name="backend", files={"main.go": "package main\n"})], [])),
    )
    monkeypatch.setattr(stage, "_new_run", lambda s, c: MagicMock(state=s, config=c, is_retry=False))

    state = PipelineState(
        run_id="r1",
        stage="init",
        requirement="Add /health",
        user_stories=[UserStory(id="US-001", title="Health", gherkin="Add /health")],
    )
    await stage.run(state, PipelineConfig(blueprint=blueprint, requirement="Add /health"))

    assert called == ["backend"]


@pytest.mark.asyncio
async def test_security_review_blueprint_audits_requirement_without_artifacts(monkeypatch):
    stage = QualityGateStage()
    sec_mock = AsyncMock(return_value=None)
    monkeypatch.setattr(stage, "_security", sec_mock)

    state = PipelineState(run_id="r1", stage="init", requirement="Audit auth flow for SSRF")
    out = await stage.run(state, PipelineConfig(blueprint="security_review", requirement="Audit auth flow for SSRF"))

    assert out.approved is True
    sec_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_security_review_blueprint_rejects_when_findings_returned(monkeypatch):
    stage = QualityGateStage()
    monkeypatch.setattr(stage, "_security", AsyncMock(return_value=["Hardcoded token found"]))

    state = PipelineState(run_id="r1", stage="init", requirement="Audit auth flow for SSRF")
    out = await stage.run(state, PipelineConfig(blueprint="security_review", requirement="Audit auth flow for SSRF"))

    assert out.approved is False
    assert out.failure_report is not None
    assert out.failure_report.source == "security_audit"
    assert "Hardcoded token found" in out.failure_report.trace


@pytest.mark.asyncio
async def test_security_review_blueprint_with_artifacts_runs_only_security(monkeypatch):
    stage = QualityGateStage()
    sre_mock = AsyncMock()
    sec_mock = AsyncMock(return_value=None)
    qg_mock = AsyncMock(return_value=None)
    rev_mock = AsyncMock(return_value=None)

    monkeypatch.setattr(stage, "_run_sre", sre_mock)
    monkeypatch.setattr(stage, "_security", sec_mock)
    monkeypatch.setattr(stage, "_quality", qg_mock)
    monkeypatch.setattr(stage, "_review", rev_mock)
    monkeypatch.setattr(
        "pydantic_agents.core.stages.quality_gate_stage.CodeValidator.run_all_async",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        "pydantic_agents.core.stages.quality_gate_stage.verify_artifacts",
        AsyncMock(return_value=VerificationReport(skipped=True)),
    )

    state = PipelineState(
        run_id="r1",
        stage="implementation",
        requirement="Audit service",
        artifacts=[Artifact(agent_name="backend", files={"main.go": "package main\n"})],
    )
    out = await stage.run(state, PipelineConfig(blueprint="security_review", requirement="Audit service"))

    assert out.approved is True
    sre_mock.assert_not_awaited()
    sec_mock.assert_awaited_once()
    qg_mock.assert_not_awaited()
    rev_mock.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("blueprint", ["docs_update", "quick_backend"])
async def test_docs_and_quick_backend_quality_gate_skip_sre_and_run_all_gates(monkeypatch, blueprint):
    stage = QualityGateStage()
    sre_mock = AsyncMock()
    sec_mock = AsyncMock(return_value=None)
    qg_mock = AsyncMock(return_value=None)
    rev_mock = AsyncMock(return_value=None)

    monkeypatch.setattr(stage, "_run_sre", sre_mock)
    monkeypatch.setattr(stage, "_security", sec_mock)
    monkeypatch.setattr(stage, "_quality", qg_mock)
    monkeypatch.setattr(stage, "_review", rev_mock)
    monkeypatch.setattr(
        "pydantic_agents.core.stages.quality_gate_stage.CodeValidator.run_all_async",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        "pydantic_agents.core.stages.quality_gate_stage.verify_artifacts",
        AsyncMock(return_value=VerificationReport(skipped=True)),
    )

    state = PipelineState(
        run_id="r1",
        stage="implementation",
        requirement="Update",
        artifacts=[Artifact(agent_name="docs", files={"README.md": "# Docs"})],
    )
    out = await stage.run(state, PipelineConfig(blueprint=blueprint, requirement="Update"))

    assert out.approved is True
    sre_mock.assert_not_awaited()
    sec_mock.assert_awaited_once()
    qg_mock.assert_awaited_once()
    rev_mock.assert_awaited_once()
