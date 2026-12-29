from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pydantic_ai.models
import pytest

from pydantic_agents.core.models.core import (
    AgentAdvice,
    Artifact,
    EventTrigger,
    PipelineState,
    QualityGateResult,
    ReviewResult,
    RiskLevel,
    SecurityReport,
    UserStory,
)


@pytest.fixture
def sample_user_story() -> UserStory:
    return UserStory(
        id="US-001",
        title="Process Payment",
        gherkin="Given a valid payment request\nWhen the system processes it\nThen it emits PaymentSucceeded",
        event_triggers=[
            EventTrigger(id="evt-1", name="PaymentSucceeded", description="Payment processed successfully"),
        ],
    )


@pytest.fixture
def sample_user_stories(sample_user_story) -> list[UserStory]:
    return [sample_user_story]


@pytest.fixture
def sample_artifact() -> Artifact:
    return Artifact(
        agent_name="backend",
        files={"cmd/server/main.go": "package main\nfunc main() {}\n"},
        metadata={"user_story_id": "US-001", "language": "go", "service_name": "payment", "framework": "net/http"},
    )


@pytest.fixture
def sample_artifacts(sample_artifact) -> list[Artifact]:
    return [sample_artifact]


@pytest.fixture
def sample_pipeline_state() -> PipelineState:
    return PipelineState(
        run_id="test-run-001",
        stage="init",
        attempt=1,
    )


@pytest.fixture
def sample_review_result_approved() -> ReviewResult:
    return ReviewResult(
        approved=True,
        feedback=[],
        security_score=85,
        risk_level=RiskLevel.LOW,
    )


@pytest.fixture
def sample_review_result_rejected() -> ReviewResult:
    return ReviewResult(
        approved=False,
        feedback=["Missing error handling", "No health check endpoint"],
        security_score=45,
        risk_level=RiskLevel.HIGH,
    )


@pytest.fixture
def sample_quality_gate_passed() -> QualityGateResult:
    return QualityGateResult(
        passed=True,
        complexity_score=25,
        feedback=[],
    )


@pytest.fixture
def sample_quality_gate_failed() -> QualityGateResult:
    return QualityGateResult(
        passed=False,
        complexity_score=75,
        feedback=["Over-engineered: unnecessary abstraction layer"],
    )


@pytest.fixture
def sample_security_report_passed() -> SecurityReport:
    return SecurityReport(
        passed=True,
        score=90,
        feedback=[],
    )


@pytest.fixture
def sample_agent_advice() -> AgentAdvice:
    return AgentAdvice(
        bottlenecks_identified=["Single point of failure in event bus"],
        recommendations=["Use NATS with JetStream for persistence"],
        approved_to_proceed=True,
    )


@pytest.fixture
def mock_agent():
    """Returns a configured MagicMock that mimics a pydantic_ai Agent."""
    agent = MagicMock()
    agent.run = AsyncMock()
    return agent


@pytest.fixture
def mock_agent_result(mock_agent, sample_artifact):
    """Configures mock_agent.run to return sample_artifact."""
    mock_result = MagicMock()
    mock_result.output = sample_artifact
    mock_agent.run.return_value = mock_result
    return mock_agent


@pytest.fixture
def temp_output_dir(tmp_path) -> Path:
    output_dir = tmp_path / "generated-app"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


@pytest.fixture
def temp_checkpoint_dir(tmp_path, monkeypatch) -> Path:
    ckpt_dir = tmp_path / ".claw-checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("pydantic_agents.core.checkpoint.settings.checkpoint_dir", ckpt_dir)
    return ckpt_dir


@pytest.fixture
def temp_telemetry_file(tmp_path) -> str:
    telemetry_file = tmp_path / "telemetry.jsonl"
    return str(telemetry_file)


@pytest.fixture(autouse=True)
def _isolate_traces_and_block_live_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent accidental paid LLM calls in tests and redirect singleton JSONL logs away from the repo root."""
    from pydantic_agents.core.session_recorder import recorder
    from pydantic_agents.core.telemetry import telemetry

    monkeypatch.setattr(pydantic_ai.models, "ALLOW_MODEL_REQUESTS", False)
    monkeypatch.setattr(telemetry, "log_file", str(tmp_path / "telemetry.jsonl"))
    monkeypatch.setattr(recorder, "filepath", str(tmp_path / "session_trace.jsonl"))


@pytest.fixture(autouse=True)
def _stub_local_embeddings_and_reset_vector_db(monkeypatch):
    """Avoid downloading HuggingFace weights or connecting to localhost:5432 during tests.

    Tests that exercise ``_get_embeddings`` or ``_get_pool`` directly override these attributes themselves.
    """
    from pydantic_agents.core import vector_db

    fake_encoder = MagicMock()
    fake_encoder.encode.return_value = [0.1, 0.2, 0.3]
    monkeypatch.setattr(vector_db, "_embeddings", fake_encoder)
    monkeypatch.setattr(vector_db, "_test_pool_override", None)
    monkeypatch.setattr(vector_db, "_initialized_tables", set())
    monkeypatch.setattr(vector_db, "_query_embeddings", vector_db.OrderedDict())
    yield
    vector_db._set_test_pool(None)


@pytest.fixture
def frontend_toolchain(tmp_path, monkeypatch) -> Path:
    """A node_modules with every package the frontend validator looks for, so it runs its (mocked) checks."""
    from pydantic_agents.core.tools.frontend_tools import FRONTEND_PACKAGES

    root = tmp_path / "node_modules"
    for pkg in FRONTEND_PACKAGES:
        (root / pkg).mkdir(parents=True)
        (root / pkg / "package.json").write_text("{}")
    monkeypatch.setenv("FRONTEND_NODE_MODULES", str(root))
    return root
