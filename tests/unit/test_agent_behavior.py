"""Tests of the structure and hallucination checks in tests/evaluation/ against hand-written agent outputs.

They check the evaluators, not the agents: tests/unit/test_agent_contracts.py runs every agent offline, and the
promptfoo evals (promptfooconfig.yaml) judge what a real model produces.
"""

from pydantic_agents.core.models.core import (
    Artifact,
    UserStory,
)
from tests.evaluation.decision_evaluator import validate_artifact_structure, validate_story_structure


class TestBAAgentOutputs:
    def test_ba_stories_follow_structure(self):
        stories = [
            UserStory(
                id="BC-01", title="Create Order", gherkin="Given items in cart\nWhen order placed\nThen order created"
            ),
            UserStory(
                id="BC-02", title="Cancel Order", gherkin="Given existing order\nWhen cancelled\nThen order cancelled"
            ),
        ]
        result = validate_story_structure(stories)
        assert result["valid"]
        assert len(result["errors"]) == 0

    def test_ba_gherkin_must_have_given_when_then(self):
        invalid_story = UserStory(id="US-001", title="Test", gherkin="As a user I want payments")
        result = validate_story_structure([invalid_story])
        assert not result["valid"]


class TestBackendAgentOutputs:
    def test_backend_produces_artifacts_with_files(self):
        artifact = Artifact(
            agent_name="backend",
            files={"cmd/server/main.go": "package main\nfunc main() {}", "go.mod": "module paymentsvc"},
            metadata={"user_story_id": "US-001"},
        )
        result = validate_artifact_structure([artifact])
        assert result["valid"]
        assert len(artifact.files) >= 2

    def test_backend_empty_file_rejected(self):
        artifact = Artifact(
            agent_name="backend",
            files={"empty.go": ""},
            metadata={"user_story_id": "US-001"},
        )
        result = validate_artifact_structure([artifact])
        assert not result["valid"]

    def test_backend_self_validates(self):
        artifact = Artifact(
            agent_name="backend",
            files={
                "cmd/server/main.go": 'package main\n\nimport "fmt"\n\nfunc main() { fmt.Println("hello") }\n',
                "go.mod": "module test\n\ngo 1.21\n",
            },
            metadata={"user_story_id": "US-001", "language": "go"},
        )
        result = validate_artifact_structure([artifact])
        assert result["valid"]


class TestHallucinationInAgentOutputs:
    def test_backend_output_should_not_hallucinate_unsupported_arch(self):
        from tests.evaluation.hallucination_detector import detect_hallucination

        context = "Use Go with hexagonal architecture. Store data in PostgreSQL."
        output = "Generated Go service using hexagonal architecture with PostgreSQL repository."
        report = detect_hallucination(output, context)
        assert report.passed
        assert report.score >= 0.85

    def test_ba_output_should_stay_factual(self):
        from tests.evaluation.hallucination_detector import detect_hallucination

        context = "Requirements: Build payment service for e-commerce platform"
        output = (
            "User Story BC-01: Process Payment - Given a valid"
            " payment request, When the system processes it,"
            " Then emits PaymentSucceeded"
        )
        report = detect_hallucination(output, context)
        assert report.passed
