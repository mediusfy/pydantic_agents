"""Closed observations and recommendations, including duplicate JSON keys."""

import json

import pytest

from pydantic_agents.core.models.verification import CheckRecommendation, GoObservations

SIGNALS = {
    "schema_version": 1,
    "language": "go",
    "mandatory_task_ids": ["go_test"],
    "optional_task_ids": ["go_race"],
    "go_concurrency": "present",
    "touches_shared_state": "present",
    "write_synchronization": "not_observed",
}


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": True},
        {"schema_version": 1.0},
        {"schema_version": "1"},
        {"schema_version": 2},
        {"language": "Go"},
        {"source": "private"},
        {"go_concurrency": None},
        {"touches_shared_state": "yes"},
        {"optional_task_ids": ["go_race", "go_race"]},
        {"mandatory_task_ids": []},
        {"write_synchronization": "not_applicable"},
        {"touches_shared_state": "absent"},
    ],
)
def test_observations_reject_untrusted_fields(change):
    with pytest.raises(ValueError, match="Invalid verification message"):
        GoObservations.parse_payload(json.dumps(SIGNALS | change))


@pytest.mark.parametrize("raw", ["{", "x" * 2049, "[" * 1001, '{"language":"go",' + json.dumps(SIGNALS)[1:]])
def test_invalid_json(raw):
    with pytest.raises(ValueError):
        GoObservations.parse_payload(raw)


@pytest.mark.parametrize(
    "decision,tasks,reason",
    [
        ("add", [], "missing"),
        ("add", ["go_race", "go_race"], "duplicate"),
        ("baseline", ["go_race"], "extra"),
        ("insufficient_evidence", ["go_race"], "extra"),
        ("add", ["sh"], "command"),
        ("add", ["go_race"], "  "),
        ("baseline", [], "a" * 301),
    ],
)
def test_invalid_recommendation(decision, tasks, reason):
    with pytest.raises(ValueError):
        CheckRecommendation.parse_payload(
            json.dumps({"decision": decision, "extra_task_ids": tasks, "rationale": reason})
        )
