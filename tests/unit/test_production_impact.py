"""Offline unit tests for the production_impact prototype using synthetic data (PR 14)."""

from __future__ import annotations

import pytest
from pydantic_ai.models.test import TestModel

from pydantic_agents.agents.production_impact import production_impact_agent
from pydantic_agents.core.models.production_impact import ProductionImpactReport


def test_production_impact_agent_has_no_function_or_mcp_tools():
    assert production_impact_agent._function_toolset.tools == {}
    assert production_impact_agent._user_toolsets == []


@pytest.mark.asyncio
async def test_production_impact_report_validates_synthetic_data_offline():
    synthetic_payload = {
        "schema_version": 1,
        "window": "2026-12-18T10:00:00Z..2026-12-18T11:00:00Z",
        "pull_requests": [
            {
                "repository": "mediusfy/api",
                "pull_request": "#167",
                "head_sha": "abc1234",
                "assessment": "insufficient_data",
                "confidence": "low",
                "rationale": "Exact SHA matched deployment dep-1; no comparable baseline metrics.",
                "evidence": [
                    {
                        "source": "deployment",
                        "source_id": "dep-1",
                        "observed_at": "2026-12-18T10:15:00Z",
                        "detail": "Deployed abc1234 to prod",
                    }
                ],
                "missing_signals": ["before_window_error_rate"],
            }
        ],
        "alert_noise_recommendations": ["Advisory only: review threshold for transient 502s."],
        "limitations": ["Temporal association does not establish causation."],
    }
    model = TestModel(custom_output_args=synthetic_payload)
    with production_impact_agent.override(model=model):
        res = await production_impact_agent.run("Evaluate synthetic deployment data.")
    report = res.output
    assert isinstance(report, ProductionImpactReport)
    assert report.pull_requests[0].assessment == "insufficient_data"
    assert report.pull_requests[0].confidence == "low"
