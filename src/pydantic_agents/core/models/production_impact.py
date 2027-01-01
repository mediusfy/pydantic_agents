from typing import Literal

from pydantic import BaseModel, Field


class ProductionEvidence(BaseModel):
    source: str = Field(description="Signal source, such as PR review, deployment, incident, or metric store")
    source_id: str = Field(description="Stable identifier from the source system; use 'unknown' if absent")
    url: str = Field(default="", description="Link to the source record when supplied")
    observed_at: str = Field(default="", description="Source timestamp in ISO 8601 format when supplied")
    detail: str = Field(description="Short, factual excerpt or metric observation")


class PullRequestImpact(BaseModel):
    repository: str = Field(description="Repository identity exactly as provided")
    pull_request: str = Field(description="PR number or URL exactly as provided")
    head_sha: str = Field(default="", description="Commit SHA exactly as provided")
    assessment: Literal["improved", "worsened", "mixed", "no_observed_change", "insufficient_data"]
    confidence: Literal["low", "medium", "high"]
    rationale: str = Field(description="Explain the observed relationship and its limits")
    evidence: list[ProductionEvidence] = Field(default_factory=list)
    missing_signals: list[str] = Field(default_factory=list)


class ProductionImpactReport(BaseModel):
    schema_version: Literal[1] = 1
    window: str = Field(description="Observation window used, with timezone")
    pull_requests: list[PullRequestImpact] = Field(default_factory=list)
    alert_noise_recommendations: list[str] = Field(
        default_factory=list,
        description="Suggestions only; never claim an alert was muted, suppressed, or changed",
    )
    limitations: list[str] = Field(default_factory=list)
