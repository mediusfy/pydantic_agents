"""Closed, source-free contracts for the Devbox verification pilot."""

import json
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StringConstraints, model_validator

RECOMMENDATION_TASK = "Which optional check do these observations justify, and why?"
Observation = Literal["present", "absent", "unknown"]


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate fields")
    return result


class ClosedMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    @classmethod
    def parse_payload(cls, raw: str) -> Self:
        if len(raw) > 2048:
            raise ValueError("Oversized message")
        try:
            return cls.model_validate(json.loads(raw, object_pairs_hook=_unique_fields))
        except (ValueError, RecursionError) as error:
            raise ValueError("Invalid verification message") from error


class GoObservations(ClosedMessage):
    schema_version: Annotated[StrictInt, Field(ge=1, le=1)]
    language: Literal["go"]
    mandatory_task_ids: list[Literal["go_test"]] = Field(min_length=1, max_length=1)
    optional_task_ids: list[Literal["go_race"]] = Field(min_length=1, max_length=1)
    go_concurrency: Observation
    touches_shared_state: Observation
    write_synchronization: Literal["observed", "not_observed", "not_applicable", "unknown"]

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.write_synchronization == "not_applicable" and self.touches_shared_state != "absent":
            raise ValueError("Only absent shared writes can be marked not applicable")
        if self.write_synchronization in ("observed", "not_observed") and self.touches_shared_state != "present":
            raise ValueError("Evidence of protection requires a shared write")
        return self


class CheckRecommendation(ClosedMessage):
    decision: Literal["add", "baseline", "insufficient_evidence"]
    extra_task_ids: list[Literal["go_race"]] = Field(max_length=1)
    rationale: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if (self.decision == "add") != bool(self.extra_task_ids):
            raise ValueError("Only add must supply an optional check")
        return self
