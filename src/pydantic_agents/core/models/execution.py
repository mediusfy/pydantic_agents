"""Source-free execution advice. The client owns the actual exit codes and verdict."""

from typing import Annotated, Literal, Self, get_args

from pydantic import Field, StringConstraints, model_validator

from pydantic_agents.core.models.verification import ClosedMessage

MANAGER_TASK = "Order the approved checks and explain any missing or failing evidence."
CheckID = Literal["go_test", "go_race"]
CHECK_IDS = frozenset(get_args(CheckID))
CheckList = Annotated[list[CheckID], Field(min_length=1, max_length=len(CHECK_IDS))]
State = Literal["passed", "failed", "cancelled", "unknown"]


class VerificationRun(ClosedMessage):
    stage: Literal["plan", "assess"]
    approved: CheckList
    results: dict[CheckID, State]

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if len(set(self.approved)) != len(self.approved) or "go_test" not in self.approved:
            raise ValueError("Expected distinct approved checks including go_test")
        if self.stage == "plan" and self.results:
            raise ValueError("Planning precedes results")
        if self.results.keys() - set(self.approved):
            raise ValueError("Unexpected result")
        return self

    def verdict(self) -> Literal["planned", "failed", "incomplete", "passed"]:
        if self.stage == "plan":
            return "planned"
        if "failed" in self.results.values():
            return "failed"
        if any(self.results.get(check) != "passed" for check in self.approved):
            return "incomplete"
        return "passed"


class ExecutionAdvice(ClosedMessage):
    order: CheckList
    explanation: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]

    def validate_for(self, run: VerificationRun) -> None:
        if len(self.order) != len(run.approved) or set(self.order) != set(run.approved):
            raise ValueError("Manager changed the approved task set")
        if self.order[0] != "go_test":
            raise ValueError("Baseline must precede the race check")
