from typing import Literal

from pydantic_ai import Agent

from pydantic_agents.core.models.core import TestRunReport
from pydantic_agents.core.models.factory import create_model
from pydantic_agents.core.settings import settings

FixtureID = Literal["sum_ok", "sum_regression"]
_FIXTURE_EXPRESSIONS: dict[FixtureID, str] = {"sum_ok": "a + b", "sum_regression": "a - b"}

qa_executor_prompt = """You are a QA Executor Agent. You run test suites that test_gen produced (Go table tests, \
Playwright specs) against the target codebase and report results — you do not write or modify tests yourself.

Execution Protocol:
- For a built-in Devbox fixture ID, use only run_verification_fixture. Report unavailable as unexecuted.
- Run every other test suite handed to you with `execute_test_suite`; do not skip or sample.
- Report results per acceptance-criterion id, matching the ids the Business Analyst assigned.
- Call out zero-failure status explicitly; a single failing test means the suite fails, with no partial credit.
- Report the coverage percentage achieved and list ids you could not execute in `unexecuted_criterion_ids`, with the \
reason in `feedback`. `all_passed` is derived from your results, so do not argue for it.
- Do NOT fix failing tests or edit source files — your role is strictly to execute the test suite and report the results.
"""

qa_executor_agent = Agent(
    create_model(settings.resolve_model(settings.qa_executor_model)),
    system_prompt=qa_executor_prompt,
    output_type=TestRunReport,
    defer_model_check=True,
    retries=settings.agent_retries,
)


@qa_executor_agent.tool_plain
async def run_verification_fixture(fixture_id: FixtureID) -> str:
    """Run a built-in synthetic Go fixture by ID. Return its bounded verdict without logs."""
    from pydantic_agents.core.tools.test_tools import run_test_suite

    expression = _FIXTURE_EXPRESSIONS[fixture_id]
    result = await run_test_suite(
        {"sum.go": f"package fixture\nfunc Sum(a, b int) int {{ return {expression} }}\n"},
        {
            "sum_test.go": 'package fixture\nimport "testing"\n'
            'func TestSum(t *testing.T) { if Sum(2, 3) != 5 { t.Fatal("wrong sum") } }\n'
        },
    )
    if result.error:
        return "unavailable"
    if result.passed and "--- PASS: TestSum " in result.output:
        return "passed"
    if not result.passed and "--- FAIL: TestSum " in result.output:
        return "failed"
    return "unavailable"
