# Testing and evals

## Unit and integration tests (free, no real LLM calls)

- `make test` runs `pytest tests -q -n auto` (pytest-xdist, one worker per CPU; `PYTEST_PARALLEL=` runs it serially); `make test-unit` and `make test-integration` run one directory. Because a worker may run any test first, every test must pass on its own: set up the registry or settings it needs instead of relying on an earlier test. CI's `test` job runs `pytest tests -q -n auto` on Python 3.11 and 3.12 with `uv run --frozen --extra dev --extra vector`: every Python job installs from the committed `uv.lock` (never re-resolving), so CI runs the versions `make` runs. Third-party actions are pinned to a commit SHA; update the SHA and its `# vX.Y.Z` comment together.
- `tests/unit/` holds one file per module or feature (`test_<module>.py`, plus `agy_bridge/`). `tests/integration/` runs the pipeline end to end with mocked agent providers (`AsyncMock`), not a live model. `tests/evaluation/` holds shared fixtures and evaluators (`fixtures.py`, `decision_evaluator.py`, `hallucination_detector.py`) used by both.
- `pytest` runs with `asyncio_mode = "auto"`, so async tests need no marker. Markers `unit` and `integration` exist; only a few tests use them.
- `core/models/factory.py` returns a `LazyModel` wrapper for provider-prefixed model specs, so importing agents does not require an API key; use `Agent.override(model=TestModel())` or mock `agent.run` in tests. Tests must not rely on reaching a real proxy, provider, Postgres or the network; mock them.
- `tests/unit/test_limits_under_load.py` checks the concurrency cap, retry budget, timeouts and cancellation with many concurrent callers and a fake model (about a second, no network). Extend it when `core/limits.py` or `PydanticAIAgentProvider.run_agent` changes.
- `tests/unit/test_check_changelog.py` covers `scripts/check_changelog.py`, and `tests/unit/test_ai_context.py` covers `.github/scripts/ai_context.py` (loaded by path with `importlib`).

## Smoke

- `make smoke` imports `pydantic_agents.mcp_server` and counts its tools. CI's `smoke` job runs the same with only the base install, so an import of an optional extra at module level fails it.
- CI's `image-smoke` job builds the linux/arm64 image without pushing, gates its size, and checks inside it that torch is the CPU build, the MCP server lists tools, and Go, Node and ripgrep are present.

## Evals (cost tokens)

- `make eval` runs promptfoo against `promptfooconfig.yaml`. `evals/provider.py` runs registered agents in-process (no vector context, no Postgres); `llm-rubric` grading goes through the same LiteLLM gateway. It needs `LITELLM_BASE_URL` and `LITELLM_VIRTUAL_KEY` in the environment.
- Current cases: `review` and `security` (a hardcoded secret must be flagged, an environment-read key must not be), the `security` score bands (clean code passes with a score of 70 or more, critical findings score 39 or less, a high finding fails at 69 or less, `passed` always follows the score). A test names its agents with `providers: [label]`; without it the case runs against every provider. The investing, personal and `critic` cases were removed on 2026-12-25 with the agents (retired in #84). Since 2026-10-27 the pipeline agents have cases too: `ba` (stories with ids, Gherkin, events and a bounded context), `cto` (an unscalable design is not approved, blockers are concrete), `quality_gate` (gold-plated code fails, plain code passes), `backend` (a compiling-looking hexagonal service without placeholders), `service_engineer` (only the changed file, in full). These were added without a live run; run `make eval` and recalibrate before relying on them. Two calibration cases from the 2026-10-30 live test (`ba` - a small request is at most two stories with no invented events; `review` - a small Go readiness handler gets the two real findings (the Ping deadline and the dropped error) and none of the false ones) were added the same way, also unexecuted.
- First full live run (2026-10-25, `deepseek-v4-pro` grader): 16 of 16 cases pass after two cases were recalibrated (see the changelog).
- Second live run (2026-12-26, main `217a93d`, from a Mac): 17 of 22 passed. Of the rest, two never ran (the harness reused a model client across event loops, fixed since), `backend` outran promptfoo's 300 s worker limit (raised for that provider), grader verdicts were sometimes unparseable (a `rubricPrompt` now spells out the JSON object), `ba`'s list output reached promptfoo as a Python repr (now JSON), and the `review` readiness case expected a Content-Type finding that net/http makes unnecessary (recalibrated). Run from outside the cluster through `litellm.jocham.io`, the long agents (`ba`, `backend`, `cto`) hit Cloudflare's 120 s limit (HTTP 524); point `LITELLM_BASE_URL` at a port-forward to the LiteLLM pod instead (to the pod: the `litellm` Service also selects the otel-agent pod). With the fixes, a full run on `9727ca6` gave 18 of 22 and every agent passed every case at least once; the residue is random: the reasoning grader now and then returns JSON without `pass`/`score`, and `backend` occasionally exhausts its output-validation retries.
- Evals do not run in CI. Run them for changes to agent prompts, `output_type` models, model routing (`settings.py`, `factory.py`) or tool assignments, and report the result on the PR.

## Merge and verification criteria

A PR is ready for review or merge only when every step below passes. If one doesn't apply, the PR says so and why.

1. **Green CI.** On the PR's latest commit, `CI` (`lint`, `test` on 3.11 and 3.12, `smoke`, `lock`, `image-smoke`) and `Changelog` pass. A red job that isn't caused by this PR is reported on the PR, never ignored.
2. **Sonar addressed.** The repo uses SonarCloud automatic analysis (`.sonarcloud.properties`). Its quality gate passes and the PR adds no new blocker, critical or major issues; fix lower-severity issues too, or say on the PR why one stays.
3. **Tests pass at every level that applies:**
   - **Unit:** `make lint && make typecheck && make test-unit` locally (CI's `typecheck` job runs mypy too).
   - **Integration:** `make test-integration` for changes to `core/pipeline/`, `core/stages/`, the registry or the MCP server.
   - **Evals:** `make eval` for prompt, output model, model routing or tool assignment changes.
   - **Smoke:** `make smoke`; for Dockerfile or dependency changes, `make lock-check` and the `image-smoke` job.
4. **Coverage and gaps.**
   - Run `make cov` (`pytest --cov=pydantic_agents --cov-report=term-missing`); add `--cov-branch` to see branches. No coverage floor is enforced, so check by hand that the lines and branches the PR adds or changes are covered.
   - Every new or changed branch needs a test, including error paths, empty and boundary inputs, path traversal attempts and malformed tool arguments.
   - Write down any gap you leave and why.
