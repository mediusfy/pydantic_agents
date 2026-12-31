# pydantic-agents

Pydantic AI agents routed through a [LiteLLM](https://github.com/BerriAI/litellm) proxy,
extracted from the `mediusfy/agents` orchestration monorepo as a standalone, installable
package (`pydantic_agents.core` + `pydantic_agents.agents`), with the same module identity
(`registry`, `settings`, ...) usable by any consumer that installs it.

## Architecture

Each agent is a [pydantic_ai](https://ai.pydantic.dev/) `Agent` with a typed `output_type`
(a pydantic model in `pydantic_agents/core/models/core.py`) and a model resolved through
`pydantic_agents/core/models/factory.py::create_model`.

Model routing is provider-agnostic via `Settings.resolve_model()` in
`pydantic_agents/core/settings.py`:

- `MODEL_PROVIDER=litellm` (default) — every agent call goes through an OpenAI-compatible
  LiteLLM proxy (`LITELLM_BASE_URL`, auth via `LITELLM_VIRTUAL_KEY`/`LITELLM_MASTER_KEY`).
- `MODEL_PROVIDER=deepseek|openai|gemini|vertexai` — routes natively to that provider.
- Per-agent model fields (`backend_model`, `frontend_model`, ...) in `settings.py` name real LiteLLM
  model groups: `deepseek-v4-pro` for the SDLC roles and `subagent` (the cheap group) for the docs
  agent and the personal utility agents. They used to default to `"claude-sonnet-5"`, an alias the
  proxy silently resolves to `deepseek-v4-pro` (it has no Anthropic credential), so nothing ever ran
  on Claude. A virtual key must allow every group an agent requests; override one with its
  `<AGENT>_MODEL` environment variable.
- Run limits live in `core/limits.py` and `settings.py`: 40 model requests per run (60 for `backend`,
  `frontend`, `service_engineer`), 2 M tokens, 600 s, 5 concurrent LLM calls. LiteLLM does the
  retrying and fallbacks, so `AGENT_TRANSPORT_ATTEMPTS` defaults to 1; raising it stacks a second
  retry layer on top of LiteLLM's.
- With `MODEL_PROVIDER=litellm`, calls inside a pipeline run send `metadata.session_id` (the run id)
  and `metadata.trace_name` (`pydantic-agents/<agent>`), which LiteLLM's Langfuse callback turns into
  a session and a trace name.

Agents are registered into a shared `AgentRegistry` (`pydantic_agents/core/registry.py`) via
`pydantic_agents/agents/registration.py`. **Shared tools are attached lazily by category**:
`registry.get(name)` triggers `AgentRegistry._lazy_init`,
which looks up `AGENT_TOOL_CATEGORIES[name]` in `tool_assignments.py` and calls
`core/tools/registry.py::apply_tools`, which attaches every tool in `core/tools/*.py` whose
category matches (and a few agents also define role-specific tools with `@<name>_agent.tool`). E.g. `backend` gets
category `go_build`, which is how it ends up with `run_go_build` even though `backend.py` itself does not define it. This is how the parent monorepo exposes agents as MCP tools
(`mcp__litellm__agents-run_<name>`).

## Layout

```
src/pydantic_agents/
  core/
    settings.py          # pydantic-settings config, model routing/tiering
    registry.py           # AgentRegistry — agent registration/lookup, lazy tool attachment
    tool_assignments.py    # AGENT_TOOL_CATEGORIES: agent name -> tool categories
    tools/                 # ~15 tool modules (web, search, security, finance, memory, a2a, ...)
    vector_db.py, utils.py, telemetry.py, exceptions.py, session_recorder.py, planning.py
    pipeline/context.py
    adapters/agents.py     # PydanticAIAgentProvider used by the registry
    models/
      core.py              # typed output_type models (Artifact, AgentAdvice, ReviewResult, ...)
      factory.py           # create_model(): routes model specs through LiteLLM/native providers
  agents/
    registration.py
    (18 SDLC agents: cto, ba, backend, frontend, test_eng, review, security, ...)
```

## Devbox verification pilot

For a client that only needs advice, scope its gateway identity to
`pydantic_agents-advise_devbox` alone. The server tool `advise_devbox` takes
`capability` (`test_recommendation` or `execution_manager`) and the JSON
string `context` described below. The server supplies the fixed question.
The tool cannot run fixtures, submit jobs or manage workers. Enforce caller
identity and tool permissions at the gateway. Verify that general delegation
and other tools are denied before enabling a client. Registering this tool
does not grant a client access.

The gateway can call `delegate_to_orchestration_agent` with capability `test_recommendation`.
Set `task` to “Which optional check do these observations justify, and why?” and encode the
following object as the JSON string `context`.

```json
{"schema_version":1,"language":"go","mandatory_task_ids":["go_test"],"optional_task_ids":["go_race"],"go_concurrency":"present","touches_shared_state":"present","write_synchronization":"not_observed"}
```

The [closed schema](src/pydantic_agents/core/models/verification.py) rejects extra or duplicate keys.
Never include source, paths or logs. Generic context-enriching runners exclude this role even with an empty allowlist.
The recommendation agent has no tools and uses
`TEST_RECOMMENDATION_MODEL` (default `subagent`). Validate its reply before acting.
The baseline always runs. Only an approved `add` decision can request `go_race`.
Keep the existing `testing` capability for Playwright artifacts. The separate `test_execution`
role can run the synthetic `sum_ok` and `sum_regression` fixtures by ID. An unavailable
runner provides no test evidence. Neither fixture represents the caller's checkout.

Use the same delegation tool with capability `execution_manager` and task
“Order the approved checks and explain any missing or failing evidence.”
Its `context` is a JSON string such as
`{"stage":"plan","approved":["go_test","go_race"],"results":{}}`.
Use `assess` after execution with a map of approved IDs to `passed`, `failed`,
`unknown` or `cancelled`. The response contains a run ID, a verdict derived from
the results, and advice. Missing evidence prevents a pass. The manager has no
tools and uses `EXECUTION_MANAGER_MODEL` (default `subagent`).

Only the Mac dispatcher may claim a job. Use a private local SQLite file shared
by all authorized clients in the same scope. Derive `execution_key` from the
clean checkout, approved tasks and policy version. Start only when
`ClaimStore.claim` returns `start=True`. Reconcile any uncertain attempt with
the provider before recording release. A new request can start again after
confirmed release. The service never receives the key or opens this file.

### Staging a dedicated OpenClaw verifier

On a trusted Mac with the fixed Devbox pilot already installed, review the paired
node ID and render the two policy fragments offline.

```bash
python3 scripts/devbox_verifier.py --node-id "$MAC_NODE_ID" --mac-user "$(id -un)"
```

The renderer prints a proposed gateway agent, Mac approval entry and workspace
instructions. It never writes configuration, creates a worker or changes global
routing. The only approved invocation runs the bundled synthetic fixtures.
An ordinary project check still needs separate authorization.

Before activation, verify the full paired node ID, owner-only permissions and
contents of the pilot and its dependencies. Check the subscription route and
confirm the gateway is at least as current as the node. Review inherited host
and wildcard grants. Stop on any broader access or existing verifier entry.
Validate the gateway entry with `openclaw config set --dry-run` and test the
Mac approval in an isolated profile. Never replace a live approvals document
with the fragment.

Use the reviewed configuration process to add only the named agent entry,
workspace instructions and Mac rule. Limit delegation to the authorized coder
by adding `devbox-verifier` to its allowed subagents after reviewing its
existing permissions. Keep other callers, channel bindings, hooks and the
global node unchanged. For a bundled fixture request the coder delegates once
without requiring a slash command. On a denial, timeout or unknown result,
stop and reconcile the attempt. Confirm the trace against the checkout and
verify an unapproved command is denied before enabling normal use.

### Testing the session boundary

Use [plan_checks](src/pydantic_agents/verification_pilot.py) on the Mac with
validated output from the fixture analyzer. Provide an authenticated node
exchange for an eligible synthetic fixture or pass `None` to skip delegation.
The gateway calls `delegate` with its existing MCP session and a trace ID from
the transport. Map authorization and transport failures to `OSError`. Never send
the Mac scope, logs, source or a credential in the envelope.

Each request accepts one reply within 30 seconds. A missing capability, denied
session, expired reply or invalid response keeps the local baseline.
Malformed local data returns `invalid_observations` without attempting delegation. Pass the
freshly resolved scope to `Plan.commands` before execution. Stop if it changed.
This adapter neither opens a connection nor starts a job. Session integration,
provider policy and worker cleanup remain separate.

Run `uv run pytest tests/integration/test_verification_pilot.py` for the
in-process protocol checks. The simulated model deliberately gives the same
answer to every fixture. Measure specialist judgment separately with fresh
sessions and a blinded, independently scored set.

For the separate synthetic checks, set `task` to exactly
`Devbox synthetic verification v1` on `delegate_to_orchestration_agent`.
Use the gateway identity. Do not retry under a generic task on failure.

- With `planning`, send `{"approved":["go_test","go_race"]}` only when both
  checks are already approved. The planner has no tools. Only the validated
  order and run ID are returned. The Mac ignores all proposed prompts.
- With `test_execution`, send `{"fixture_id":"sum_regression"}` or use
  `sum_ok`. QA has one fixture tool. The response includes the run ID,
  synthetic scope, fixture ID and observed result. A missing tool call or
  contradictory report produces an error. Checkout results stay separate.
  This reproduction has a 110-second total deadline for setup, the Go test and
  both model turns. Planning and incident advice each retain their 30-second limit.
- With `infrastructure`, send only a synthetic event and inventory states such as
  `{"event":"release_failed","server":"absent","owned_ips":"present"}`.
  Start cleanup independently before requesting advice. SRE has no tools and
  returns a risk category and a recommendation. Only verified provider
  inventory can release a slot. Never use the response to authorize a retry.

## Setup

```bash
uv venv
uv pip install -e ".[dev]"
cp .env.example .env   # fill in LITELLM_VIRTUAL_KEY or a direct provider key
```

Common tasks are wrapped in the `Makefile`; run `make help` for the list (`make install`,
`make test`, `make lint`, `make ci`, `make serve`, `make seed`).

```python
from pydantic_agents.agents.registration import register_all_agents
from pydantic_agents.core.registry import registry

register_all_agents()
agent = registry.get("cto")  # tools are attached here, lazily
result = await agent.run("Review this proposed service architecture...")
```

## Local Go observations

Run `go run ./cmd < fixture.go` from `tools/devbox-observe` on a trusted machine.
The pilot takes one self-contained synthetic Go fixture on standard input. Pass only
the affected function and its supporting declarations, up to 64 KiB. It parses and
type-checks the fixture locally without executing it. The JSON result includes only
the schema version, language, two fixed task lists, and observations of goroutine
launches, shared writes and synchronization. Only this JSON can be delegated.

The initial analysis recognizes direct writes to captured variables in inline
goroutines, explicit mutex pairs and atomic updates. Treat captured writes as
potentially shared. Unsupported launch targets, indirect writes and incomplete type
information produce unknown observations. This limited analysis cannot establish
race freedom. Keep mandatory checks even if the agent declines the race detector.
Run `go vet ./...` and `go test -race ./...` in the same directory.

## Running evals

`make eval` (or `promptfoo eval`) runs the promptfoo suite in `promptfooconfig.yaml`. The
provider in `evals/provider.py` runs registered agents in-process, so only the LiteLLM
gateway is needed (no Postgres), and the `llm-rubric` grader goes through the same gateway.
The key must be allowed to call `deepseek-v4-pro` (the agents and the grader) and `subagent`
(the docs and utility agents):

```bash
export LITELLM_BASE_URL=https://litellm.jocham.io
export LITELLM_VIRTUAL_KEY=sk-...   # e.g. LITELLM_JUDGE_KEY from ~/.openclaw/.env, quotes stripped
promptfoo eval
```

Quick check that a key can call chat models (an empty `data` list means it cannot, and
evals will fail with a 403):

```bash
curl -s "$LITELLM_BASE_URL/v1/models" -H "Authorization: Bearer $LITELLM_VIRTUAL_KEY"
```

Add a case by appending to `tests:` in `promptfooconfig.yaml`, or cover another agent with
a new `providers:` entry whose `config.agent` is its registry name. Give a case
`providers: [label]` to run it against that agent only; without it the case runs against every provider.

## Checking the Devbox expiry contract offline

Run `uv run pytest tests/unit/test_devbox_lease.py`. The [lease ledger](scripts/devbox_lease.py)
is a reference for a single independent cleanup host. No provider client, credentials
or scheduler are installed by this test.

1. The Mac authorizes the project, reserves the budget and registers an attempt before creation.
   The deadline must fit the job plus cleanup and be at most 55 minutes away.
2. Bind a unique server and its owned IPs from complete project inventory. A late
   binding is retained for cleanup and cannot authorize an upload.
3. On completion or expiry, reconcile with fresh inventory. Recheck project, marker
   and exact resource ID at the provider before each action. Poll after each deletion.
   Only confirmed absence of both server and owned IPs retires the schedule.
4. An unresolved binding or incomplete inventory holds the slot. Alert and reconcile
   by the original attempt marker. Never start a replacement on a lost response.

Keep unattended allocation disabled pending an independent host, scoped permissions
and a supervised offline-Mac deletion drill. A guest shutdown alone cannot prove release.

### Checking provider inventory during the supervised drill

Use [devbox_inventory.py](scripts/devbox_inventory.py) with a trusted `hcloud` CLI and a named
context on the observing host. Verify its project independently first. The script runs only
`server list` and `primary-ip list`. It ignores environment overrides and uses the CLI's
normal config under the current home directory. Keep the context and its credentials unchanged
throughout the drill. Use a project with an existing reference server.

1. Before allocation, capture the baseline. Use a new private directory for each drill.
2. Once the separate controller has bound the worker, capture the active state. Record
   the numeric provider server ID from that binding, never from a name or list position.
3. After the controller reports cleanup, verify against fresh provider inventory.

```bash
uv run python scripts/devbox_inventory.py --context "$PROJECT_CONTEXT" capture "$DRILL_DIR/before.json"
uv run python scripts/devbox_inventory.py --context "$PROJECT_CONTEXT" capture "$DRILL_DIR/active.json"
uv run python scripts/devbox_inventory.py --context "$PROJECT_CONTEXT" verify \
  --before "$DRILL_DIR/before.json" --active "$DRILL_DIR/active.json" --server-id "$BOUND_SERVER_ID"
```

Snapshots contain the context name, numeric IDs and IP assignments. The script refuses
to overwrite them. It expects exactly one new server with new primary IPs. A retained IP,
an unrelated inventory change, conflicting listings or a read failure prevents confirmation.
Investigate any failure before reusing the slot. This comparison checks IDs and assignments
at observation time. It cannot authorize deletion, prove continuous isolation or retire a lease.

## Checking a deploy

`make smoke-deploy` (`scripts/post_deploy_smoke.py`) calls `run_review` and `run_security` once each through the
MCP endpoint and checks that every result parses as its typed model (`ReviewResult`, `SecurityReport`). It
catches a rollout that cannot reach the model gateway or the database behind context retrieval, or that returns output
clients cannot parse. It uses the `mcp` SDK client (already a dependency) over streamable HTTP. It costs tokens, so run it
after a deploy rather than in CI:

```bash
export LITELLM_BASE_URL=https://litellm.jocham.io   # the endpoint is $LITELLM_BASE_URL/mcp; or set MCP_URL
export LITELLM_VIRTUAL_KEY=sk-...                   # or MCP_KEY
make smoke-deploy
```

## Where the agents run

In production the agents, the orchestration pipeline and the MCP server run in-cluster
as the `pydantic-agents` Helm release (namespace `pydantic-agents`), and are exposed as
MCP tools through the LiteLLM MCP gateway as `pydantic_agents-run_<name>`
(e.g. `mcp__litellm__pydantic_agents-run_review`).

- **Entrypoint:** the image runs `uvicorn pydantic_agents.mcp_server:mcp.sse_app` on port 8080.
- **Model calls:** routed through the in-cluster LiteLLM proxy, so no upstream provider key
  reaches the agent pod.
- **Context:** each call auto-prepends vector-indexed context (ADRs, architecture rules,
  conventions) for that agent, read from the pgvector `agents` database. See
  [Seeding the knowledge base](#seeding-the-knowledge-base) for how it is refreshed.

### How it is deployed

> **Dependency lockfile.** The image installs from `requirements.lock`, a hash-pinned
> (`--require-hashes`, wheels only) resolve for linux/arm64 + Python 3.12 including the `vector` and
> `turso` extras. After changing dependencies or extras in `pyproject.toml`, run `make lock` and commit
> the result; `make lock-check` fails if it is stale. `uv.lock` (what `make install` / `uv sync` use for local
> development) is tracked too: run `uv lock` after changing dependencies and commit it; `make lock-check` checks it as well.
> `requirements-build.in` lists the build backend
> (hatchling) so the project itself can be installed with `--no-build-isolation`.

1. Merging to `main` triggers `.github/workflows/docker.yml`, which builds the `Dockerfile`
   (`linux/arm64`, since the cluster node is ARM) and pushes
   `us-east1-docker.pkg.dev/home-lab-ai-pipelines/mediusfy/pydantic-agents:<short-sha>`
   (and `:latest`) to Artifact Registry.
2. The Helm chart (`k8s/charts/agents`) and its values (`values-pydantic-agents.yaml`) live in
   the `mediusfy/infrastructure` repo, not here. Roll out a new version by updating the image
   tag there.
3. CI for this repo (`.github/workflows/ci.yml`) runs lint, tests and an MCP smoke check; run
   the same locally with `make ci`.

### Background pipeline runs and the CTO gate

`run_orchestration_pipeline` starts a run as an asyncio task and returns a `run_id` (`pipe_` plus
12 hex characters). The run record is also written to a `pipeline_runs` table in the pgvector
database (`core/run_store.py`; created on first use, best-effort: without `DATABASE_URL`, or with
the database down, runs are tracked in memory only).

- `check_pipeline_status(run_id)` reads memory, then the database. A run that was in flight when the
  server restarted shows as `interrupted`.
- `resume_pipeline_run(run_id)` restarts an interrupted, failed or cancelled run under the same id
  with `resume=True`. The run id is also the checkpoint id, so a resume continues that run's own
  checkpoints (every stage, and every implementation attempt). It refuses a run whose task is
  still alive. Resume only helps if the checkpoints survived: `CHECKPOINT_DIR` has no volume in the
  chart yet (see the next section), so after a pod restart a resumed run mostly starts over.
- `cancel_pipeline_run(run_id)` cancels the task; the record is saved as `cancelled`.
- The final status follows the pipeline's final state: `completed` only when the gates approved,
  `failed` with the reason when BA produced no stories, the CTO rejected, verification or a gate
  rejected every attempt, or the run raised. While the CTO gate polls for a decision the status is
  `waiting_cto_approval`.
- The CTO gate waits for a `.cto_approved` marker in the project's output directory when the CTO
  does not approve on its own. `approve_cto_gate(project_name, approved)` writes it, so a caller
  outside the pod can approve (`true`) or reject (`false`) a run; the gate reads the content, so a
  rejection stops the run. `ORCHESTRATION_CTO_OVERRIDE=true` bypasses the gate.
- The gate keeps how it was passed in the state (`advisory_results["cto_gate"]`: `cto_agent_approved`,
  `human_approved`, `human_rejected`, `timed_out` or `env_override`), and the stage summary in
  `check_pipeline_status` shows it. A timeout (an hour with no answer) fails the run as timed out, not
  as rejected, and `resume_pipeline_run` asks again. A consumed answer is first saved as
  `.cto_decision.<run_id>` next to the marker, so a run resumed after a crash or restart gets the same
  answer without a second approval. A new marker for the run still wins over the saved answer.
- `run_orchestration_pipeline` takes a `blueprint` (`new_feature` by default; `crew_qa`,
  `crew_architecture_review`, `crew_audit`, `langgraph_full`, ...) and an optional `framework`;
  `project_name` must be a plain name (letters, digits, `_`, `.`, `-`).

### Observability

Spans go to Langfuse and/or Logfire; per-run metrics go to `platform_metrics`, summarised by the read-only
`agent_usage_summary` MCP tool. Env vars, verification steps and limits: [docs/observability.md](docs/observability.md).

### Checkpoint state backend (`STATE_BACKEND`)

Pipeline checkpoints and stage events are stored on local disk by default. Set
`STATE_BACKEND=turso` to use an embedded [Turso](https://docs.turso.tech/guides/agent-databases)
database instead (design and rationale: `docs/turso-agent-databases-plan.md`).

| Setting | Values | Default | Effect |
|---|---|---|---|
| `STATE_BACKEND` | `disk`, `turso` | `disk` | `disk`: one JSON file per `{run_id}__{stage}` and one `<thread_id>__langgraph.ckpt` per LangGraph run under `CHECKPOINT_DIR/<project>/`. `turso`: a single `CHECKPOINT_DIR/<project>/state.db` holding `pipeline_checkpoints`, `pipeline_stage_events` and `langgraph_threads`. Switching does not migrate runs saved on the other backend. |
| `CHECKPOINT_DIR` | path | `./.claw-checkpoints` | Parent directory for either backend. |

Prerequisites and caveats for enabling it in the cluster:

- **Install the extra.** `turso` needs the optional `pyturso` dependency
  (`pip install "pydantic-agents[turso]"`). The image is built from `requirements.lock`, which includes it, so
  the image is ready; a build without the extra fails at startup with a `RuntimeError` when
  `STATE_BACKEND=turso`.
- **Persistence.** `state.db` lives under `CHECKPOINT_DIR`. Unless that path is on a volume,
  it is lost on pod restart, exactly like the disk backend. Surviving restarts (a PVC or
  Turso Sync) is not set up yet and is tracked in AP-36. In a pod, the server logs a
  `Checkpoint storage:` warning at startup while `CHECKPOINT_DIR` is not on a mounted volume.
- **Single writer.** One process should own a project's `state.db`; do not run several
  replicas against the same file.
- **Stage events** (each stage's verdict per attempt, retries and gate feedback) are only recorded with the
  `turso` backend, by both the LangGraph coding pipeline and the existing-code pipeline.
  `check_pipeline_status(run_id)` shows the latest 20 for a pipeline run; for everything, use
  `TursoStageEventRecorder(project).list_events(run_id)`.
- **Secrets.** Embedded mode needs none. If Turso Sync is added later, its URL/auth token must
  come from a SOPS-managed secret in the Helm release, never plaintext in values or this repo.
- **Rollback.** Unset `STATE_BACKEND` (or set `disk`); existing runs on the other backend are
  not migrated.

### More information

- Deployment config: `mediusfy/infrastructure` (`k8s/charts/agents`, `values-pydantic-agents.yaml`); set `STATE_BACKEND` there as an env value (see above).
- Health: `kubectl -n pydantic-agents get pods`; the image needs the `vector` extra
  (`pip install pydantic-agents[vector]`) for context retrieval.
- Invocation guidance (which agents to call and when): `rules/mediusfy-agents.md` in the
  `agent-hub` tools repo.
- Migrated from the retired `mediusfy/agents` repo (archived 2026-10-14); its `agents-run_<name>`
  tools are replaced by `pydantic_agents-run_<name>`.

## Observability

Spans are exported wherever credentials exist (`core/observability.py`):

- **Langfuse** (the cluster's trace store): set `LANGFUSE_HOST`, `LANGFUSE_PUBLIC_KEY` and
  `LANGFUSE_SECRET_KEY` on the pod. The in-process tree (`mcp.run_agent` / `pipeline.<stage>` →
  `agent.run` → pydantic-ai model and tool spans) goes to `{LANGFUSE_HOST}/api/public/otel`, tagged
  with `langfuse.session.id` = the run id (a pipeline run, or one MCP call). The httpx
  instrumentation injects `traceparent` into the LiteLLM request, which the proxy's `langfuse_otel`
  callback attaches to, so LiteLLM's generation sits under the agent span. Verify once per
  deployment that the generation's parent is the `agent.run` span; if it is not, the fallback is
  `metadata.trace_id` in `core/limits.py::run_model_settings`.
- **Logfire cloud**: `LOGFIRE_TOKEN`.
- `telemetry.jsonl` (one line per agent call, written by the provider only) and
  `session_trace.jsonl` (one record per pipeline span, concurrency-safe) stay for local tailing
  (`python -m pydantic_agents.core.live_trace`).

The model client has a per-request `httpx` timeout (`AGENT_HTTP_TIMEOUT_SECONDS`, 300 s) and every
call carries `max_tokens` (`AGENT_MAX_OUTPUT_TOKENS`, 16384).

## Known improvement areas (carried over from extraction review)

This was extracted as-is; the following were identified during review. Items 6 and 7 are still
open; the 2026-10-27 architecture review fixed the rest, except item 4 (fixed 2026-12-25; see `CHANGELOG.md`):

1. ~~Prompts promise tools that don't exist~~ — **correction**: tools are attached lazily by
   category via `registry.get()` → `_lazy_init` → `apply_tools` (see Architecture above), not
   via `@agent.tool` decorators in the agent files. `database`/`devops` do get
   real tools through `tool_assignments.py`. The actual gap here is invisibility, not absence:
   nothing in `database.py` itself hints that its capabilities come from an external
   category mapping, so a reader (or an agent-generated review) can't tell what tools an agent
   has without also reading `tool_assignments.py` + `tools/registry.py::get_tools_for_agent`.
2. ~~`factory.py` silently degrades on missing LiteLLM key~~ — **fixed**: a missing key raises
   `ConfigurationError` instead of falling back to `openai:<name>`.
3. ~~`"pytest" in sys.modules` test-detection hack in `factory.py`~~ — **fixed**: removed.
4. ~~**Hardcoded fallback URL** `https://litellm-proxy.run.app` in `factory.py`~~ — **fixed**: with
   `LITELLM_ENV=cloud` and no `LITELLM_BASE_URL` / `LITELLM_CLOUD_URL`, model creation raises `ConfigurationError`.
5. ~~No HTTP timeout on the LiteLLM client, no agent-level traces~~ — **fixed**: the client has
   a per-request timeout, and spans are exported to Langfuse over OTLP when the Langfuse keys are
   set (see "Observability" above).
6. **~150 lines of duplicated `Agent(...)` boilerplate** across ~20 agent files — extract
   a shared `make_agent(model_setting, prompt, output_type, deps_type=None, retries=5)`
   factory.
7. **Module-level singleton agents** (`cto_agent`, `ba_agent`, ...) instantiated at import
   time make test isolation/mocking harder — consider exposing `build_<name>_agent()`
   constructors alongside the default singleton.
8. ~~**Inconsistent `deps_factory` usage in `registration.py`**~~ — **fixed**: all SDLC agents that declare
   `deps_type` (`cto`, `backend`, `review`, `database`, `devops`, `security`) register a default `deps_factory`.
9. ~~**Two manual touch points to add one new agent**~~ — **fixed**: `tests/unit/test_agent_consistency.py`
   cross-checks `settings.py`, `registration.py`, and `tool_assignments.py`.

## Relationship to pydantic_ai + LiteLLM

This repo is a live example of the pattern the parent org was evaluating: pydantic_ai's
typed `Agent`/`output_type` system gives structured, validated outputs per agent role,
while LiteLLM centralizes provider auth, routing, and cost/usage tracking behind one
OpenAI-compatible endpoint. The pattern already works end-to-end here; the improvements
above are about hardening the provider-routing edge cases and reducing per-agent
boilerplate, not about the overall approach.


## Seeding the knowledge base

The agents prepend vector-indexed context (ADRs, architecture, conventions, READMEs) to each call.
`scripts/seed_projects.py` refreshes it from recently pushed GitHub repos (dry run by default):

```
kubectl -n pgvector port-forward pod/pgvector-0 15432:5432 &
DATABASE_URL=postgresql://<user>:<pw>@127.0.0.1:15432/agents python scripts/seed_projects.py --apply
```

Chunks are upserted, then only ones whose source docs no longer exist are deleted; any error aborts before deleting. `chatbot` is excluded by
default (`--exclude`). Use `query_context(..., project="<repo>")` to scope a search to one repo.

The MCP tool `seed_project_context` only reads inside `SEED_ROOTS` (paths separated by `:`; default the output directory) and skips symlinks that leave the project. The script is not restricted: it seeds clones it made itself.
