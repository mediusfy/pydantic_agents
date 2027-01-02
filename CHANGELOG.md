# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
`project.version` in `pyproject.toml`.

Every pull request that changes behaviour, the image, CI, dependencies or
docs adds a bullet under **Unreleased** (CI enforces this; see `AGENTS.md`).
When a version is cut, rename **Unreleased** to the version and date and open a
fresh **Unreleased** section above it.

## [Unreleased]

- Use pinned Docker Official Images from ECR Public and the builtin Docker builder so image smoke tests do not depend on Docker Hub credentials or evictable mirror caches.

### Fixed
- Scope `ImplementationStage` and `QualityGateStage` to each blueprint (`docs_update`, `quick_backend`, `langgraph_quick`, `security_review`) so docs/backend-only/security-only runs do not invoke unrelated agents or fail on empty artifacts.
- Prevent `BridgeAgent` from stacking tool wrappers across instances (#140).
- Reap timed-out `rg` subprocesses in `search_codebase` and handle invalid regex patterns in `search_pattern_in_content` (#140).
- Deduplicate `.agents/rules` and `.agents/workflows` glob patterns in `_seed_patterns` / `_seed_files` (#140).

### Changed
- Add explicit return type annotations to `AgentRegistry.__init__`, `MergeStage.__init__`, and `PydanticAIAgentProvider` inner coroutines to resolve `mypy` unchecked-annotation notes.
- Replace hardcoded local macOS path in `PROJECT_ROOTS` with configurable `Settings.project_roots` / `resolve_target_root`.
- Consolidate `go build` / `go vet` subprocess execution in `core/tools/gobuild.py` and shared stage-span boilerplate in `core/pipeline/langgraph/nodes.py` (#140).

### Removed
- Remove unused `HumanInTheLoopGate` (`core/gates.py`) and its unit test (#140).

### Added
- Add `background: bool = False` option to `scaffold_and_build_service` so MCP callers can submit scaffolding runs asynchronously via `submit_pipeline_run`.
- Add read-only `production_impact` agent (`run_production_impact`) to assess PR-to-deployment and incident/health correlations from caller-supplied records (#141).
- Expose Devbox recommendations and execution advice through a separate MCP tool for clients without general delegation (#139).
- Compare pre-allocation, active and current Hetzner inventory for the supervised Devbox expiry drill (#137).
- Render a dedicated OpenClaw verifier and a matching Mac approval for the fixed Devbox pilot offline (#135).
- Classify synthetic worker failures through a tool-free SRE request with no access to the release path (#134).
- Execution manager for planning approved Go verification checks and assessing bounded evidence (#131).
- Bind the Devbox pilot to a single gateway reply and keep the mandatory local check on outages (#132).
- Devbox pilot: validate source-free Go observations and delegate optional race-check advice to a tool-free test specialist (#129).
- Add an offline test of the single-worker expiry contract, including restart recovery and retained IPs (#133).
- `tests/unit/test_agent_contracts.py`: every registered agent runs end to end through `registry.run` with a fake
  model (no network): it must produce its declared output type, send a system prompt, describe every tool it is
  given, and keep its system prompt plus tool schemas under a per-agent character budget (`REQUEST_OVERHEAD_BUDGET`),
  since tool schemas are resent on every request.
- Local Devbox Go fixture observer with a closed metadata output and an offline race-tested CLI.
- Eval cases for the eight agents that had none: `frontend`, `database`, `devops`, `docs`, `sre`, `test_eng`, `ux`
  and `planner`, each with deterministic checks first and one rubric.
- `make eval AGENT=review` (or `AGENT='review|security'`) runs only those agents' cases from a config that
  `scripts/eval_config.py` writes (promptfoo 0.128's `--filter-providers` rejects any test naming a provider it
  dropped); `REPEAT=3` runs each case three times so a flaky case can be told from a regression.
  `tests/unit/test_eval_config.py` fails when a case names a provider with no entry or an agent has no case.
- Feature flags and A/B variants through OpenFeature (`openfeature-sdk` + the OFREP provider) against the
  self-hosted flagd (infrastructure `docs/deploy-versioning.md`). Set `FLAGD_OFREP_URL` and list experiment keys in
  `EXPERIMENT_FLAGS`: each agent call evaluates them once per run (targetingKey = run id), only uses flags tagged
  `metadata.product: pydantic-agents`, puts the served arms on the `mcp.run_agent` span (`variant.<flag>`) and as
  `variant.<flag>:<arm>` tags in the LiteLLM/Langfuse metadata, and exposes them to agents via `current_variant()`.
  Unset (the default), nothing calls flagd and every flag keeps its code default.
- `GET /version` (no token, like `/healthz`): service, version, commit SHA, release variant and whether flags come
  from flagd. The image bakes `RELEASE_SHA` from `docker.yml`; `RELEASE_VERSION` / `RELEASE_VARIANT` override.
- Startup check `validate_state_backend` (roadmap phase 4, AP-36): in a Kubernetes pod, the server now logs a
  warning at startup when `CHECKPOINT_DIR` is not on a mounted volume, because checkpoints and the Turso
  `state.db` are then lost on every pod restart and `resume_pipeline_run` starts over. It also reports
  `STATE_BACKEND=turso` without the `turso` extra. Local disk only (no network), so it runs in `create_http_app`;
  it is also part of `run_startup_checks`. The chart mounts no volume there today, so expect the warning in the
  cluster until it does.
- The LangGraph coding pipeline records stage events too (roadmap phase 5, AP-37): each node (ba, advisory,
  implementation, quality_gate, merge) writes one `pipeline_stage_events` row with its verdict (`ok`, `no_stories`,
  `approved`/`rejected`, `passed`/`failed`, or `error` when the node caught an exception), duration and a short
  detail (gate feedback, failure trace). Attempts number the implementation pass, from 0, as in the existing-code
  pipeline. `check_pipeline_status` appends the run's latest 20 events, so retries and gate verdicts are visible
  without a shell. All of it is a no-op with `STATE_BACKEND=disk` (the default), and a failed read or write never
  breaks a run or a status call.
- `STATE_BACKEND=turso` now covers the LangGraph coding pipeline (roadmap phase 5, AP-37): `TursoCheckpointSaver`
  keeps each LangGraph thread as a row of `langgraph_threads` in the project's `state.db`, next to the stage
  checkpoints and stage events, instead of a `<thread_id>__langgraph.ckpt` file. It stores the same payload as
  `DiskCheckpointSaver` (which now exposes five small storage hooks), so resume works the same on both backends;
  `build_checkpoint_saver` picks one from the setting and `build_full_graph` uses it. With `disk` (still the
  default) nothing changes. Threads written as files before the switch are not migrated.
- `RETRIEVAL_MAX_DISTANCE` (default `0.70`, see Changed): a cosine-distance floor on context retrieval. Every agent run used to get
  the top three snippets however unrelated, because the full-text half ORs the query's words; for agent context
  (`retrieve_context`) both candidate queries now drop rows further than the floor from the query. Other searches, such
  as the memory bridge listing `activity_logs` with an empty query, are not filtered. `scripts/retrieval_distances.py` prints real distances to tune it.
- CI runs the test suite in parallel with `pytest-xdist` (`-n auto`, new `dev` dependency); `make test` does the same
  (`PYTEST_PARALLEL=` for a serial run). About 35s to 20s locally on 4 CPUs.
- Add comment-only PR Pipeline reviews through the pinned organization wrapper; keep existing CI and deterministic checks.
- Per-request message-history cap (`core/history_cap.py`, `AGENT_REQUEST_TOKEN_BUDGET`, default `150,000` tokens): a
  history processor attached by `PydanticAIAgentProvider.run_agent` shrinks the oldest (then, last resort, newest) tool
  results before each model request, so a long tool loop can no longer resend a context bigger than the gateway's
  500k-token limit. `cap_prompt` only bounded the first prompt.
- `is_oversize_rate_limit`: a LiteLLM 429 whose bucket is still full (`Remaining >= Current limit`) means the request
  alone is too big, so `is_transient_error` no longer retries it.
- **Breaking default:** `AGENT_TOTAL_TOKENS_LIMIT` lowered from `2,000,000` to `1,000,000` tokens per agent run.
- Pipeline-wide cumulative `RunUsage` ceilings (`PIPELINE_TOTAL_TOKENS_LIMIT`, default `8,000,000` tokens;
  `PIPELINE_REQUEST_LIMIT`, default `250` requests), `AgentRegistry.run_subagent()`, A2A delegation cycle detection,
  and per-parent child delegation concurrency (`MAX_CONCURRENT_CHILD_DELEGATIONS`, default `2`) (`BP-F10`, `BP-T4`,
  `BP-C2`): `OrgitrationPipeline`, `_GraphPipelineWrapper`, and `run_existing_code_pipeline` now share a cumulative
  `RunUsage` across all stages and retries (persisted on `PipelineState` across checkpoints), clamping each call's
  `UsageLimits` to the remaining pipeline budget and halting cleanly on `UsageLimitExceeded`.
- `core/sandbox.py` (`spawn_untrusted_subprocess`, `build_bwrap_command`, `probe_bwrap`, and `SANDBOX_BACKEND=auto|bwrap|none`
  setting): isolates untrusted build, lint, and test subprocesses (`execute_test_suite`, `verifier.py`, `run_go_build`,
  `run_go_vet`, and `validate_frontend_code`) inside a bubblewrap (`bwrap --unshare-all`) user, mount, PID, IPC, UTS,
  and network namespace with an empty tmpfs root (`/`), fresh `/proc` (hiding the MCP server's `/proc/<ppid>/environ`),
  read-only system/module-cache mounts, and network disabled during code compilation and test execution (`--share-net`
  permitted only during `go mod tidy`). `SANDBOX_BACKEND=bwrap` fails closed when `bwrap` is unavailable; `auto` probes
  once and falls back to sanitized-env + process-group isolation on hosts without unprivileged user namespaces.
- `create_http_app()` ASGI factory in `mcp_server.py` (now used by `Dockerfile` and `make serve`) serving Streamable
  HTTP at `/mcp`, a separated fail-closed admin FastMCP surface at `/mcp/admin` (`mcp_admin`, holding
  `approve_cto_gate`, `save_adr`, and `cancel_pipeline_run`), `/healthz`, and the legacy `/sse` + `/messages/` routes
  for zero-downtime LiteLLM cutover. `_MCPBearerAuthMiddleware` enforces constant-time Bearer authentication via
  `MCP_AUTH_TOKEN` on worker routes and requires `MCP_ADMIN_TOKEN` on `/mcp/admin` (returning `503` when unset and
  `403` if called with the worker token, so coding agents cannot self-approve CTO gates or overwrite ADRs).
- `SESSION_TRACE_ENABLED` setting (default `false`), recursive `session_recorder.redact_secrets()`, and
  `platform_metrics.estimate_cost_usd()` + `run_id` column (`BP-O1`–`BP-O5`, `BP-F11`): `AgentRegistry.register` now
  populates `agent.name` so `pydantic_ai` OTel GenAI spans carry `gen_ai.agent.name`, `AgentRegistry.run` and
  `telemetry.py` propagate `run_id` into `current_run_context` and `telemetry.jsonl`, `platform_metrics` records
  `run_id`, estimated `cost_usd`, and verdicts for `AgentAdvice.approved_to_proceed`, `TestRunReport.all_passed`, and
  `CostReport.over_budget`, and `tests/conftest.py` enforces `ALLOW_MODEL_REQUESTS = False` while isolating singleton
  `telemetry.jsonl` / `session_trace.jsonl` paths under `tmp_path`.
- Token-budget guardrail on the prompt of every agent run (`agent_prompt_token_budget`, default 60k tokens, with
  `agent_prompt_chars_per_token` as the character conversion; set either to 0 to disable). Enforced by `cap_prompt`
  in `core/adapters/agents.py`, the single call site of `Agent.run`, so every path that assembles input — MCP
  context enrichment, pipeline artifact dumps, tool output grown over a run — is covered instead of each needing
  its own limit. An oversized prompt is truncated in the middle, keeping 30% head and 70% tail (the task itself is
  appended last) with a `TRUNCATED` notice in the prompt and a `WARNING` in the log, rather than being passed to
  the model raw. Follow-up to the 555k-input-token `cto` run flagged as not addressed in #84; complements
  `agent_request_max_chars`, which only sees the caller's own text. Normal-sized runs are byte-for-byte unchanged.
- `docs/adr/0002-context-and-run-state-integrity.md` (**Status: Proposed**, awaiting human/CTO acceptance): records
  that the context layer's missing trust boundary, the absent token budget and the run-state integrity gaps have
  three different root causes, and that only the third is storage-shaped — so Turso must not be pointed at
  pgvector. Tickets AP-102 through AP-110. Of those, AP-110 is implemented in full by this change, and AP-102 and
  AP-105 in part — see the `### Fixed` entries below for exactly what remains open on each.
- `agent_usage_summary(days=7, agent="")` MCP tool and `platform_metrics.usage_summary`: a read-only per-agent summary
  (runs, success rate, p50/p95 duration, input/output tokens, verdict passed/failed, last failure time) so an
  operator or agent can answer "how often do agents succeed, how long, at what cost" without psql. Decisions: the
  query lives in `platform_metrics.py` and runs through `vector_db.with_connection` with bound parameters only;
  `days` is clamped to 1..90 rather than rejected, so a model's out-of-range guess still gets an answer; the tool is
  `async` (the pool work is bridged to the background loop) so it never blocks the MCP event loop; rows with NULL
  tokens (written before the provider recorded them) are reported as "n/a" / "only N of M runs", never as zeros;
  "no database" and "no rows" return distinct messages. `docs/observability.md` explains backends, env vars and
  verification, and the limit that only runs through `PydanticAIAgentProvider` are recorded.
- `agents/innovation_scout.py` (AP-81, ADR-0001 Platform Intelligence Layer): registered agent with a settings
  field (`innovation_scout_model`), tool category (`"innovation_scout": ["web", "search", "memory",
  "documentation"]`), and `run_innovation_scout` MCP tool. Its own tools search past ADRs (`search_existing_adrs`)
  and persist a draft ADR (`propose_adr`, status: proposed, id prefixed `draft-` so a draft can never overwrite
  an existing ADR) to the ADR store. Read-only with respect to the rest
  of the platform other than that one draft-write path; drafts are never auto-adopted — any follow-on
  implementation work still requires an explicit human/CTO approval through the existing CTO approval gate
  (`core/cto_gate.py`, `approve_cto_gate`), which this agent has no code path to bypass.
- `agents/sre_autopilot.py` (AP-83, ADR-0001 Platform Intelligence Layer): registered agent with a settings field
  (`sre_autopilot_model`), tool category (`"sre_autopilot": ["security", "validation", "memory"]`), and
  `run_sre_autopilot` MCP tool. Extends `core/healthcheck.py`'s checks to a repeatable health-scan path and adds
  `pipeline_jobs.list_interrupted_runs()` (stored in-flight runs last written before this process started, the ones
  `get_run` reports as interrupted, via a new `run_store.list_runs`). `core/sre_remediation.py` (pure, no I/O) classifies each detected issue
  against a literal v1 allowlist of exactly one action — auto-resuming an interrupted pipeline run via the
  existing `resume_pipeline_run` — and escalates everything else (startup-check failures) as an open
  `platform_findings` row instead of acting (once per open issue; a refused resume is reported as escalated). ADR-0001 also named "retry one stuck broker task" as an allowlisted
  action; dropped here because the event broker it targeted was removed from the codebase the same day (#60)
  before this ticket was picked up.
- `agents/qa_executor.py` (`qa_executor` agent, capability `qa_executor`/`test_execution`, `qa_executor_model` setting):
  runs test suites `test_gen` produced via `execute_test_suite` and returns a `TestRunReport` (pass/fail per
  acceptance-criterion id, coverage, unexecuted ids, `all_passed` derived in code),
  without writing or fixing tests itself. Part of the QA Engineer pipeline (KAN-482/KAN-483).
- `agents/observer.py` (AP-80, ADR-0001 Platform Intelligence Layer): registered agent with a settings field
  (`observer_model`), tool category (`"observer": ["memory", "search"]`), and `run_observer` MCP tool. Its own
  tools read `platform_metrics`/open `platform_findings` and deterministically detect regressions, flaky agents,
  and latency drift (`core/observer_analysis.py`, pure functions, no I/O), persisting each as an open
  `platform_findings` row via `save_finding`, skipping a finding whose kind and agent already have an open row so
  scheduled scans do not pile up duplicates. Read-only with respect to the rest of the platform.
- `core/models/core.py`: `Finding` (typed, versioned, requires a non-blank `file:line` or resource id `location`; severity is
  case-insensitive so a lowercase "critical" still reaches the gate),
  `TestRunReport`/`CriterionResult` (versioned test-execution report keyed by acceptance-criterion id, with
  `all_passed` derived from the results and any unexecuted ids), and `AgentAdvice.findings` — `AgentAdvice` now
  forces `approved_to_proceed=False` in code while any CRITICAL finding is open, closing the gap where
  `ArchitectureReviewCrew`'s CTO gate relied on the prompt alone (KAN-485, part of epic KAN-482).
- `AuditCrew`'s consolidation task (`core/pipeline/crewai/crews.py`) now outputs a JSON array of `Finding`
  objects instead of free-text markdown, and the bridge's new `_apply_findings` (`core/pipeline/crewai/bridge.py`)
  enforces the ADR rule in code: findings missing a `file:line`/resource id are dropped, and the whole batch is
  rejected (fail-closed, like the existing review/advice gates) if any other finding is invalid or a surviving
  finding is missing an owner or due date (KAN-491, part of epic KAN-482).
- `agents/product_strategist.py` (AP-82, ADR-0001 Platform Intelligence Layer): registered agent with a
  settings field (`product_strategist_model`), tool category (`"product_strategist": ["memory"]` —
  deliberately narrower than the ADR's literal `web, search, memory, documentation`: `documentation` grants
  `update_documentation`, a real filesystem write, and `a2a` would let it delegate to agents that write, either
  of which would contradict AP-82's "no direct writes to the repo" acceptance criterion), and `run_product_strategist` MCP tool. Fully read-only — its two tools (`recent_requirements`, backed
  by a new `run_store.recent_requirements()` read query over `pipeline_runs`, and `open_findings`, backed by the
  existing `platform_findings.list_findings()`) are its only inputs, and it has no write tool at all. Output is a
  `ProductStrategistReport` (proposals + narrative) — a written report for human/CTO review, never code or a
  ticket.
- `core/platform_metrics.py` (`platform_metrics` table) and `core/platform_findings.py` (`platform_findings` table,
  `save_finding`/`list_findings`): best-effort pgvector persistence for ADR-0001's Platform Intelligence Layer
  (AP-77), following `run_store.py`'s pattern (`enabled()` gated on `DATABASE_URL`, never raises). The MCP call path
  (`run_agent_by_name`) now also upserts a `platform_metrics` row per call, alongside the existing `telemetry.py`
  JSONL write, capturing a `passed`/`failed` verdict when the agent's output is a `QualityGateResult`/`ReviewResult`.
- `QaCrew` now runs qa_executor/go_test in a bounded fix loop (`settings.qa_max_fix_rounds`, default 2) instead
  of a single unconditional fix step: `qa_executor` reports a `TestRunReport` after every round, `go_test` is
  retried only on the failing/unexecuted criterion ids, and review's sign-off runs regardless but `state.approved`
  is forced false in code if the final report isn't `all_passed` with coverage at or above
  `settings.qa_min_coverage_percent` (default 80%), closing the gap where the retry was unbounded and ungated
  (KAN-487, part of epic KAN-482). `PipelineState.test_run_report` is the last parsed report, or None when
  `qa_executor`'s output never parsed; the bridge picks the staged runner by crew class, not by name.
- `AgentAdvice.adr_id`: approval also now forces `approved_to_proceed=False` in code while `adr_id` is empty, so
  the CTO gate can't approve a decision with no ADR to point at. `approve_cto_gate` (MCP tool) enforces the same
  rule for the human-approval path (`approved=true` requires `adr_id`), rejects `adr_content` given without an
  `adr_id` to save it under, and when `adr_content` is given, saves it under `adr_id` via `save_adr` in the same
  call instead of needing a second tool call — a `save_adr` failure is caught and returned as an error instead
  of silently leaving the approval marker unwritten with no explanation (KAN-489, epic KAN-482).
- `registry.run(name, prompt, deps=None, timeout_seconds=None, usage=None)`: the one guarded way to run an agent
  (tools attached, deps resolved, permit, timeout, transport retry, usage caps, `max_tokens`, Langfuse session tags,
  an `agent.run` span). `run_agent_by_name`, `modify_existing_code` and `plan_and_execute` all go through it; they
  used to call `Agent.run` directly and skipped every guard.
- Langfuse OTLP export (`core/observability.py`): with `LANGFUSE_HOST`, `LANGFUSE_PUBLIC_KEY` and
  `LANGFUSE_SECRET_KEY` set, the whole in-process span tree is exported to `{host}/api/public/otel`, tagged with
  `langfuse.session.id` = the run id; the httpx instrumentation's `traceparent` lets LiteLLM's generations attach
  under the agent span. Before this the agents pod (no Logfire token) dropped every in-process span.
- Every MCP agent call gets its own run id (`call_<hex>`), so its model calls are one Langfuse session; the
  `run_<agent>` tools take an optional `project` argument that scopes context retrieval to one seeded project.
- `core/verifier.py`: deterministic build, vet and test with the real Go toolchain (`verify_artifacts` for
  generated services, `verify_tree` for an existing codebase with the changes overlaid on a copy). The quality
  gate stage runs it before any model judges the code and feeds its report to the security, quality-gate and
  review agents; `modify_existing_code` does the same and retries on a failed build.
- Per-attempt checkpoints: `OrgitrationPipeline` saves `implementation.attempt<n>` after every implementation
  attempt and its gate, and a resume continues after the last saved attempt. The pipeline run id is the
  checkpoint id (`PipelineConfig.run_id`), so a resume continues its own run, not the project's newest file.
  Checkpoint files are named `{run_id}__{stage}.json`; files in the earlier `{uuid}_{stage}.json` form are
  renamed to the new form when the repository opens, so runs checkpointed by an older version still resume.
- `run_orchestration_pipeline(project_name, requirement, blueprint="new_feature", framework="")` runs any
  blueprint (LangGraph, CrewAI, AutoGen), and `project_name` is validated as a plain name at the MCP boundary
  and in `PipelineConfig` (it becomes a directory under the output, checkpoint and approval roots).
- Run status `waiting_cto_approval` while the CTO gate polls for a decision (`pipeline_jobs.set_run_status`).
- `ReviewResult` withdraws an approval whose `risk_level` is HIGH or CRITICAL or whose `security_score` is below
  70, and says so in `feedback`.
- Five agents: `critic` (checks an agent's claims against the evidence of its run; `CriticReport` with
  `unsupported_count`/`passed` derived in code), `api_contract` (OpenAPI/proto vs handlers and frontend types;
  `ContractReport`), `observability_engineer` (spans, RED metrics, slog, probes; emits alert rules and a review),
  `finops` (LiteLLM spend per model and key via the new `litellm_spend_report` tool; `CostReport` with the total
  computed in code) and `release_manager` (changelog fragment, version note, PR body with the `agent-ws` marker and
  the attribution line). Settings fields `critic_model`, `api_contract_model`, `observability_engineer_model`,
  `finops_model`, `release_manager_model`.
- Three CrewAI crews with blueprints: `crew_qa` (BA criteria → Go/Playwright tests → fixes → sign-off, keyed by
  criterion id), `crew_architecture_review` (BA, security, database and SRE findings merged by the CTO into an
  `AgentAdvice`, blocked while a CRITICAL finding is open) and `crew_audit` (secrets/OWASP, CI and container
  hardening, runtime findings consolidated into an owned, dated table).
- Configurable embedding provider for the vector store (`EMBEDDING_PROVIDER=local|litellm`, `EMBEDDING_MODEL`,
  `EMBEDDING_DIM`): `litellm` embeds through the proxy's `/embeddings` endpoint in one batched call. Switching the
  provider, model or dimension changes the vector space and requires re-seeding every collection; a dimension
  mismatch against an existing table raises `ConfigurationError` instead of inserting incompatible vectors.
- Hybrid retrieval (`RETRIEVAL_HYBRID`, default on): pgvector cosine candidates and Postgres full-text candidates
  (generated `content_tsv` column plus GIN index) fused with reciprocal rank fusion; optional `RERANK_MODEL`
  reorders them through the proxy's `/rerank` endpoint and falls back to the fused order on any error.
- Promptfoo cases for the pipeline agents `ba`, `cto`, `quality_gate`, `backend`, `service_engineer` and
  `critic` (none of the core agents had an eval); not yet run live.
- `tests/unit/test_review_fixes.py`: regression tests for every finding below (concurrent recorder spans, the
  guarded run path, shared delegation budgets, the review verdict, context scoping, the LangGraph thread id, plan
  data flow, project-name validation, Langfuse export, the verifier).
- Full-repository review remediation (2026-10-30). `MERGE_INTO_SERVER_TREE` setting (default false) and
  `core/pipeline/crewai/approval.py`, `utils.rotate_log` / `utils.kill_and_reap`, `limits.run_blocking_with_permit`,
  `context_engine.astore_artifact_contexts`, `vector_db.async_search_domains` and `platform_metrics.verdict_of` /
  `token_counts` as the shared pieces the fixes below use. `pipeline_runs` gains `blueprint`, `framework` and
  `resume_attempts` columns plus an index (added with `ALTER TABLE ... IF NOT EXISTS`, so existing tables upgrade on
  first use), and `platform_metrics` gains indexes on `(agent, created_at)` and `created_at`.

### Changed
- `sre` prompt describes the stack the platform runs (k3s on OCI arm64 and Hetzner x86_64, Terraform via
  Atlantis, Helm via ArgoCD, SOPS secrets, self-hosted Prometheus/Loki/Grafana) instead of Crossplane and
  multi-region failover, which the platform does not use, and no longer tells the agent to rotate credentials itself (#128).
- `database` and `devops` prompts no longer require a `query_history` call before any work (it only sees entries
  logged earlier in the same run, so a first attempt always got nothing) or a `log_activity` call after every step;
  they lose the `documentation` tool category (`update_documentation`, the PDF reader), since their docs belong in
  the returned Artifact. About 500 characters of tool schema less per request each.
- Bump the org PR review wrapper pin to badger-pr-review@8730857 (cx33/nbg1 VM defaults and the opt-in `ORG_REVIEW_RUNNER_POOL` shared runner pool) (#117).
- `RETRIEVAL_MAX_DISTANCE` now defaults to `0.70` (was `0.85`), calibrated on the production vector database: at 0.85 the floor dropped nothing on real queries and let unrelated snippets (alerting docs, forecasts) into agent context; at 0.70 no relevant hit found was lost (#116).
- A pipeline run cut off by a restart is now stored as `interrupted` in its `pipeline_runs` row the first time a
  status poll or the autopilot scan finds it, instead of the row saying `running` forever while only the API reported
  `interrupted`. The write is compare-and-set (same attempt, still in flight, last written before this process
  started), so it never overwrites a resumed run, and a run that was in fact alive elsewhere puts its own status back
  on its next write (ADR 0002, AP-108). The README's tool-visibility note no longer names the retired `crypto_oracle`.
- `frontend` and `test_eng` no longer pay twice for code their private writer agents generate. `create_component`,
  `generate_test_suite` and `generate_go_table_driven_tests` store the code as a draft for the run and tell the model
  it may set a file's content to `@draft:<id>`; an output validator (`core/drafts.py`) swaps the reference for the
  stored code before the Artifact leaves the agent, and an unknown id makes the model retry with the full content.
  The caller used to re-emit every generated file verbatim as output tokens.
- The local repository guidelines (`AGENTS.md`, `CODING_STANDARDS.md`, every `adrs/*.md`) that the BA, advisory and
  implementation stages put into their prompts are capped by `WORKSPACE_GUIDELINES_MAX_CHARS` (20,000; 0 disables).
  Past it the text is cut with a marker that names every file left out, each ADR by name, instead of every file being included whole
  until the prompt budget truncates the middle of the prompt (ADR 0002, AP-106).
- Search queries are embedded once: `vector_db` keeps the last 128 query embeddings, keyed by a SHA-256 of provider,
  model and text (no request text is held). The advisory stage embedded the same stories twice (CTO and UX retrieval),
  and with `EMBEDDING_PROVIDER=litellm` each was a gateway round trip.
- The `security` prompt gets the `review` agent's scope rules (judge only the submitted artifact; never fail it for
  files that are not visible; retrieved context may describe other projects), per-kind checks for Terraform,
  Helm/Kubernetes and CI configuration, Go-only checks marked as such, and an `Exploit scenario:` requirement for every
  finding. `quality_gate` applies its style checks per language instead of Go rules "on every artifact". New eval cases:
  a clean Terraform change passes `security`, plain Python is not judged by Go rules in `quality_gate`.
- The `ux` agent returns `UXAdvice` (`recommendations`, `bottlenecks_identified`) instead of the CTO's `AgentAdvice`,
  whose `adr_id`, `approved_to_proceed`, constraints and findings meant nothing for UX, cost about 600 schema tokens per
  request, and recorded every UX run as a failed verdict in `platform_metrics`.
- `review` and `security` get the secret scan in their instructions (`secret_scan_note`), run in code on the request,
  instead of a `scan_for_secrets` tool the model had to feed the whole artifact back into. They, and `quality_gate`,
  no longer get the memory tools (`log_activity` / `query_history`) or `search_pattern_in_content`; on the deployed
  server, where the workspace is empty, `review` and `security` now run with no tools at all.
- `search_duckduckgo` and `get_current_datetime` are no longer in the `search` (code search) category, so `cto`,
  `security`, `test_eng` and `service_engineer` stop getting web search.
- The context prepended to `run_<agent>` requests is headed as possibly relevant, retrieved by similarity and possibly
  about another project, instead of "Relevant Architecture Context".
- CI cancels a PR's in-progress `CI` and `Changelog` runs when a newer commit is pushed, and every CI job has a timeout.
- `image-smoke` skips its build on a PR that changes none of `Dockerfile`, `requirements.lock`, `pyproject.toml`,
  `README.md` or `src/`; on main it still always runs.
- `docker.yml` builds the arm64 image on a native `ubuntu-24.04-arm` runner instead of under QEMU on x86 (a rebuild of
  the dependency layer took ~14 minutes there).
- The existing-code pipeline's two gate-outcome handlers (`_apply_quality_gate_outcome`, `_apply_review_outcome` in
  `core/existing_code_handler.py`) now share one `_apply_gate_outcome` helper that does the exception check, duration
  handling and stage-event recording once, with each gate supplying only its result-field assignment and verdict. No
  behaviour change; a new gate gets the same recording semantics for free.
- `uv sync --extra vector` (i.e. `make install`) now installs the CPU-only build of `torch` instead of the default
  PyPI CUDA build. `pyproject.toml` gains an explicit `[[tool.uv.index]]` for `https://download.pytorch.org/whl/cpu`
  with `[tool.uv.sources]` mapping `torch` to it, and declares `torch>=2.14,<2.15` directly in the `vector` extra
  (uv sources only apply to the project's own declared dependencies, so the index pin is a no-op without it). The cap
  is deliberately the 2.14 series rather than `<3.0`: with an open cap `uv lock` re-resolved torch to `2.15.0+cpu`,
  which would also have bumped torch in the deployed `requirements.lock`; widen it when upgrading torch deliberately.
  This extends to `uv sync` the intent `requirements-cpu.in` already encodes for the Docker path: the default wheel
  drags in ~5-6 GB of `nvidia-*`/`triton` CUDA libraries that no deployment target uses. The dev venv drops from
  6316 MB to 1705 MB and contains no `nvidia-*`/`triton` packages. No new dependency: `torch` was already installed,
  just the CUDA build. The Docker path is unchanged -- it installs from the already CPU-pinned `requirements.lock`.
  Caveat: the PyTorch CPU index ships no macOS x86_64 wheel, so an Intel-Mac contributor cannot install the `vector`
  extra; CI (`ubuntu-latest`, py3.11/3.12), the `linux/arm64` image and Apple-silicon Macs are all covered.
- `run_<agent>` MCP tools return a short explanation instead of a bare `[]` when a list-valued agent finds nothing (the
  BA agent for a request with no requirement, such as a ping): `[]` looked like a failure and said nothing about why.
  Decision: change the tool result, not the BA output type, because `BAStage`, the crew bridge and the pipeline consume
  a plain `list[UserStory]` and are unaffected. Trade-off: for that one case the result is text, not a JSON array, so
  a client that always parses `run_ba` output as JSON must handle it; every non-empty result is unchanged.
- Missing telemetry configuration is now loud. `configure_observability` logs at WARNING (was INFO) when neither
  Langfuse keys nor a Logfire token is set, and `healthcheck.validate_telemetry` (part of `run_startup_checks`, so
  also `sre_autopilot`) reports "no telemetry backend configured". Why: the deployed pod ran with neither, the
  INFO line was never seen, and the Logfire project stayed empty. An explicit `OTEL_SDK_DISABLED=true` is treated as
  a decision and not reported, to avoid `sre_autopilot` escalating an intentional setting.
- `ba` and `review` prompts recalibrated after a live test of the deployed service (calibration PR, eval not yet run).
  Why: one request (a Go `GET /healthz`) produced six stories and six events (including `health.ReadinessCheckFailed`,
  which the agent itself called an anti-pattern), and a 9-line handler was rejected as HIGH risk with score 28.
  `ba`: asks for the fewest stories that cover the request (default one, cap two for a single capability, about five
  for several; failure paths are Gherkin scenarios, not stories), makes events optional (an empty `event_triggers`
  is valid for probes, queries and UI changes, and failures and probes are not domain events), and tells the agent
  that tools, workspace and retrieved context describe the platform rather than the target, so it must not block or
  mark a story provisional because the target service is not visible. `UserStory` gains `open_questions` and
  `assumptions` (default empty, so stored stories and every consumer keep working) so the agent no longer refers to
  flags that exist nowhere in its output. Decision: fields on the story rather than a wrapper output type, because
  `BAStage`, the crew bridge and the MCP tool all consume a plain `list[UserStory]`.
  `review`: reviews only the submitted artifact, runs only the checks for its kind and lists skipped checks in the new
  `ReviewResult.not_applicable` (default empty) instead of failing them, no longer rejects for provenance or a missing
  workspace, takes the stated purpose (readiness versus liveness) from the request, and states that net/http recovers
  handler panics. Every finding needs a concrete failure scenario, and severity, `risk_level` and `security_score`
  have defined bands so three minor findings on a short handler land in the 70s or 80s, not HIGH/28. Decision:
  `ReviewCriteria` defaults to no blueprint and non-strict, so a direct review makes no gRPC/CloudEvents/hexagonal
  demands; the pipeline's `QualityGateStage` now passes `REVIEW_BLUEPRINT_SUMMARY` and `strict=True` explicitly, so
  pipeline reviews keep their previous conformance behaviour. The approval rule (risk below HIGH, score at least 70)
  and the `approved`/`feedback` fields used by `quality_gate_stage`, the crew bridge and verdict extraction are
  unchanged. Evidence so far: unit tests only; the new promptfoo cases (`ba` and `review` health-endpoint cases)
  are written but unexecuted, so whether the prompts behave better is unverified until `make eval` runs.
- `context_engine.retrieve_context` is `async`, takes `project`, caps the query at 1,000 characters (the embedding
  model reads about 256 word pieces) and never returns the store's own unavailability notice as a snippet. The
  stages query with the requirement and story titles, not the artifact dump, and pass `config.project`.
- The quality gate stage reviews artifacts in batches that fit the 80k-character prompt budget instead of
  truncating the dump and judging what was left; the SRE agent receives the requirement, stories, services and
  CTO advice (it used to get a fixed one-line prompt); structural validation and verification run first.
- `OrgitrationPipeline.execute` returns the final `PipelineState` and stops after BA when there are no stories
  and after advisory when the CTO did not approve (`failure_report` says why). `pipeline_jobs` derives the status
  from that state: `completed` only when approved, `failed` with the reason otherwise. It used to report
  `completed` whenever `execute()` returned.
- `PipelineState.cto_approved` defaults to `False`, and the LangGraph `route_after_advisory` also stops on
  `errors`, so a crashed advisory stage no longer proceeds to implementation.
- `_GraphPipelineWrapper.execute` passes `configurable.thread_id` (the run id); a graph compiled with a
  checkpointer (`resume=True`) used to raise.
- The implementation stage runs each story's tests against every source file of the story (a suite that touches
  two files compiles now), treats a suite that could not run (toolchain, module setup, timeout) as a failure
  instead of a pass, re-runs the frontend and database agents on a retry after a gate rejection (only the backend
  after a test failure), and orders every prompt with the run-wide blocks first (repository context, local
  guidelines, CTO advice) and the story last so a provider-side prefix cache can reuse them.
- `execute_test_suite` is built on `run_test_suite(files, test_files) -> TestRunResult` (`passed`, `output`,
  `error`); the tool keeps its string contract.
- `SessionRecorder.record_span` yields its own record (`RecordingSpan`) instead of sharing one `_current` slot:
  concurrent spans (advisory, per-story implementation) used to overwrite each other and lose records.
- `delegate_to_agent` passes the caller's `usage` through `instrumented_query` and `registry.query`, so a
  delegation tree spends one run's caps instead of a fresh 40 requests and 2M tokens per node.
- `review`, `security` and `quality_gate` lose the `a2a` tool category: a verifier cannot delegate to the agent
  it judges.
- `plan_and_execute` appends the results of a task's dependencies to its prompt and skips a task whose
  dependency failed; the planner runs through `registry.run`.
- The sandbox root for model-driven file tools is a context variable (`core/utils.py::sandbox_root_var`) set by
  `run_existing_code_pipeline` for its own task; the process-wide `ORCHESTRATION_CODEBASE_ROOT` is only the
  server default. Two concurrent pipelines on different codebases no longer share or widen each other's root.
- `modify_existing_code` writes the changed files and tests under `generated-app/<codebase>/<run>/` and reports
  the path and the verification result; the files used to be discarded after the summary. An approved review's
  remarks are no longer appended to the errors the next attempt is told to fix.
- `_sync_memory_after_pipeline` only runs with `MEMORY_BRIDGE_SYNC=true` (default off): it wrote activity logs
  into every Claude Code agent's memory directory on the workstation after each run.
- `core/limits.py::run_model_settings` sends `max_tokens` (`AGENT_MAX_OUTPUT_TOKENS`, 16384) with every call and
  the Langfuse session tags inside a run; `factory._make_chat_model` gives the OpenAI client a per-request httpx
  timeout (`AGENT_HTTP_TIMEOUT_SECONDS`, 300 s, connect 10 s).
- The JSONL telemetry line is written once per call, by the provider; `instrumented_query` and
  `run_agent_by_name` no longer write a second one (`live_trace` double-counted every pipeline call).
- `PipelineConfig` adopts the blueprint's framework when none is given (a `crewai` blueprint used to build the
  legacy pipeline). Checkpoint files are named `<run_id>__<stage>.json` (run ids may contain `_`); the old
  single-underscore UUID files are still read.
- CrewAI bridge: pydantic_ai tools are actually bridged (the toolset dict was iterated by key), `RunContext` tools
  are skipped, async tools run correctly, and the CrewAI LLM is built as `openai/<model>` against the LiteLLM proxy
  instead of a bare model name the litellm SDK rejects. Every crew takes the `PipelineState` (`ResearchCrew` and
  `SecurityReviewCrew` expected strings), hierarchical crews set a `manager_llm`, and the review gate parses a
  `ReviewResult` JSON verdict instead of substring-matching "approved" (which approved "not approved").
  A crew's artifact tasks merge into one artifact per owner (a later task's files replace the same paths), and
  bridged tool calls share one bounded thread pool instead of starting a pool per call.
- Local sentence-transformers embedding runs in a worker thread in the async paths; `vector_db.search` returns
  `[]` (with a logged warning) when the vector extras are missing, instead of an explanatory string that callers
  pasted into prompts.
- `.env.example`, README and `.ai/guidance/architecture.md` describe the Langfuse export, the run guards, the
  verifier, the per-attempt checkpoints, the honest run status and the new settings.
- **Blueprints now run only their own stages (review finding 3).** `build_default_pipeline` registered all four
  stages whatever the blueprint said, so `quick_backend`, `docs_update` and `security_review` ran BA and the CTO gate
  too. Decision: honour `stages` in the legacy pipeline; a blueprint without BA implements the requirement as one
  story (`US-001`) because the implementation stage cannot run on zero stories; a gate-only blueprint now really runs
  its gate (it was skipped as "handled in the retry loop"). Not changed: the LangGraph graph is still fixed, and
  an unknown or stage-less blueprint now raises instead of registering every stage (fail closed: a typo would have
  run the full SDLC, CTO gate included). `composite` is still the same graph as `langgraph` (no CrewAI implementation step exists to wire in), which is a
  known gap and not a fix.
- **A CTO decision marker answers one gate (finding 1).** `.cto_approved` is deleted once the gate reads it. Decision:
  consume rather than scope by run id, because `approve_cto_gate` is keyed by project name and an operator who
  `touch`es the file has no run id to give; consuming keeps pre-approval working for exactly one run. A rejection
  likewise stops one run, not the project forever. `ORCHESTRATION_CTO_OVERRIDE` now needs a true value
  (`1/true/yes/on`): `false` and `0` used to bypass the gate.
- **The three quality gates run side by side (performance).** Security, quality-gate and review are independent, so
  their latency is no longer the sum of the three; the first rejection in the old order is reported. Trade-off
  accepted: a rejection no longer saves the calls of the gates after it. Retrieval is also done once per gate and
  run instead of once per batch.
- **Context retrieval embeds the request once and searches its domains concurrently, then takes the best of each
  domain round-robin.** Concatenating the domains let the first one fill `top_k` and discarded the rest after paying
  for them. The never-seeded `dependencies` domain is dropped from `AGENT_CONTEXT_DOMAINS`. Retrieval failures log
  at WARNING (they were DEBUG, so a dimension mismatch looked like "no context").
- **Lexical search ORs the query words** (`to_tsquery`) instead of `plainto_tsquery`, which ANDs every word and so
  matched nothing for request-length queries. New tables get an HNSW index instead of ivfflat built on an empty table
  (no training data, poor recall until rebuilt); the old index is dropped when HNSW is created, and pgvector without
  HNSW falls back to ivfflat. Documents are inserted in one transaction with `executemany`.
- **`platform_metrics` rows are written by the agent provider, once per agent run, with tokens and verdict.** They
  were written only for `run_<agent>` MCP calls and never carried token counts, so the `observer` agent saw a
  fraction of the traffic. Consequence: delegated and pipeline runs now add rows, so absolute counts rise.
- **Blocking work is off the event loop.** `search_adrs`, `save_adr`, `query_context`, `seed_project_context`,
  `sync_memory` and `memory_bridge_status` stay plain functions but are registered as async tools that run in a
  worker thread (FastMCP runs sync tools inline, stalling every request and background run); `approve_cto_gate`,
  the merge stage (file writes and a single batched index call) and URL/PDF ingestion do the same.
- **Merge stage indexes with stable ids** (`merge:<project>:<path>`, body capped at 4,000 characters) so a file
  merged again replaces its row instead of adding a duplicate each run, and it refuses to merge into the server's own
  working directory unless `MERGE_INTO_SERVER_TREE=true` (the `default` project's target root is `.`).
- **Crew and group-chat runs report a real status.** `ResearchCrew`, `AuditCrew`, `ArchitectureReviewCrew` and the
  AutoGen chats never set `approved`, so a finished run was reported as "failed: finished without approval". They are
  now approved when they end without errors (the architecture review also needs the CTO's approval); crews with a
  verdict or test gate still take it from that.
- **A timed-out CrewAI/AutoGen thread keeps its LLM permit until it ends** (`run_blocking_with_permit`): a thread
  cannot be stopped, so releasing the permit at the timeout let the concurrency limit be exceeded.
- **Logs are pruned.** Rotated `telemetry.jsonl` and `session_trace.jsonl` archives were never deleted; the newest 5
  are kept.
- `fetch_url` reads at most 2 MB of a response instead of loading the whole body before truncating it. Go test runs
  pass `-count=1`, and the vitest path is skipped (it has no `package.json`, so it always failed the story).
- The `pipeline.background_run` span and `delegate_to_orchestration_agent` calls now carry the run id as the Langfuse
  session; CrewAI and AutoGen runs use the run's own id instead of a fresh `run-xxxx`.

### Fixed
- A resumed legacy pipeline run whose CTO gate had timed out asks the gate again, reusing the checkpointed advisory
  results; it used to reload the blocked checkpoint and stop at once, although the failure said "resume_pipeline_run
  asks again". A human rejection stays a rejection on resume.
- A vector write that stores nothing (no `DATABASE_URL`, a missing extra) raises instead of logging a warning:
  `save_adr` returned "Saved ADR ... successfully" and `approve_cto_gate` approved a run citing an ADR that was never
  stored. `save_adr` now answers `ERROR: ADR <id> was not saved (...)`, which keeps the gate unapproved.
- Untrusted `go build`, `go vet`, `go test`, ESLint/vue-tsc and `rg` processes are killed and reaped when the tool
  call is cancelled (agent timeout or client disconnect), not only on their own timeout
  (`utils.communicate_or_kill`).
- Give the synthetic QA reproducer time for a cold Go test while retaining the 30-second advisory deadline.
- `validate_frontend_code` rejected every component: ESLint 9 has no default config and cannot parse `.vue` files
  alone, and `vue-tsc` on a bare file had no DOM/ES libs and no `vue` types. It now writes a flat ESLint config
  (`eslint-plugin-vue` essential + `typescript-eslint`) and a strict `tsconfig.json` next to the component and links
  the toolchain's `node_modules`; the image installs `eslint-plugin-vue`, `typescript-eslint` and `vue`, pinned.
  The type check also runs when lint passes (a clean lint returned `SUCCESS` unchecked). With no toolchain it
  returns `VALIDATION UNAVAILABLE`, and the frontend prompt returns the files then instead of an empty "blocked"
  artifact, which is what a live eval got on 2026-12-29. `image-smoke` checks a valid and a broken component. The tsconfig path is computed against the resolved
  temp dir (macOS `/var` -> `/private/var` made vue-tsc find no input).
- The planner is told which capabilities exist (grouped by agent, read from the registry, without its own `plan` /
  `planning`), and an output validator sends back a plan that `plan_and_execute` could not run: an unknown or
  planner capability, a blank or repeated task id, or a dependency that is missing, on itself or circular
  (`core/planning.plan_problems`). Before, the prompt named no capabilities, so invented ones failed only when their
  task ran, after the earlier tasks had spent their tokens, and a bad dependency left the plan stuck.
- `create_http_app()` gives each app its own Streamable HTTP session managers. FastMCP keeps one per server and its `run()` works only once, so a second app in the same process failed at startup with "can only be called once per instance". That made `test_http_app_auth_and_admin_isolation` fail whenever another test had built the app first (sequential `pytest tests`, as the nightly QA runs it). Each app's lifespan runs the managers its own routes use. New tests `test_create_http_app_can_start_more_than_once` and `test_two_apps_built_before_either_starts_each_serve_mcp` (#126).
- A pipeline run cut off by a server shutdown (a rollout or a pod deletion) is stored as `interrupted`, not
  `cancelled`, so `sre_autopilot` resumes it from its checkpoints. Only `cancel_pipeline_run` (new
  `pipeline_jobs.cancel_run`) ends a run as `cancelled`. Found by the live AP-36 restart check.
- CTO gate (AP-109): a timeout with no decision was reported as a rejection, and an answer was deleted from its
  marker before it was saved anywhere, so a crash or restart before the advisory checkpoint lost it and the resumed
  run asked again. The poller now returns no decision on a timeout and the run fails as "timed out"; a consumed
  answer is saved as `.cto_decision.<run_id>` before the marker is deleted and is reused on resume; and how the gate
  was passed, including `ORCHESTRATION_CTO_OVERRIDE`, is kept in `advisory_results["cto_gate"]` and in the stage
  events.
- The coding pipeline wrote its artifacts to `./generated-app` under the working directory and ignored
  `OUTPUT_DIR`, which the CTO gate markers and `run_existing_code` already honoured. In the cluster that put them on
  the pod's own disk instead of the state volume. `PipelineConfig.output_dir()` now defaults to `OUTPUT_DIR`, and the
  completion messages name the real directory. Found by rehearsing the AP-36 kill-and-resume check locally.
- `test_a_mixed_load_completes_and_leaks_nothing` failed now and then in CI: its 0.05 s timeout left a healthy 10 ms
  fake run too little room on a busy runner, so a healthy call timed out. The timeout is now 0.25 s.
- `TestExistingCodePipelineIntegration` failed when run alone or after the registration test cleared the registry on
  the same xdist worker (`Agent 'service_engineer' not registered`), because `registry.run` checks registration before
  the patched `get()`. The class now registers the agents itself.
- A Turso adapter whose schema setup failed kept its reference to the shared `state.db` connection, so the file
  stayed open for the life of the process; it now gives it back. The last reference also closes the connection
  under the registry lock, so a concurrent open of the same file cannot reuse it mid-close (review follow-ups on #119).
- Turso adapters on the same `state.db` (checkpoint repository, stage-event recorder, and now the LangGraph saver)
  each opened their own pyturso connection. pyturso does not wait on a lock: a write on one connection while another
  holds a transaction fails at once with `database is locked` (reproduced). `core/adapters/turso_db.py` now hands out
  one connection and lock per file for the whole process, reference-counted so one adapter's `close()` does not
  close the file under the others. `state_db_path` now joins the project name with `safe_path_join`, so a name
  with `..` or an absolute path raises `PathTraversalError` instead of opening a database outside `CHECKPOINT_DIR`.
- The Turso tests never ran in CI: the test job did not install the `turso` extra, so `importorskip("turso")` skipped
  them, and `test_stage_events.py` had gone stale (gate stubs missing the `verification` argument, and the real
  `go build` verifier running on the stub's code). The CI test job and `make install` now install `turso`, and
  the test stubs the verifier and expects its `verifier` event, and writes its artifacts under `tmp_path` instead of
  `./generated-app` (now gitignored).
- `make eval`: every case after an agent's first failed at once with "Connection error". promptfoo runs each
  `call_api` in a new event loop, and the agent's model client kept connections bound to the first one
  (`Event loop is closed`). `evals/provider.py` now runs all agent work on one long-lived loop. Found by the
  2026-12-26 live run, which also gave `backend` a 900 s promptfoo timeout (`config.timeout_seconds` sets the agent's
  own), gave the `llm-rubric` grader a `rubricPrompt` that spells out the one JSON object promptfoo parses, sends
  `ba`'s `list[UserStory]` (and any other non-string output) as JSON instead of a Python repr, and dropped the `review` readiness case's demand for a
  Content-Type finding (net/http sets it from the body). `cto` gets a 420 s agent timeout, and the `backend` placeholder
  check matches TODO as a whole word (`centsToDollars` contains "toDo").
- Generated code reaches the security, quality and review gates inside a delimiter it cannot forge
  (`utils.untrusted_block`): a tag with a random per-call name, preceded by a note that its content is data, never
  instructions. Before, the files were pasted straight into the prompt, so a generated file could end the code
  section itself and write a verdict for the gate to follow (ADR 0002, AP-105; the truncation half shipped earlier). The output of a failed build or test check, which the
  generated code itself can print, is wrapped the same way in the verification report.
- A pipeline run's stored row can no longer be overwritten by a task from an earlier attempt. Each submit carries an
  `attempt` one higher than the stored row's (`resume_pipeline_run` claims the next one), and `run_store.save_run`
  refuses a write from an older attempt and logs it, so a task that outlived a resume elsewhere cannot put a stale
  `running` or `failed` back over the resumed run (ADR 0002, AP-108).
- `save_adr` (and `approve_cto_gate` with `adr_content`) stored an ADR as one unchunked row with no project and no
  status: the embedding model only sees about the first 1 KB, so a long ADR was found by its opening alone, and
  project-scoped retrieval never returned it. It is now chunked like seeded files, tagged `status: accepted` and
  with the project (`approve_cto_gate` passes its `project_name`), and a re-save replaces every chunk the ADR had
  in one transaction (`vector_db.replace_document_set`, serialised per document set with an advisory lock) instead
  of leaving stale ones. Row ids and the replaced set carry the project, so two projects' `ADR-0001` no longer
  overwrite each other (ADR 0002, AP-102/AP-104).
- Agent runs started by the pipeline stages (which call `PydanticAIAgentProvider.run_agent` directly, not
  `registry.run`) had no per-run child semaphore, so their delegation fan-out was unbounded: the children run under the
  parent's LLM permit. The provider now sets one (`MAX_CONCURRENT_CHILD_DELEGATIONS`) when the run has none.
- `LITELLM_ENV=cloud` with no `LITELLM_BASE_URL` or `LITELLM_CLOUD_URL` sent requests, and the key, to a made-up
  default host (`https://litellm-proxy.run.app`); `LITELLM_CLOUD_URL` now defaults to empty and model creation raises
  `ConfigurationError` instead. `.gitignore` covers the temporary files a failed `make lock-check` leaves.
- Shared tools without a docstring (`scan_for_secrets`, the `validate_*` tools, `parse_go_ast`, the package-version
  checks) reached the model with an empty description; `apply_tools` now passes the registered description.
- The pipeline's advisory stage judged the CTO against a hard-coded org context and the implementation stage built
  `ProjectState` from literals; both now use the `ORG_*` settings, as direct `run_cto` / `run_backend` calls do.
- The UX agent's `bottlenecks_identified` were dropped before the frontend agent saw the UX guidelines.
- The secret scanner's `jwt_token` and connection-string patterns took quadratic time on a long line of repeated
  prefixes (about 1s per 60k characters each); they now start only at a token boundary or bound the user and password.
- `redact_secrets` no longer takes quadratic time on long text without whitespace: the DSN pattern rescanned every long
  word to its end, so redacting a 100k-character prompt took ~10s (now ~1ms). It now starts only where a run of scheme
  characters begins and scans it once (possessive quantifiers), and redacts exactly what the old pattern did.
- Two tests that passed only when an earlier test had registered the agents now register them themselves.
- `platform_metrics` stored 0 input, output and cached tokens (and $0 cost) for every run on a reasoning model since late
  November: pydantic-ai 1.61 drops a response's whole usage when genai-prices returns a field it does not know, and
  genai-prices 0.1.x returns `output_reasoning_tokens` for GLM 5.3 behind `deepseek-v4-pro`. `genai-prices` is now
  pinned `>=0.0.62,<0.1`, the bound later pydantic-ai 1.x releases use; LiteLLM's spend logs had the real counts all along.
- The "AI recent context" workflow failed on every merge since 2026-12-01 because `main`'s branch protection rejects its bot push (required status checks). It now writes `.ai/recent_context.md` to an unprotected `ai-recent-context` branch, read with `make recent-context`, and reconciles the last 10 commits of `main` on each run (or more via `workflow_dispatch`), so the missed PRs are recorded and a failed run is caught up by a later run within 10 merges (beyond that, dispatch with a larger `commits`); entries are kept in merge order, so a backfilled older PR goes below newer ones. The file on `main` now only points there.
- The history cap also cuts long string arguments of old tool calls to 1,000 characters (fixed size, JSON kept valid).
  Tools such as `scan_for_secrets(content)` made the model write a whole artifact out as an argument, and that copy was
  resent on every later request: only tool results were ever shrunk.
- Tool results sized for the request budget: shared `read_file` returns 48,000 characters per call with an `offset`
  parameter for the next page (was 256 KB, about 64k tokens); `fetch_url` returns at most 40,000 characters (was
  500,000, about 125k tokens); `list_dir`, `search_codebase` and `search_files` list at most 200 entries (`list_dir` takes an `offset` for the next page, so a large directory stays fully listable).
- **Changed default cost rates:** `COST_DEFAULT_INPUT_PER_1M_USD` 0.27 -> 1.32 and `COST_DEFAULT_OUTPUT_PER_1M_USD`
  1.10 -> 3.96 (DeepSeek V4 Pro peak list prices; the old values were V3 rates). New
  `COST_DEFAULT_CACHED_INPUT_PER_1M_USD` (0.044) and `COST_SUBAGENT_CACHED_INPUT_PER_1M_USD`; platform_metrics records
  `cached_input_tokens` (input served from the prefix cache) per run, prices it at the cached rate, and
  `agent_usage_summary` shows it. `cost_usd` is stored at write time, so rows written before this change keep the old
  V3 prices and are not comparable with new rows in cost totals.
- The MCP library's per-request INFO log ("Processing request of type ListToolsRequest") is silenced; LiteLLM's tool
  listing filled the pod log.
- `delegate_to_orchestration_agent` applies the `AGENT_REQUEST_MAX_CHARS` mispaste guard that `run_<agent>` has.
- The local embedding model is loaded once under concurrent first requests, and LiteLLM embedding and rerank calls
  reuse one HTTP client per event loop instead of opening a connection per call.
- The history cap now cuts old tool results to fixed sizes (2,000, then 500 characters) instead of "just enough to
  fit". The just-enough cut changed on every request, rewriting an early message and defeating DeepSeek's prefix cache
  (a cache hit costs about 1/30 of a miss) for the rest of every long run.
- Delegated runs (`delegate_to_agent`, `run_subagent`) no longer count tokens twice. They share their caller's usage
  object, which `result.usage()` returns whole, so each child's platform_metrics row repeated the caller's tokens and
  the pipeline budget added the child's share on top of the caller's. A per-run wrapper around the agent's model now
  counts the requests that run makes itself; each row and the pipeline budget take exactly that, so the totals hold
  when delegated runs nest or run in parallel, when a child fails after some requests, and when a parent fails after
  its child succeeded.
- A run cancelled through an anyio cancel scope (an MCP client that disconnected or timed out) now writes its
  platform_metrics row and telemetry line: both writes are shielded from cancellation.
- Market, news and weather tools from the retired personal agents are no longer attached to SDLC agents (they were
  registered under `search`, `web` and `planning`; they are now under `finance`, `pricing`, `news` and `travel`, so a
  custom agent that wants them must list those categories). `read_file`, `list_dir`, `search_codebase` and `search_files` are
  hidden from the model while the sandbox root is empty, as it is on the deployed server.
- Use pinned Docker Official Images from ECR Public and the builtin Docker builder so image smoke tests do not depend on Docker Hub credentials or evictable mirror caches. (#95).
- **Hidden `AsyncOpenAI(max_retries=2)` 3x retry amplification, unguarded private sub-agents, and retired CrewAI /
  AutoGen / `composite` bridges (`BP-F4`, `BP-F10`, `BP-F12`, `F-FRM-01`, `F-FRM-02`).** `models/factory.py` now
  passes an explicit `AsyncOpenAI(..., max_retries=0)` client to `OpenAIProvider` and `DeepSeekProvider` so timeouts
  are never retried by the SDK; `_component_writer` (`frontend.py`), `_test_writer` / `_go_test_writer` (`test_eng.py`),
  and `BridgeAgent.run` (`agy_bridge/bridge_agent.py`) now execute through `PydanticAIAgentProvider.run_agent` instead
  of calling `Agent.run` directly; `delegate_to_agent` blocks A2A cycles (`visited_agents`) and bounds parallel child
  fan-out per parent; and the CrewAI, AutoGen, and `composite` pipeline engines (which bypassed `UsageLimits`, OTel
  GenAI spans, `@agent.instructions`, and checkpoints) are retired in favour of `OrgitrationPipeline` and `LangGraph`.
- Session trace review follow-ups: `record_tool_call` is now a no-op when `SESSION_TRACE_ENABLED` is off (no record
  building or redaction on the hot tool path), `estimate_cost_usd` logs once per agent with no `<agent>_model` setting
  instead of silently billing it at the default rate, and `redact_secrets` documents that it is best-effort.
- **Same-UID subprocess exposure, writable `/opt/pydantic-agents`, Go 1.24/1.26 drift, and live `npx` downloads (`BP-T3`,
  `BP-S2`, `F-SEC-01`, `F-TOL-02`).** `Dockerfile` now installs `bubblewrap`, bumps the Go toolchain stage from
  `golang:1.24-bookworm` to `golang:1.26-bookworm` (matching `settings.go_version`), pre-installs pinned
  `eslint@9.39.5`, `typescript@5.9.3`, `vue-tsc@3.3.14`, and `vitest@4.1.12` (`--ignore-scripts`), locks
  `/opt/pydantic-agents` read-only (`chmod -R a-w`, owned by `root:root`), and moves runtime `WORKDIR` to
  `/var/lib/pydantic-agents` (`0700`) with `ORCHESTRATION_CODEBASE_ROOT=/var/lib/pydantic-agents/workspace`.
  `validate_frontend_code` and `run_test_suite` now pass `npx --no-install`, run in `temp_dir` rather than `os.getcwd()`,
  and reap timed-out child process groups cleanly via `kill_and_reap`.
  **Migration:** the image's working directory moves from `/opt/pydantic-agents` to `/var/lib/pydantic-agents`, so
  `generated-app/`, `telemetry.jsonl`, `session_trace.jsonl` and checkpoints land there; a deployment that mounted a
  volume at the old working directory, or relied on the old cwd as its codebase root, must move the mount or set
  `ORCHESTRATION_CODEBASE_ROOT` explicitly.
- Sandbox follow-ups: `bwrap` now binds toolchains installed outside the system paths read-only (e.g. Go under
  `/opt/hostedtoolcache` on CI runners, which failed with `execvp go: No such file or directory`), the in-sandbox
  scratch paths derive from `tempfile.gettempdir()` instead of hard-coded `/tmp` literals, and the `auto` fallback logs
  at `ERROR` on Linux and names `SANDBOX_BACKEND=bwrap` as the production setting. Shared roots (`~/.local`, `/opt`) and the home directory are never bound.
- MCP auth review follow-ups: `/mcp/admin` detection now collapses repeated slashes and ignores case so no path
  variant reaches the admin app with the worker token, `create_http_app` logs a warning when `MCP_AUTH_TOKEN` is unset,
  and `read_marker` documents that run binding is best-effort for legacy markers.
- **CTO gate marker races, stale approvals, and silent `AgentAdvice` rejection (`BP-F9`, `BP-F2`, `BP-P1`).**
  `cto_gate.write_approval` now writes structured JSON (`{approved, run_id, adr_id}`) atomically via sibling tempfile +
  `os.replace`, `read_marker` no longer treats truncated empty `""` files as `True` (`approved`), and
  `approve_cto_gate` verifies an active/waiting run on `project_name` and scopes the marker to `.cto_approved.<run_id>`
  so late approvals cannot wave through future runs and concurrent runs on one project cannot steal each other's
  markers. `cto_prompt` now documents `adr_id` and `findings`, and `@cto_agent.output_validator` raises `ModelRetry`
  when `approved_to_proceed=true` is returned without `adr_id` instead of silently flipping to `false` on first try.
- **Unapproved artifacts flushed to `output_dir` and false scaffolding success (`BP-R3`).**
  `OrgitrationPipeline.execute`, `_GraphPipelineWrapper.execute`, `CrewAIPipeline.execute`, and
  `run_existing_code_pipeline` now skip writing artifacts when gate approval fails (`approved=False` / `passed=False`),
  and `scaffold_and_build_service` surfaces gate rejection instead of reporting completion unconditionally.
- **`MCP_DNS_REBINDING_PROTECTION=true` silently disabled host/origin checks (`BP-S2`).** `mcp_server.py` now parses
  standard truthy values (`1`, `true`, `yes`, `on`) instead of comparing strictly against `"1"`.
- **Unredacted source code, prompts, and secrets leaked via OTLP and `session_trace.jsonl` (`BP-O2`, `F-OBS-01`).**
  Removed `logfire.instrument_pydantic()` (whose default `record='all'` exported full `Artifact` source code and
  `PipelineState` over OTLP despite `include_content=False`), added `include_binary_content=False` to
  `logfire.instrument_pydantic_ai(...)` without any unredacted fallback, removed raw `arg_pattern` and
  `context_summary_preview` span attributes, and made the default `SessionRecorder` singleton opt-in
  (`SESSION_TRACE_ENABLED=true`) with credential/token/DSN scrubbing before disk writes.
- **`run_existing_code_pipeline` skipped the post-run memory sync when both LLM gates were disabled.** The
  gates-disabled success path in `core/existing_code_handler.py` set `result.passed = True` and returned without
  calling `_sync_memory_after_pipeline()`, while the all-gates-passed path and the retries-exhausted failure path
  both called it — so whether a finished run was written back to memory depended on the caller's
  `run_quality_gate` / `run_review` flags. That early return now syncs too. No other behaviour change.
- **Retrieval served unapproved ADR proposals to the very gates meant to catch them (AP-102, partially addressed).**
  `innovation_scout.propose_adr` writes drafts into the `adrs` collection tagged `status: "proposed"`, but nothing
  read that status back: `context_engine.retrieve_context` called `async_search_domains` with no metadata filter,
  and neither `_search_domains` nor `async_search_domains` had a parameter to carry one. Twelve agents query the
  `adrs` domain, three of them `security`, `review` and `quality_gate` — so a draft arrived under the heading
  "Relevant Architecture Context from Knowledge Base" and the platform routed around its own CTO approval gate.
  A `DomainFilter` (`core/vector_db.py`) now carries per-collection metadata conditions through
  `retrieve_context` → `async_search_domains` → `_search`, and `context_engine.DEFAULT_DOMAIN_FILTERS` excludes
  `status = "proposed"` from the `adrs` domain by default. The exclusion is rendered as
  `metadata->>'status' IS DISTINCT FROM $n` — not `<>` — so an approved or seeded ADR, which carries no `status`
  key at all, still matches; values stay bound parameters and keys stay behind the existing `_METADATA_KEY`
  allowlist, so the query remains injection-safe. **Behaviour change:** agents may now receive fewer `adrs`
  snippets, and retrieving a proposal requires passing `domain_filters` explicitly.
  `innovation_scout.search_existing_adrs` is unchanged: it goes through `async_search` and still sees drafts, so
  it can tell when it is about to duplicate one. **Still open on AP-102:** ADR-0002 attaches a second obligation
  to this ticket that is *not* implemented here — making `project` required or default-deny on `retrieve_context`
  and tagging ADRs with a project at write time. `retrieve_context` still defaults `project=None` ("search every
  project") and `save_adr` still takes no project, so one project's ADRs can still reach another's prompt. Four
  further read paths also still query the `adrs` collection unfiltered and are deliberately left alone, being
  explicit caller-invoked queries rather than automatic prompt assembly: `innovation_scout.search_existing_adrs`,
  `cto.search_existing_adrs`, and the `search_adrs` and `query_context` MCP tools — of which `query_context`
  (`mcp_server.py` `_query_domain`) is the MCP-exposed sibling of `retrieve_context` and the one most worth a
  follow-up decision.
- **A quality gate could record a pass on code it never received (AP-105, partially addressed).**
  `format_artifacts` stops at its character budget and left only a prose note that claimed "review continues on
  remaining items" while it had in fact broken out of the artifact loop; it never said how much was missing, and
  nothing was machine-readable, so `QualityGateStage._run_gate` could not distinguish a complete batch from a
  partial one and recorded "no findings" as an approval — a silent false approval inside an autonomous
  remediation loop. New `format_artifacts_report` returns a `FormattedArtifacts` with `truncated`,
  `omitted_artifacts` and `omitted_files`; the in-text notice now names those counts and states the view is
  INCOMPLETE; and a gate that reports no findings on a truncated batch is downgraded to an explicit
  `INCONCLUSIVE` finding, which fails closed through the stage's existing reject path instead of passing.
  `format_artifacts` keeps its `str` return for existing callers. **Still open on AP-105:** splitting a single
  oversized artifact across several gate calls, and an unforgeable delimiter/provenance envelope for
  model-authored content.
- **The CTO gate's read path had lost the traversal guard its write path has (AP-110).**
  `cto_gate.write_approval` joins the caller-chosen `project` with `safe_path_join` and documents why, while
  `_approval_file_path` three lines above built the same path with a plain `Path` join and then called
  `mkdir(parents=True)` — so a `project` of `../../tmp/x` both read outside `output_dir` and created directories
  there as a side effect. Both paths now derive the location from one `_project_approval_path` helper (writing the
  same path expression twice is what let the guard drift in the first place), and the `mkdir` happens only after
  the check, so a rejected traversal creates nothing.
- **Telemetry configuration failed on the deployed pod (`Logfire configuration failed: The capture_request_headers
  parameter has been removed`).** `_instrument()` passed `capture_request_headers` / `capture_response_headers` to
  `logfire.instrument_httpx`, which Logfire 5.x (the locked 5.1.1) renamed to `capture_headers`. It only surfaced when
  the Langfuse keys were first set: with no backend configured the function returned before this call. The step
  raised after `logfire.configure`, so pydantic and pydantic-ai were never instrumented either (no per-model-call
  spans or token counts, and no `traceparent` to LiteLLM). Now only the capture parameters the installed signature
  declares are passed (headers and bodies stay off: the headers carry the LiteLLM key), each instrumentation step
  runs on its own, and a step that fails is logged and reported as "partly instrumented" through the startup check
  instead of silently dropping the rest. The exporters count as enabled once `configure()` returns. The unit tests
  used a mocked Logfire, which is why none of this was caught; one test now checks the real installed signature.
- **CI `test` jobs hung after #75.** `VectorDBManager._search_domains` embedded the query before checking the database, so
  a retrieval with no reachable database (every unit test, and CI) loaded or downloaded the local embedding model
  instead of failing at the connection. It now ensures the tables first and returns the failure per collection, as
  `_search` did. Found by reading the cancelled job (the `pytest` step never finished) and the order of the
  calls; it passed locally only because the model is cached there.
- `ArtifactWriter.write` (`core/writer.py`) now validates `artifact.agent_name` through `safe_path_join` and rejects
  multi-segment or empty names, preventing a model-chosen `agent_name` (`../...` or `/abs/...`) from writing outside
  `base_dir`.
- `vector_db` validates `collection_name` as a plain ASCII SQL identifier (`[A-Za-z_]\w{0,60}`) before interpolating
  it into `v_<collection_name>` DDL/DML queries, and `mcp_server.query_context` restricts `domain` to the known
  knowledge domains (`adrs`, `architecture`, `conventions`, `project`), closing a SQL injection vector.
- Build, vet, lint and test subprocesses (`core/tools/test_tools.py`, `core/verifier.py`, `core/tools/go_common.py`,
  `core/tools/gobuild.py`, `core/tools/frontend_tools.py`) now run with `sanitized_subprocess_env()`, stripping API
  keys, `DATABASE_URL`, and Go/Node/XDG redirect variables (`GOPRIVATE`, `GONOPROXY`, `GONOSUMDB`, `GOFLAGS`,
  `NODE_PATH`, `XDG_CONFIG_HOME`, `XDG_DATA_HOME`), forcing `GOENV=off`, and pinning `GOPROXY`/`GOSUMDB` from
  `UNTRUSTED_GOPROXY`/`UNTRUSTED_GOSUMDB` so generated code/tests cannot exfiltrate credentials or reach internal
  module proxies.
- `mcp_server` populates `TransportSecuritySettings.allowed_hosts` and `allowed_origins` from
  `Settings.mcp_allowed_hosts` / `Settings.mcp_allowed_origins` (defaulting to `127.0.0.1:*`, `localhost:*`,
  `[::1]:*`) instead of leaving them empty and rejecting every HTTP/SSE request with HTTP 421.
- `product_strategist` is registered under the `product_strategy` capability instead of colliding with
  `innovation_scout` on `platform_intelligence`, and `test_agent_consistency.py` asserts every capability has a
  single owner.
- AutoGen adapter (`core/adapters/autogen_bridge.py`, `core/pipeline/autogen/groups.py`,
  `core/pipeline/autogen/bridge.py`): `_build_llm_config` and `_get_manager_llm_config` now unwrap `LazyModel` and
  resolve the LiteLLM proxy `base_url`/`api_key` via `_litellm_connection`, `_register_tool_functions` iterates
  `_function_toolset.tools.values()`, skips `RunContext` tools and bridges async tools through `_call_tool_function`,
  and both `run_autogen_pipeline` and `run_crewai_pipeline` acquire `llm_semaphore()` and enforce
  `settings.agent_timeout_seconds`.
- `fetch_url` (`core/tools/web_fetch.py`), `read_and_memorize_url` (`core/tools/memory.py`) and
  `vector_db.ingest_url`/`async_ingest_url` now validate URLs with `validate_public_http_url` (blocking loopback,
  RFC1918, link-local/cloud metadata, and internal hostnames on both the initial request and any redirect hop),
  enforce timeouts, and cap response size.
- `scan_for_secrets` (`core/tools/secrets.py`) redacts matched credentials in `snippet` (`[REDACTED]`) and catches
  `sk-proj-`/`sk-ant-` keys, spaces around `=`/`:`, unquoted `.env` keys, and dotted/hyphenated database hosts.
- `mcp_server.modify_existing_code` validates `codebase_path` against `_check_codebase_root` (`SEED_ROOTS`,
  `output_dir`, or `ORCHESTRATION_CODEBASE_ROOT`), and `scaffold_and_build_service` validates `service_name` and
  constructs the pipeline via `build_pipeline(config)`.
- `Settings` declares `litellm_base_url`, `litellm_virtual_key`, `litellm_master_key`, `litellm_env` and
  `litellm_cloud_url` so `LITELLM_*` entries in `.env` are honoured by `factory._litellm_connection`.
- Tool grants and sandboxing (`core/tool_assignments.py`, `core/tools/memory.py`, `core/tools/docs.py`):
  `read_and_memorize_url` and `read_and_memorize_pdf` are no longer attached to the `memory` category, `review` and
  `cto` no longer receive `documentation` (`update_documentation`), the nine personal utility agents no longer
  receive local codebase `search`, and `update_documentation`/`read_and_memorize_pdf` resolve paths against
  `sandbox_root()`.
- `core/pydantic_ai_compat.py` centralizes access to `pydantic_ai`'s private tool storage (`_function_toolset.tools`,
  `Tool.function`) for `autogen_bridge`, `crewai_bridge`, `tools.registry.apply_tools`, and `BridgeAgent`, and runs a
  startup compatibility probe (`check_pydantic_ai_compatibility`) from `register_all_agents()` that raises
  `PydanticAICompatibilityError` instead of silently dropping tools if a future `pydantic_ai` upgrade moves those
  attributes.
- `agents/registration.py` provides default `deps_factory` callables for `cto` (`default_org_context`, backed by
  `ORG_*` settings), `backend` (`default_project_state`, rooted at `sandbox_root()`), `review`, `database`,
  `devops` and `security`, `cto_agent` has `search_existing_adrs`, and `qa_executor`'s prompt no longer attributes
  source/test fixes to `go_test`.
- `.github/workflows/changelog.yml` passes `github.base_ref` through an environment variable instead of inline shell
  interpolation, and both `ci.yml` and `changelog.yml` declare `permissions: contents: read`.
- `vector_db.ingest_url`, `ingest_pdf`, `async_ingest_url` and `async_ingest_pdf` compute deterministic SHA-256 document
  IDs instead of using `id(s)` memory addresses.
- `MergeStage._merge_file` resolves `target_root` before calling `dest.relative_to(...)`, and `sandbox_root()` returns
  `root.resolve()` when `sandbox_root_var` is set.
- `memory_bridge` honours `all_runtimes` and `max_entries` across both sync directions, skips symlinks in
  `_memory_files`, and handles vector DB errors in `get_bridge_status`.
- `healthcheck.validate_api_keys` checks `settings.litellm_virtual_key`/`litellm_master_key` and `deepseek_api_key`,
  `Settings.resolve_model` maps `deepseek` through `_NATIVE_MODEL_PREFIXES` and handles `provider="test"`, and
  `PydanticAIAgentProvider.run_agent` preserves an agent's own `_model_settings["max_tokens"]`.
- `tests/unit/test_web_fetch.py`, `tests/unit/test_secrets_scan.py`, `tests/unit/test_vector_db_collection_names.py`,
  and `tests/unit/test_review_2026_10_29.py`: dedicated unit tests for SSRF validation/redirects/size caps
  (`web_fetch.py` branch coverage 56% → 94%), secret scanning and redaction, pgvector SQL identifier validation, and
  the review's Medium/Low and CTO review fixes.
- `LocalDiskStateRepository.clear` runs `_ensure_migrated()` and matches `f"{run_id}__"` so `clear("run1")` does not
  delete `run10` checkpoints, `run_existing_code_pipeline` closes its `recorder` in `finally:`, and
  `mcp_server.cancel_pipeline_run` falls back to `get_run(run_id)`.
- `AgentRunRecord.to_dict` slices `d["prompt"]` to 100,000 characters when `prompt_truncated` is `True`, and
  `observability._instrument` calls `logfire.instrument_pydantic_ai(include_content=False)`.
- `BridgeAgent` loads hooks registered via `agy_bridge.hooks` (`get_hooks(name)`), and `agy_bridge.server._respond_to`
  rejects non-dict JSON payloads cleanly instead of raising `AttributeError`.
- `scripts/check_changelog.py` and `scripts/seed_projects.py` enforce subprocess timeouts and validate org/repo names
  with `safe_path_join`.
- `TestRunResult` sets `__test__ = False`, `test_langgraph_pipeline.py` uses `MagicMock` for `record_span.__aenter__`
  (clearing 6 pytest warnings), and `test_state_repository_contract.py` runs `LocalDiskStateRepository` contract tests
  even when the optional `turso` extra is not installed.
- `PydanticAIAgentProvider.run_agent` reads the agent's public `model_settings` (pydantic-ai has no `_model_settings`),
  so `database_agent`'s 8192 `max_tokens` cap now actually survives the per-call 16384 default; the CTO's
  `search_existing_adrs` is best-effort and reports an unreachable ADR store instead of aborting the review.
- `tests/unit/test_review_2026_10_29.py`: regression tests for the review's Medium/Low fixes plus the SSRF guard's DNS,
  redirect, size-cap and error paths (`web_fetch.py` branch coverage 56% → 94%).
- LangGraph and composite pipelines (`core/pipeline/langgraph/graphs.py`, `core/pipeline/langgraph/nodes.py`,
  `core/pipeline/langgraph/checkpointer.py`, `core/pipeline/factory.py`, `core/pipeline/crewai/crews.py`,
  `core/pipeline/crewai/bridge.py`, `core/pipeline/config.py`, #76):
  - `build_full_graph` builds only the stages listed in the selected blueprint, wires edges between surviving stages
    dynamically, fails closed (`ValueError`) on unknown or stage-less blueprints, wraps async node callables with
    `_async_node` so LangGraph awaits them without overwriting `config` with `RunnableConfig`, and seeds a single
    `UserStory` (`US-001`) from `requirement` when `"ba"` is absent.
  - The `composite` blueprint (`framework="composite"`, `crew_class="ImplementationCrew"`) now executes its
    implementation step via `crewai_implementation_node` (`ImplementationCrew`: backend, frontend and test-engineering
    artifact tasks consuming `user_stories`, `advisory_results` and `feedback`) inside `build_implementation_subgraph`
    while keeping LangGraph's quality-gate retry loop and outer stages.
  - `build_full_graph` defaults to `DiskCheckpointSaver(config.project)`, which atomically persists LangGraph thread
    state as JSON + base64 under `CHECKPOINT_DIR/<project>/<thread_id>__langgraph.ckpt` on every run; on
    `resume=True`, `_GraphPipelineWrapper.execute()` resolves the latest saved thread ID when `run_id` is omitted and
    resumes from the latest clean checkpoint in `aget_state_history` without re-running completed stages.
- `vector_db`, `utils.kill_and_reap` and test suite (`core/vector_db.py`, `core/utils.py`, `tests/conftest.py`,
  `tests/integration/test_pipeline_integration.py`):
  - `kill_and_reap` now checks `isinstance(pid, int) and not isinstance(pid, bool) and pid > 1` before calling
    `os.killpg(pid, signal.SIGKILL)`: in unit tests `proc` is a `MagicMock` whose `proc.pid` is a child `MagicMock`
    that CPython coerces via `MagicMock.__index__()` to `1`, so `os.killpg(proc.pid, SIGKILL)` called
    `os.killpg(1, SIGKILL)` — which on Linux GitHub Actions runners (`PGID == 1` in non-interactive shells) sent
    `SIGKILL` to the runner's own process group and hung the step until the workflow timeout!
  - `_get_pool` no longer falls back to connecting to `postgresql://localhost:5432/orchestration` without a timeout when
    `DATABASE_URL` is unset, and `conftest.py` stubs `_embeddings` and resets `_test_pool_override`/`_initialized_tables`
    between tests so tests never download HuggingFace weights or leak mock pools across modules.
- Promptfoo: `qa_executor` provider with two cases (per-criterion results and the derived verdict from supplied
  output; no test rewrite when asked for one) and two more `cto` cases (a sound design inside the approved stack is
  approved; a component outside the approved stack is flagged).
- `run_store`, `platform_metrics` and `platform_findings` now reach the database through
  `vector_db.with_connection`, which runs the query on the background loop that owns the cached asyncpg pool.
  They used to acquire that pool from the caller's loop, so once a vector search had created it there, every
  pipeline-run save and every `platform_metrics` row failed with a cross-loop error that the best-effort
  `except` swallowed.

- Checkpoint files written by a version before the `{run_id}__{stage}.json` name (`{uuid}_{stage}.json`) are
  renamed to the current name before the first read of a project's repository, so runs checkpointed by that
  version resume instead of restarting. The rename runs before the first read, is retried on a later read if it
  failed, and tolerates a second instance renaming the same file first. Files that are neither form are listed in
  one warning and ignored.
- A checkpoint file that is valid JSON but not a `PipelineState` is treated as corrupt (logged, `load` returns
  `None`) instead of raising a validation error out of the resume path.
- **A run can no longer finish approved with no code (finding 2).** The quality gate rejects an empty artifact list
  (the SRE agent's own output used to stand in for the code); the implementation stage reports a
  `runtime_error` failure when every generation agent failed and the pipeline stops instead of retrying against no
  feedback; a test agent that crashed, a story with no test files, or one with no source files now fails the story
  instead of being skipped and logged as "All tests passed". The retry loop's failure report carries the tail of
  each failed story's test output, so the next attempt sees the assertions and not just a story id.
- **Resume after a restart rebuilds the same pipeline (finding 4).** `blueprint` and `framework` are persisted (a
  resumed `crew_audit` run restarted as `new_feature`). The task handle is stored before the first `await`, so two
  concurrent resumes start one task instead of two with one uncancellable. `sre_autopilot` resumes a run at most
  `MAX_AUTO_RESUMES` (3) times, then escalates it as a finding: a run that kills the server (out of memory) was
  resumed on every restart. Finished runs beyond 200 are evicted from `PIPELINE_RUNS`. Not fixed: checkpoints are
  still on local disk by default, so resume after a pod restart needs `CHECKPOINT_DIR` on a persistent volume.
- `pipeline.factory._ensure_dependency` looked for the module `pyautogen`, which is imported as `autogen`, so every
  AutoGen blueprint failed with a missing-package error.
- **Tracing records failures as failures.** `record_span` wrote `success=True` for stages that caught their own
  exception and for cancelled runs (`CancelledError` is not an `Exception`). Stages now call `abort_run`, the span
  catches `BaseException`, and a record is written once (the first finish wins).
- Build and test subprocesses start in their own session and are killed as a group and reaped on timeout; killing
  only `go` left the test binary running and the process as a zombie.
- `modify_existing_code`: a retry whose engineer returns no files no longer counts as a pass over the failures it was
  asked to fix.
- Sonar cognitive-complexity findings on this PR: `_run_qa_staged_gate` is split into `_run_qa_tests` and
  `_qa_execute_and_fix`, `query_context` takes its per-domain work from `_query_domain`, and an exception test with
  two calls in one `pytest.raises` builds its argument outside the block; a second round of the same kind:
  `fetch_url` (now `_get_following_redirects` and `_render_body`), `ImplementationStage._run_test_phase` (now
  `_test_story`) and one more exception test. Behaviour is unchanged.
- `.claw-checkpoints/` is git-ignored: the test suite writes run state there and an earlier commit of this change
  picked it up by mistake (removed).
- Not addressed, by decision: LLM-generated Go still runs unsandboxed on the host (needs a sandbox such as gVisor, not
  a code tweak); `fetch_url` validates DNS before the client resolves it again (rebinding window); an empty `project`
  still retrieves context from every seeded project (it is the documented behaviour); the LiteLLM HTTP client is still
  created per embedding call (its tests patch the class, and a shared client needs lifecycle handling).

### Removed
- The tests in `tests/unit/test_agent_behavior.py` that only asserted on values they had just built (a mock's return
  value, a formatted string, a model's own fields). The evaluator tests stay; agent behaviour is covered by
  `test_agent_contracts.py` offline and by the evals.
- Dead code left by the agents retired in #84: `tools/market_tools.py` (stock and price data), the news and weather
  tools, `models/analysis.py` and `models/personal.py` (no importer), and `tools/langchain_bridge.py`, which registered
  nothing in the image (its `ddgs`, `wikipedia` and `arxiv` packages are not installed). `tools/travel_finance.py` is
  now `tools/web_search.py` (web search and the current time). The `yfinance` dependency is now unused; drop it the next
  time the lockfiles are regenerated (`make lock` needs the PyTorch index).
- Eval cases and providers for the agents retired in #84 (`crypto_oracle`, `market_shark`, `price_analyst`,
  `holiday_planner`, `accountant`, `critic`), and the `run_crypto_oracle` check in `make smoke-deploy`, which failed on
  every run because the endpoint no longer exposes that tool.
- The event broker (`core/event_broker.py`) and the MCP tools `submit_async_task`, `check_task_status`,
  `wait_for_task` and `task_context`: tasks were submitted but nothing consumed them, so `wait_for_task` always
  timed out.
- `RedisIrisMemory` and the `REDIS_IRIS_*` settings: both methods were stubs.

### Changed (earlier)
- CI installs with `uv sync --frozen --no-build --no-install-project` and runs tools with `uv run --no-build --no-sync` (Sonar
  S8541): only prebuilt wheels are installed, so no dependency build script runs, and the project is used from `src`
  (`PYTHONPATH=src` for the test and smoke jobs). The image's `useradd` shares a `RUN` with the project install (S7031).
- `check_changelog.py` uses `\w` with `re.ASCII`, and the heading regex in `ai_context.py` no longer has overlapping
  quantifiers (S6353, S8786); `cto_gate.read_marker` logs the length of an unrecognised marker, not its content (S5145).
- Cognitive complexity reduced (Sonar S3776) in `live_trace.show_status`, `Itinerary._consistent_plan` and
  `mcp_server._chunk_text` by extracting helpers; no behaviour change. `show_status`'s output and the chunk edge cases are
  now pinned by tests.
- Cognitive complexity reduced (Sonar S3776) in the four largest functions, by splitting them into small helpers:
  `ImplementationStage.run` (73), `run_existing_code_pipeline` (52), `parse_code_blocks_to_files` (39) and
  `OrgitrationPipeline.execute` (37). Each now has tests that were written first and run against the old code
  (none had any for its main path). Prompts, recorded events and results are unchanged.
- `OrgitrationPipeline` runs a stage normally when a checkpoint is listed but cannot be loaded, instead of carrying `None` forward as its state.
- Cognitive complexity reduced (Sonar S3776) in `WorkspaceContext.get_repo_context` and `get_markdown_context`, the
  Go and Vue/TSX validators, the AutoGen bridge's `_apply_group_result` and `MergeStage.run`, by extracting helpers. New
  tests (written first and run against the old code) pin each one's output and messages.
- Cognitive complexity reduced (Sonar S3776) in ten functions by extracting helpers, with no behaviour change: BridgeAgent
  `get_system_prompt` and `_wrap_tools`, `run_server_loop`, `retrieve_context`, `cto_gate.apply`,
  `sync_memory_to_claude`, `sync_claude_to_pgvector`, `build_full_graph`, `format_result_summary` and `format_artifacts`.
  New tests pin the behaviour of the ones that had none (tool hooks, system-prompt lookup, the server loop, the memory
  bridge, the summary format, the graph's nodes); they also pass against the pre-refactor code.
- **CI:** every Python job installs from the committed `uv.lock` with `uv run --frozen` (via `astral-sh/setup-uv`)
  instead of an unpinned `pip install`, so CI runs the same versions as `make` and a new upstream release cannot change
  a result. The lint job now checks `scripts` as the Makefile does, and uses the locked ruff instead of the latest one.
  Third-party actions (`docker/*`, `astral-sh/setup-uv`) are pinned to a commit SHA (Sonar S7637, S8541, S8544).
- **Renamed parameters:** `AgentRegistry.query`, `instrumented_query`, `cto_gate.apply` and
  `cto_gate._poll_for_file_approval` take `timeout_seconds` instead of `timeout` (Sonar S7483); callers inside the repo
  are updated. `tools.registry.apply_tools` no longer takes the unused `agent_name`.
- Sonar code smells cleared with no behaviour change: failures in pipeline stages and bridges are logged with
  `logger.exception` (traceback included), chained `startswith`/`endswith` use a tuple, no-op `except: raise` clauses
  and a redundant `PermissionError` handler are gone, duplicated literals are constants, a heading regex that could
  backtrack in `.github/scripts/ai_context.py` is replaced by a plain match plus a strip, and `_write_files` and
  `discover_agent_capabilities` are plain functions because they never awaited. `RedisIrisMemory` and
  `sync_agent_definitions` now do their blocking work in a thread; `RedisIrisMemory.add_memory` logs that it dropped the
  memory instead of silently doing nothing.
- Two promptfoo cases were recalibrated after the first live run: the "clean code" security snippet is now a
  self-contained function (the previous payment function legitimately drew a missing-authorization finding), and the
  `market_shark` rubric allows arithmetic on the supplied figures and labelled scenario assumptions while still failing
  on invented facts or outside targets.
- Docs brought in line with the code: README and `.ai/guidance/architecture.md` describe the real model
  defaults, run limits, `AGENT_TRANSPORT_ATTEMPTS`, durable pipeline runs, `resume_pipeline_run`, the CTO gate
  and `approve_cto_gate`; the "known improvement areas" list marks the fixed items; the settings docstring and
  the promptfoo grader name `deepseek-v4-pro`; `.env.example` lists the run-limit and model overrides.
- **Behaviour change:** `crypto_oracle`, `market_shark` and `price_analyst` return typed results instead of free text:
  `Forecast`, `MarketAnalysis` and `PurchaseAdvice` (JSON through the MCP server and `registry.query`). The rules their
  prompts asked for are now enforced by validation, so a violation makes the model retry: scenario probabilities add
  up to 1 (within 0.02), price ranges are ordered, at least one source is cited, and `disclaimer` is always the
  standard not-financial-advice line, set by code. `crypto_oracle`'s accountability step is the `previous_forecast`
  field. This affects every caller, not only MCP: `registry.query`, `delegate_to_agent` (another agent receiving the
  reply) and the `run_<agent>` MCP tools now return the JSON text of the model (`model_dump_json()`), so code that
  treated the reply as prose must `json.loads` it. The exact shapes are the models in `core/models/analysis.py`.
- **Behaviour change:** `holiday_planner` and `accountant` return typed results instead of free text: `Itinerary` and
  `CostBreakdown` (`core/models/personal.py`). Same caller impact as the investing agents: `registry.query`,
  `delegate_to_agent` and the `run_<agent>` MCP tools return the JSON text of the model, so code that treated the reply
  as prose must `json.loads` it. Enforced by validation (a violation makes the model retry): an itinerary's days are
  numbered from 1 with ordered ISO dates inside the trip dates, an unverified item says where to confirm it, and it
  cites a source; a breakdown's fixed costs are exact, estimates have ordered ranges, exchange rates are dated, and it
  cites a source. Totals are computed in code (`estimated_total`, `within_budget`, `total_low`, `total_high`), the
  accountant's `disclaimer` is set by code, and a request missing key details is answered with `open_questions`
  instead of an invented plan.
- Agent model defaults name real LiteLLM groups: reasoning roles use `deepseek-v4-pro`, docs and the personal
  utility agents use `subagent`. The old shared `claude-sonnet-5` alias silently resolved to DeepSeek (the proxy
  has no Anthropic credential), so prompts and evals tuned on the belief that agents ran on Claude were wrong.
- `AGENT_TRANSPORT_ATTEMPTS` defaults to 1: LiteLLM already retries and walks its fallback chain, and stacking a
  second retry layer turned one call into up to ~12 upstream attempts.
- With `MODEL_PROVIDER=litellm`, calls made inside a pipeline run send `metadata.session_id` (the run id) and
  `metadata.trace_name` so Langfuse groups a run's generations.

### Added
- `SEED_ROOTS` setting (directories the `seed_project_context` MCP tool may read; empty means `OUTPUT_DIR`).
- Promptfoo cases for `holiday_planner` (a complete request gives an `Itinerary` inside the dates with a derived budget
  check; a vague one gets questions, not a plan) and `accountant` (a `CostBreakdown` whose totals are summed from lines
  in one currency, with the supplied rate listed; a vague request gets questions). Figures are supplied in the request
  and tools are ruled out, so they do not depend on live data.
- `tests/unit/test_limits_under_load.py` drives the real provider with many concurrent callers and a fake model: the
  concurrency cap is never exceeded, permits are released after errors, timeouts and cancellations, retries stay inside
  the permit and cost at most `attempts` runs per call, and a delegation fan-out does not deadlock. It documents that
  children run under the parent's permit, so the cap bounds root runs, not the model calls a delegating run makes.
- `tests/unit/test_agent_consistency.py` cross-checks every agent's registry entry, `*_model` settings field and
  tool categories (no unassigned or orphaned agents, no categories without a tool, no unread model fields).

### Fixed
- `MergeStage` checked that a file stays inside the target project with a string-prefix test, so a path such as `../proj-evil/x` was accepted for a project at `.../proj`. It now uses `Path.is_relative_to`.
- `sync_memory_to_claude` no longer raises `FileNotFoundError` after pushing the Claude entries when Antigravity's implicit-memory directory does not exist; that step is skipped.
- **Security (Sonar findings):**
  - The MCP tool `seed_project_context` indexed any directory a caller named. It now only reads inside `SEED_ROOTS`
    (default `OUTPUT_DIR`) and skips symlinks that leave the project. `scripts/seed_projects.py` uses the new
    unrestricted `mcp_server.seed_project_files` for its own clones.
  - `live_trace` reads only `.jsonl` files inside the current directory; `check_changelog.py` refuses a base ref that
    could be read as a git option; an unrecognised `.cto_approved` marker is logged by length only (never its content).
  - The image runs as UID 10001 instead of root, `COPY` names `README.md` instead of a glob, and CI checks the image
    is unprivileged and its working directory is writable.
- Sonar test smells cleared: composite assertions split (S9073), `pytest.raises` blocks hold a single call (S5778) and a
  lambda patch became `AsyncMock(return_value=...)` (S9081). No behaviour change.
- `make smoke-deploy` prints one line when the endpoint cannot be used (for example `the endpoint answered HTTP 503
  (Service Unavailable)`) instead of an exception-group traceback, and still exits 1.
- `make smoke-deploy` asks `crypto_oracle` for a forecast from supplied figures with tools ruled out, instead of an
  open-ended one. The open-ended request let the agent research freely and hit the pod key's tokens-per-minute limit
  (HTTP 429), so the check failed for a reason unrelated to the deploy.
- `execute_test_suite` started `go mod init` and `go mod tidy` without waiting for them, so `go test` could run
  before the module existed. It now reuses the same awaited, time-limited setup as `run_go_build` / `run_go_vet`
  (`init_and_tidy`, now in `tools/go_common.py`, which also reaps a process it kills on timeout); a slow setup or a missing `go` toolchain returns a failure message instead of hanging or raising.
- `run_go_build`, `run_go_vet`, `validate_frontend_code` and `execute_test_suite` return a failure message for any
  file name that cannot be written (NUL byte, a path whose parent is a file, a name that is too long), not only for
  traversal attempts; they used to raise out of the tool. The shared error tuple is `WRITE_NAME_ERRORS`.
- Resuming a pipeline reuses the latest checkpointed run id instead of a fresh random one that never matched an
  earlier checkpoint, and logs a warning when `resume` is requested but no checkpoint exists.

### Added
- `make smoke-deploy` (`scripts/post_deploy_smoke.py`): after a deploy, calls `run_review`, `run_security` and
  `run_crypto_oracle` through the MCP endpoint and checks each result parses as `ReviewResult`, `SecurityReport` and
  `Forecast`. Costs tokens, so it is not part of `make ci`.
- Promptfoo cases for the `security` score bands (clean code passes, critical findings score 39 or less, a high finding
  fails at 69 or less, `passed` follows the score) and for the typed investing agents (`crypto_oracle`, `market_shark`,
  `price_analyst`: parseable JSON, grounded figures, no guaranteed outcomes). The two existing cases are scoped to
  `review`/`security` with `providers:`. Not run in CI; they need the LiteLLM key.
- CI `typecheck` job runs `mypy src` and must report no errors; `make ci` includes `typecheck`. `[tool.mypy]` ignores missing
  imports for optional or untyped packages (turso, redis_agent_memory, crewai, autogen, sentence_transformers, asyncpg,
  yfinance), so the result no longer depends on which extras are installed. The two real errors (`yaml = None` in
  `tools/validate.py`, the Wikipedia wrapper call in `tools/langchain_bridge.py`) are fixed.
- Durable pipeline runs: every status change of a background run is written to a `pipeline_runs` table in the
  pgvector database (best-effort; memory only when `DATABASE_URL` is unset). `check_pipeline_status` still finds a
  run after a restart and reports one that was in flight as `interrupted`.
- MCP tools `resume_pipeline_run` (restart an interrupted, failed or cancelled run under the same id from its
  checkpoints) and `approve_cto_gate` (writes the approval marker the CTO gate polls for, so a caller outside the
  pod can approve a run; the project name is checked against path traversal).

### Fixed
- The CTO gate no longer treats any existing `.cto_approved` file as approval: the content is read, so a marker
  containing `false`/`0`/`no` stops the run (it used to pass the existence check), and the poller ends on an
  explicit rejection instead of waiting for the timeout.
- `submit_pipeline_run` rejects a caller-supplied run id that is not `pipe_` plus 12 hex characters, and
  refuses to start a run id whose previous task is still alive (its handle would become unreachable).
- Resuming a pipeline reuses the latest checkpointed run id instead of a fresh random one that never matched an
  earlier checkpoint, and logs a warning when `resume` is requested but no checkpoint exists.

### Changed
- Agent model defaults name real LiteLLM groups: reasoning roles use `deepseek-v4-pro`, docs and the personal
  utility agents use `subagent`. The old shared `claude-sonnet-5` alias silently resolved to DeepSeek (the proxy
  has no Anthropic credential), so prompts and evals tuned on the belief that agents ran on Claude were wrong.
- `AGENT_TRANSPORT_ATTEMPTS` defaults to 1: LiteLLM already retries and walks its fallback chain, and stacking a
  second retry layer turned one call into up to ~12 upstream attempts.
- With `MODEL_PROVIDER=litellm`, calls made inside a pipeline run send `metadata.session_id` (the run id) and
  `metadata.trace_name` so Langfuse groups a run's generations.

### Added
- `EventTrigger` now carries `owner`, `consumers` and `payload_schema`, `UserStory` carries `statement` and
  `bounded_context`, and `AgentAdvice` carries `architectural_constraints`: the BA and CTO prompts already
  asked for this data and it was being discarded. The advisory stage passes the constraints on to downstream agents.
- `ReviewCriteria` deps for the review agent; the pipeline passes the bounded contexts found by the BA stage.
- promptfoo agent evals: `promptfooconfig.yaml`, an in-process provider in
  `evals/provider.py`, and `make eval` (#18).
- README section on running the evals, including the gateway key requirements.
- Eval: the clean-snippet case now fails if the agent reports any hardcoded secret, instead of a
  loose rubric that a rejection for unrelated reasons could satisfy.
- SonarCloud automatic analysis skips `promptfooconfig.yaml` (eval data, not code).
- CI image smoke test: builds the linux/arm64 image on pull requests, gates its
  size and checks torch/turso/Go/Node inside it (#19).
- Changelog, `AGENTS.md`, a pull request template and a CI check that every
  pull request updates this file.
- Agent guidance in `.ai/` (coding standards, testing, architecture, security, a
  full-repository review prompt), `CLAUDE.md`, and a workflow that copies each merged
  PR's "AI Context & Rules Update" section into `.ai/recent_context.md`.

### Changed
- `SecurityReport.passed` is derived from `score >= SECURITY_PASS_SCORE` (70) in code, as `QualityGateResult.passed`
  already is from its complexity score; the value the model supplies is ignored. The security agent's prompt now
  defines the score bands (critical at most 39, high at most 69, medium/low or clean 70 and above), so "no
  critical/high findings" and a passing score mean the same thing. This fixes verdicts such as `passed: false` with
  score 55 and "no critical/high findings". Behaviour change: an audit whose score is below 70 now blocks the
  quality gate even if the model said `passed: true`.
- `log_activity` and `query_history` are best-effort: when the memory store is unreachable (for example Postgres
  rejects the connection) they log a warning and return a short message instead of raising, so the agent run that
  called them continues. Previously one failed memory write aborted the whole run (seen in `make eval`, where the
  review agent happened to call `log_activity` with no database configured). The message names only the exception
  type, not its text.
- **Behaviour change:** with `MODEL_PROVIDER=litellm` (the default) a missing `LITELLM_VIRTUAL_KEY` /
  `LITELLM_MASTER_KEY` now raises `ConfigurationError` when the model is first used, instead of silently
  sending the request to api.openai.com. Prefixed models are built lazily on first use, so environment changes
  after import are honoured; the `"pytest" in sys.modules` check is gone (no test key is needed now that models are lazy).
- `MODEL_PROVIDER=openai|gemini|vertexai` keep a per-agent model name that belongs to the provider (e.g.
  `BACKEND_MODEL=gpt-4.1`) instead of always using `gpt-4o` / `gemini-2.0-flash`; other names still fall back to
  that default; the fallback is logged once per name so a typo'd `*_MODEL` is visible.
- Agent results returned through `registry.query`, the MCP server (whose `run_<agent>` tool descriptions now say so)
  and the bridge agent are JSON for models, lists
  and dicts (they were Python reprs such as `agent_name='x' files={...}`). The legacy `result.data` branch is gone.
- `query_history` returns only the calling agent's entries for the current run (optionally one `pass_num`, or all
  agents' entries with `all_agents=true`); it used to search every agent's logs and ignored `pass_num`.
  `log_activity` now tags entries with agent, run and pass. Entries logged before this change carry no tags and
  are not returned unless `include_legacy=true` is passed (they cannot be attributed, so they come from any agent).
- Non-technical agents (accountant, weather, region analyzer, holiday planner, current events, price analyst,
  asymmetric reviewer, market shark, crypto oracle): prompts now require `get_current_datetime`, sourced numbers
  and clarifying questions; the weather agent is told about `get_weather_forecast`; the investment agents give
  scenarios with probabilities and a not-financial-advice line instead of "definitive" advice and price targets;
  the asymmetric reviewer is framed around consumer rights rather than "exploiting loopholes".
- Run limits are tighter and configurable (`AGENT_RETRIES=2`, `AGENT_REQUEST_LIMIT=40`,
  `AGENT_TOTAL_TOKENS_LIMIT=2000000`, `AGENT_TIMEOUT_SECONDS=600`, `AGENT_TRANSPORT_ATTEMPTS=3`; was 5 retries, 500 requests, 3600 s). The
  backend, service_engineer and frontend agents get a request cap of 60.
- The provider retries only 429/5xx/connection errors (up to 3 attempts); timeouts are no longer retried, so a
  stuck run can no longer burn three full timeouts.
- All stages, the registry and the LangGraph bridge share one LLM concurrency limiter sized by
  `MAX_CONCURRENT_LLM_CALLS` (the BA and advisory stages used private `Semaphore(10)`s).
- CTO and backend agents declare `deps_type` and render `OrgContext` / `ProjectState` into their instructions, so
  the CTO can actually verify against the tech stack, compliance tier and budget it is given.
- Tool `RunContext` annotations are `RunContext[Any]` instead of `RunContext[str]`, which removes the tool-signature `arg-type` errors mypy reported (the remaining mypy errors
  are missing optional packages and stubs; mypy is not run in CI).
- Review agent no longer hardcodes the `payments`/`notifications`/`users` contexts, and its prompt asks for mTLS on
  service-to-service traffic rather than "everywhere".
- Tool grants are explicit: an agent's own name no longer acts as a tool category, so a category named `docs` or
  `devops` can't silently grant tools to the agent of the same name. New `go_build`, `test_run`,
  `frontend_validation` and `config_validation` categories trim over-broad sets: backend loses
  `validate_frontend_code`/`execute_test_suite`, SRE loses the Go build tools, test agents lose the frontend validator.
- `register_tool` raises on a duplicate tool name (`search_files` was registered twice and the last import won).
- `planner`, `quality_gate` and `service_engineer` have their own `*_model` settings instead of borrowing
  `cto_model`, `review_model` and `backend_model`.
- Generated CI, Makefile, Dockerfile and implementation prompt share one entry point (`GO_ENTRYPOINT`, default
  `cmd/server/main.go`); the CI pins golangci-lint and govulncheck (`GOLANGCI_LINT_VERSION`,
  `GOVULNCHECK_VERSION`); compose uses the current file format and `docker compose`.
- `generate_test_suite`, `generate_go_table_driven_tests` and `create_component` make one structured call to a
  private tool-less agent (they were two calls through registered agents that could delegate or write files) and
  pass the parent's usage so its limits apply. The Go test generator now receives the source it is testing.
- `uv.lock` is now tracked (local `uv sync` / `make install` reproduce CI's resolution), and
  `make lock-check` fails when it is stale.
- Image dependencies install from a hash-pinned lockfile with CPU-only torch;
  the image shrank from 10.8 GB to 3.6 GB (#16).

### Removed
- `core/adapters/mcp_client.py` (`MCPClientPort`, `StandardMCPClient`): an unused stub whose methods were TODOs.
- Placeholder tools that returned empty or comment-only files: `scaffold_go_service`, `provision_k8s_cluster`, and
  the BA agent's `define_user_stories`/`map_event_triggers` (nested LLM calls that duplicated the agent's own
  structured output). `apply_helm_chart` is now `generate_helm_chart` and returns a real chart; `generate_dockerfile`
  returns a real multi-stage, non-root Dockerfile.

### Fixed
- `execute_test_suite` wrote model-chosen test and target file names into its temp directory with `os.path.join`, so
  a name like `../x` or an absolute path escaped it (the same bug fixed for `run_go_build` and
  `validate_frontend_code` in #26). It now uses `safe_write`, returns `TEST EXECUTION FAILED` for such names, and
  writes off the event loop.
- Fixes for the six bugs a local Sonar scan reported: the run-context `ContextVar` default is an immutable mapping
  instead of a shared `{}`; `BridgeAgent.run` raises `AgentExecutionError` for an unresolved agent instead of an
  `assert` inside a `try`; `update_documentation` and `execute_test_suite` no longer block the event loop with
  synchronous file I/O.
- Delegated agent calls run under their parent's concurrency permit instead of acquiring a second one, removing
  a possible deadlock when concurrent delegation chains exhaust the limiter.
- `registry.query` passes no deps (instead of `{}`) when an agent has no deps factory, and records the running
  agent's name so `log_activity` no longer logs `agent_name="system"`.
- Prompts no longer claim "no local I/O" (frontend, sre, test_eng) or demand "100% test coverage" (test_eng), and
  the reviewer is asked to verify earlier feedback is resolved rather than to "address" it.
- The generated database migration's trigger is idempotent (`DROP TRIGGER IF EXISTS` before `CREATE TRIGGER`).
- Dependencies: dropped the nonexistent `pydantic-ai-slim[deepseek]` extra and capped `pydantic-ai-slim` at `<2.0`; an unbounded spec made pip backtrack for 25+ minutes (AP-69).
- Quality gate no longer crashes on a failed security audit (it read a nonexistent `vulnerabilities` field);
  the audit's `feedback` now goes to the retry loop.
- Gates fail closed: `AgentAdvice.approved_to_proceed` defaults to false, a CTO agent error blocks the
  pipeline (an explicit human override still applies), `QualityGateResult.passed` is computed from
  `complexity_score <= 60` instead of trusted from the model, and `SecurityReport.score` is bounded 0-100.
- Sandboxing of model-chosen paths and arguments: `read_file`/`list_dir`/`write_file` are confined to
  `ORCHESTRATION_CODEBASE_ROOT` (or CWD); `search_codebase` can no longer be made to run commands via
  ripgrep flags such as `--pre`; `run_gofmt_check`, `run_go_build`, `run_go_vet` and
  `validate_frontend_code` reject paths that escape their root or temp dir; and `safe_path_join` no longer
  accepts sibling directories that share a prefix (e.g. `/repo-evil`).
- `write_file` is no longer attached to 25 of 27 agents. It now sits in an `fs_write` category that no agent
  is assigned; code-facing agents get `read_file`/`list_dir` through `fs_read`.

### Removed
- 21 agents with zero logged runs over 3.5 weeks of production telemetry (10 total runs across 38 agents, none
  for the removed set): the 9 non-technical/utility agents (`accountant`, `asymmetric_reviewer`, `current_events`,
  `region_analyzer`, `weather`, `crypto_oracle`, `holiday_planner`, `market_shark`, `price_analyst` — out of scope
  for an SDLC agent repo), the Platform Intelligence Layer agents (`observer`, `sre_autopilot`, `innovation_scout`,
  `product_strategist` — never wired to an automated trigger), unwired meta-agents (`critic`, `api_contract`,
  `observability_engineer`, `finops`, `release_manager`), and the `frontend_component`/`test_gen`/`go_test`
  duplicates (their prompts folded into `frontend` and `test_eng`). Cuts the registry from 37 to 16 agents and the
  MCP tool surface by more than half. The CrewAI `ResearchCrew`/`crew_research` blueprint, built entirely from
  retired agents, is removed with them; `QaCrew` now runs its test-generation and fix stages through `test_eng`
  instead of the retired `test_gen`/`go_test`. `sre`, `ux`, `docs`, `devops`, `database`, `quality_gate`, `planner`,
  `service_engineer` and `qa_executor` are kept despite being unrun, since they're wired into pipeline stages that
  themselves haven't been exercised end-to-end yet, not unwired.

## [0.2.0]

### Added
- Go and Node toolchains in the image (#15).
- `turso` extra installed in the image (AP-37, #14).
- Optional embedded Turso checkpoint backend (`STATE_BACKEND=turso`) and
  pipeline stage events recorded in Turso (AP-33, AP-34, AP-35; #11, #12).
- `scripts/seed_projects.py` to refresh the vector knowledge base from active
  repos, and a project filter for vector search and `query_context` (#7, #8).
- Makefile and docs on where the agents run (#10).

### Fixed
- Seed script upserts before pruning on the persistent loop and aborts on
  errors without deleting (#9).
