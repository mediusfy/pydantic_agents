import asyncio
import contextlib
import functools
import hmac
import json
import logging
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import glob
import uuid
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any, Literal, get_args

import logfire
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from pydantic_agents.agents.registration import register_all_agents
from pydantic_agents.core import platform_metrics
from pydantic_agents.core.context_engine import retrieve_context
from pydantic_agents.core.exceptions import AgentExecutionError, AgentNotFoundError, PathTraversalError, ValidationError
from pydantic_agents.core.feature_flags import (
    configure_feature_flags,
    evaluate_experiments,
    experiment_variants_var,
    release_info,
    variant_span_attributes,
)
from pydantic_agents.core.limits import run_id_var
from pydantic_agents.core.memory_bridge import get_bridge_status, sync_claude_to_pgvector, sync_memory_to_claude
from pydantic_agents.core.models.execution import ExecutionAdvice, VerificationRun
from pydantic_agents.core.observability import configure_observability
from pydantic_agents.core.registry import STRUCTURED_CONTRACTS, STRUCTURED_ONLY, registry
from pydantic_agents.core.settings import settings
from pydantic_agents.core.utils import serialize_output
from pydantic_agents.core.vector_db import vector_db

logger = logging.getLogger(__name__)

configure_observability()

logging.basicConfig(level=logging.INFO)
# The MCP library logs every request at INFO ("Processing request of type ListToolsRequest"), and the LiteLLM gateway
# lists tools constantly: those lines filled the pod log so that a 3,000-line tail covered only minutes.
logging.getLogger("mcp.server.lowlevel.server").setLevel(logging.WARNING)


def _split_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


_TRUTHY = frozenset({"1", "true", "yes", "on"})
_KNOWN_CONTEXT_DOMAINS: tuple[str, ...] = ("adrs", "architecture", "conventions", "project")


def _dns_rebinding_protection_enabled() -> bool:
    """Accept standard truthy strings ('1', 'true', 'yes', 'on') so MCP_DNS_REBINDING_PROTECTION=true stays enabled."""
    return os.environ.get("MCP_DNS_REBINDING_PROTECTION", "1").strip().lower() in _TRUTHY


def _build_transport_security() -> TransportSecuritySettings:
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=_dns_rebinding_protection_enabled(),
        allowed_hosts=_split_csv(settings.mcp_allowed_hosts),
        allowed_origins=_split_csv(settings.mcp_allowed_origins),
    )


mcp = FastMCP(
    "Orgitration",
    streamable_http_path="/mcp",
    transport_security=_build_transport_security(),
)

# Privileged human/admin MCP surface (/mcp/admin): holds approve_cto_gate, save_adr, and cancel_pipeline_run so
# autonomous coding agents connected to the worker /mcp endpoint cannot self-approve gates or rewrite ADRs.
mcp_admin = FastMCP(
    "OrgitrationAdmin",
    streamable_http_path="/mcp/admin",
    transport_security=_build_transport_security(),
)

# ── Dynamic Agent MCP Tools ──────────────────────────────────────────

# Ensure all agents are registered at boot so we can dynamically discover them
register_all_agents()


# Project names reach the file system (output, checkpoint and approval-marker directories), so they are plain names.
_PROJECT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


def _check_project_name(project_name: str) -> str | None:
    """An error message when a project name is not a plain name, else None."""
    if _PROJECT_NAME.fullmatch(project_name) and ".." not in project_name:
        return None
    return f"Invalid project_name {project_name!r}: use letters, digits, '_', '.' and '-' only (at most 64 characters)."


CONTEXT_HEADING = (
    "Possibly relevant context from the knowledge base (retrieved by similarity; it can describe other projects. "
    "Use it only where it clearly applies to the task below):"
)


async def run_agent_by_name(agent_name: str, request: str, project: str = "") -> str:
    """Run a registered agent by its name, resolving dependencies and tracking telemetry.

    FORTIFIED CONTEXT MANAGEMENT:
    Before running the agent, this function retrieves relevant snippets from the
    vector-indexed context store (ADRs, architecture rules, past decisions) and
    prepends them to the request. This ensures agents are fed exactly the relevant
    context without needing to manually hunt through the file system. ``project`` scopes
    the retrieval to one seeded project; empty searches every project.

    The call goes through ``registry.run`` (permit, timeout, retry, usage caps) and gets its own run id, so its
    model calls are grouped as one session in Langfuse.

    Returns the agent's answer: plain text for text agents, otherwise JSON
    (``BaseModel.model_dump_json()`` for structured results, a JSON array for lists).
    """
    if agent_name in STRUCTURED_ONLY:
        raise ValidationError("Use structured delegation for verification roles")
    if not registry.is_registered(agent_name):
        raise AgentNotFoundError(f"Agent '{agent_name}' not registered")
    if len(request) > settings.agent_request_max_chars:
        raise ValidationError(
            f"Request is {len(request):,} characters, over the {settings.agent_request_max_chars:,} limit "
            "(agent_request_max_chars). This is usually a pasted file, diff or codebase dump rather than a task "
            "description; trim it, or pass a project name so context retrieval can find the relevant pieces "
            "instead of inlining them."
        )

    run_token = run_id_var.set(run_id_var.get() or f"call_{uuid.uuid4().hex[:12]}")
    try:
        # ── Context Enrichment ────────────────────────────────────────────────
        # Pull relevant snippets from the vector-indexed knowledge base unless
        # the agent must assess only caller-supplied records.
        enriched_request = request
        context = ""
        if agent_name != "production_impact":
            with logfire.span("mcp.retrieve_context", agent_name=agent_name, _level="info"):
                context = await retrieve_context(agent_name, request, top_k=3, project=project or None)
                if context:
                    # Retrieved by similarity, so it may concern another project or only share words with the task:
                    # the heading says so, rather than presenting it as context the request comes with.
                    enriched_request = f"{CONTEXT_HEADING}\n{context}\n\n---\n\n{request}"
        # ──────────────────────────────────────────────────────────────────────

        # A/B: a run keeps the variants it was first served, so delegated calls inside it stay in the same arm.
        variants = experiment_variants_var.get()
        variants_token = None
        if variants is None:
            variants = await evaluate_experiments(run_id_var.get() or "")
            variants_token = experiment_variants_var.set(variants)
        span_attrs: dict[str, Any] = {
            "agent_name": agent_name,
            "request_length": len(request),
            "context_retrieved": bool(context),
            "langfuse.session.id": run_id_var.get() or "",
            **variant_span_attributes(variants),
        }
        try:
            with logfire.span("mcp.run_agent", **span_attrs, _level="info"):
                result = await registry.run(agent_name, enriched_request)
                return _tool_result(agent_name, result)
        except Exception as e:
            logger.warning("Agent '%s' failed: %s", agent_name, e)
            raise AgentExecutionError(f"Agent '{agent_name}' failed: {e}", is_retryable=False) from e
        finally:
            if variants_token is not None:
                experiment_variants_var.reset(variants_token)
    finally:
        run_id_var.reset(run_token)
        # The platform_metrics row (duration, tokens, verdict) is written by the agent provider, once per agent run,
        # so pipeline and delegated runs are recorded too and not only the calls that arrive over MCP.


def _tool_result(agent_name: str, result: Any) -> str:
    """The tool's text: the serialized result, or an explanation when a list-valued agent returned nothing.

    A bare ``[]`` (what the BA agent returns for a request that holds no requirement, such as a ping) looks like a
    failure and says nothing about why. Every other result is unchanged, so callers that parse JSON still get JSON.
    """
    output = getattr(result, "output", result)
    if isinstance(output, list) and not output:
        return (
            f"The {agent_name} agent returned no results: nothing in this request was something it produces "
            "(an empty list). Send a concrete task; this is not an error."
        )
    return serialize_output(result)


AGENT_DOCSTRINGS = {
    "ba": "Invokes the Business Analyst (BA) agent to write user stories and requirements.",
    "cto": "Invokes the CTO agent for architectural guidance and advisories.",
    "backend": "Invokes the Backend Engineer agent to generate high-concurrency Go services.",
    "frontend": "Invokes the Frontend Engineer agent to generate user interfaces.",
    "database": "Invokes the Database agent to generate schema migrations and seed scripts.",
    "devops": "Invokes the DevOps agent to generate CI/CD pipelines and docker-compose configurations.",
    "docs": "Invokes the Documentation agent to generate API documentation and READMEs.",
    "sre": "Invokes the SRE agent to generate Kubernetes/Helm infrastructure manifests.",
    "test_eng": "Invokes the Test Engineer agent to run tests and analyze coverage.",
    "review": "Invokes the Code Review agent to verify production readiness and standards.",
    "security": "Invokes the Security agent to audit code and scan for vulnerabilities.",
    "ux": "Invokes the UX Design agent to refine page layout and flow.",
    "quality_gate": "Invokes the Quality Gate agent to check for over-engineering and complexity.",
    "service_engineer": "Invokes the Service Engineer agent to modify existing Go codebases.",
    "planner": "Invokes the Planner agent to create execution plans.",
}


# Appended to every run_<agent> tool description so MCP clients know how to parse the result.
RESULT_FORMAT_NOTE = (
    "\n\nArgs: request (the task); project (optional: the seeded project name whose ADRs, conventions and "
    "architecture notes should be retrieved as context; empty searches every project)."
    "\n\nReturns: plain text for agents that answer in text; otherwise JSON (a structured result such as an "
    "Artifact is a JSON object, a list of results is a JSON array; an agent that finds nothing to return says so in "
    "plain text instead of returning an empty array)."
)


def _register_agent_mcp_tools():
    def make_runner(agent_name: str):
        async def agent_runner(request: str, project: str = "") -> str:
            return await run_agent_by_name(agent_name, request, project=project)

        return agent_runner

    # Generic runners enrich prompts with project data. Source-free specialists must use structured delegation.
    allowed = set(_split_csv(settings.enabled_mcp_agents))
    for name in registry.list_agents():
        if name in STRUCTURED_ONLY or (allowed and name not in allowed):
            continue
        tool_name = f"run_{name}"
        runner = make_runner(name)
        docstring = AGENT_DOCSTRINGS.get(name, f"Invokes the {name} agent to perform its designated task.")
        runner.__doc__ = docstring + RESULT_FORMAT_NOTE
        runner.__name__ = tool_name
        mcp.tool(name=tool_name)(runner)


_register_agent_mcp_tools()

# ── SDLC / Existing Code Tools


def _threaded_tool(fn):
    """Register a blocking function as an async MCP tool that runs in a worker thread.

    FastMCP calls a sync tool directly on the event loop, so the vector store's embed-and-query round trips (up to the
    30 s HTTP timeout) froze every other request and every background pipeline run. The plain function stays
    callable, for scripts and tests.
    """

    @functools.wraps(fn)
    async def runner(*args, **kwargs):
        return await asyncio.to_thread(fn, *args, **kwargs)

    mcp.tool(name=fn.__name__)(runner)
    return fn


def _admin_threaded_tool(fn):
    """Register a blocking admin-only function on ``mcp_admin`` (/mcp/admin), keeping the plain function callable."""

    @functools.wraps(fn)
    async def runner(*args, **kwargs):
        return await asyncio.to_thread(fn, *args, **kwargs)

    mcp_admin.tool(name=fn.__name__)(runner)
    return fn


@_threaded_tool
def search_adrs(query: str) -> str:
    """Search existing Architecture Decision Records (ADRs) to ensure new advice doesn't contradict past rulings."""
    with logfire.span("mcp.search_adrs", query_length=len(query), _level="info"):
        results = vector_db.search("adrs", query)
        if not results:
            return f"No ADRs found for query: {query}"
        return "Found past architectural context:\n" + "\n---\n".join(results)


@_admin_threaded_tool
def save_adr(decision_id: str, content: str, project: str = "") -> str:
    """Save a new Architecture Decision Record (ADR) to the knowledge base.

    ``project`` scopes it to one project's retrieval; empty saves it unscoped. Re-saving a ``decision_id`` replaces
    every chunk it had before.
    """
    with logfire.span("mcp.save_adr", decision_id=decision_id, _level="info"):
        decision_id = decision_id.strip()
        if not decision_id or not content.strip():
            return "ERROR: save_adr needs a decision_id and non-empty content."
        if project and (error := _check_project_name(project)):
            return f"ERROR: {error}"
        # Chunked like seeded files: the embedding model only sees about the first 1 KB of a text, so a whole ADR was
        # indexed (and retrieved) by its opening section alone. Accepted status, so the default ADR filter
        # (which drops `proposed`) keeps it; the project tag makes it visible to project-scoped retrieval.
        chunks = _chunk_text(content)
        # ADR numbers are per project, so a project's ADR-0001 must not replace another's: the set key and the row
        # ids carry the project. An unscoped save keeps the bare id, which is also what older rows used.
        set_key = f"{project}/{decision_id}" if project else decision_id
        base: dict[str, Any] = {"id": decision_id, "adr_id": decision_id, "adr_key": set_key, "status": "accepted"}
        if project:
            base["project"] = project
        try:
            vector_db.replace_document_set(
                "adrs",
                "adr_key",
                set_key,
                chunks,
                [{**base, "chunk": i} for i in range(len(chunks))],
                [set_key if len(chunks) == 1 else f"{set_key}#{i}" for i in range(len(chunks))],
            )
        except Exception as e:  # no database, missing extra or a database error: nothing was saved
            logger.warning("save_adr could not store %r: %s: %s", decision_id, type(e).__name__, e)
            return f"ERROR: ADR {decision_id} was not saved ({type(e).__name__}: {e})."
        return f"Saved ADR {decision_id} successfully ({len(chunks)} chunk{'s' if len(chunks) != 1 else ''})."


def _list_capabilities() -> str:
    """Return the live list of capabilities → agent owners, sorted alphabetically.

    Used to keep the delegate_to_orchestration_agent docstring honest at runtime.
    """
    from pydantic_agents.agents.registration import register_all_agents
    from pydantic_agents.core.registry import registry

    register_all_agents()
    lines = []
    for cap, owners in registry.capabilities():
        primary = owners[0]
        rest = f"  (also: {', '.join(owners[1:])})" if len(owners) > 1 else ""
        lines.append(f"  - {cap}: {primary}{rest}")
    return "\n".join(lines)


async def _manage_verification(run: VerificationRun) -> str:
    """Accept only approved IDs and bounded result states, without context retrieval."""
    from pydantic_agents.core.registry import instrumented_query

    run_id = f"verification_{uuid.uuid4().hex}"
    token = run_id_var.set(run_id)
    try:
        raw = await instrumented_query(
            capability="execution_manager",
            owner="execution_manager",
            prompt=run.model_dump_json(),
            span_name="mcp.manage_verification",
            attributes={"stage": run.stage, "run_id": run_id},
        )
        advice = ExecutionAdvice.parse_payload(raw)
        advice.validate_for(run)
        return json.dumps({"run_id": run_id, "verdict": run.verdict(), "advice": advice.model_dump()})
    except ValueError:
        return "ERROR: invalid verification request or advice"
    except (AgentExecutionError, AgentNotFoundError):
        return "ERROR: execution manager unavailable"
    finally:
        run_id_var.reset(token)


@mcp.tool()
async def delegate_to_orchestration_agent(
    capability: str,
    context: str,
    task: str,
    owner: str | None = None,
) -> str:
    """
    Delegate a heavy-lifting engineering task to the Orgitration autonomous agents.

    Pass a capability string registered via pydantic_agents.agents.registration; common
    ones include 'backend', 'frontend', 'database', 'security', 'review',
    'quality_gate', 'go_test', 'planning', 'sre', 'docs'. The full live list is
    available via the list_orchestration_capabilities tool — call that first if you
    are not sure which capability fits the task.

    For modifying existing code, prefer the 'modify_existing_code' tool.

    If the capability is ambiguous (claimed by multiple agents), pass
    owner=<agent_name> to disambiguate.
    """
    from pydantic_agents.agents.registration import register_all_agents
    from pydantic_agents.agents.verification_tasks import PILOT_TASK, run_pilot_task
    from pydantic_agents.core.exceptions import AgentExecutionError, AgentNotFoundError, AmbiguousCapabilityError
    from pydantic_agents.core.registry import instrumented_query

    register_all_agents()
    if len(context) + len(task) > settings.agent_request_max_chars:
        # The same mispaste guard run_<agent> applies: without it a pasted codebase reached the model here.
        return (
            f"ERROR: context and task are {len(context) + len(task):,} characters together, over the "
            f"{settings.agent_request_max_chars:,} limit (agent_request_max_chars). Pass only the relevant excerpt."
        )
    if task == PILOT_TASK:
        return await run_pilot_task(capability, owner, context)
    if contract := STRUCTURED_CONTRACTS.get(capability):
        schema, fixed_task = contract
        if owner not in (None, capability):
            return "ERROR: invalid verification owner"
        if task != fixed_task:
            if capability == "test_recommendation":
                return "ERROR: expected the fixed recommendation question"
            return "ERROR: invalid verification task"
        try:
            # Validate before tracing and computing the verdict. The registry also protects non-MCP callers.
            request = schema.parse_payload(context)
        except ValueError:
            return "ERROR: invalid verification request"
        if isinstance(request, VerificationRun):
            return await _manage_verification(request)
        context = request.model_dump_json()
        owner = capability
    run_token = run_id_var.set(run_id_var.get() or f"delegate_{uuid.uuid4().hex[:12]}")

    full_prompt = context if capability in STRUCTURED_ONLY else (
        f"Context from IDE:\n<ide_context>\n{context}\n</ide_context>\n\nTask:\n<user_task>\n{task}\n</user_task>"
    )

    try:
        return await instrumented_query(
            capability=capability,
            prompt=full_prompt,
            span_name="mcp.delegate_to_agent",
            attributes={"capability": capability, "context_length": len(context), "task_length": len(task)},
            owner=owner,
        )
    except AgentNotFoundError as e:
        return f"ERROR: {e}\n\nAvailable capabilities:\n{_list_capabilities()}"
    except AmbiguousCapabilityError as e:
        owners_str = ", ".join(e.owners)
        return f"ERROR: {e}\n\nRe-call delegate_to_orchestration_agent with owner=<agent_name> from: {owners_str}"
    except AgentExecutionError as e:
        return f"ERROR: {e}"
    finally:
        run_id_var.reset(run_token)


DevboxCapability = Literal["test_recommendation", "execution_manager"]


@mcp.tool()
async def advise_devbox(capability: DevboxCapability, context: str) -> str:
    """Recommend Go checks from GoObservations or plan/assess a VerificationRun. Pass only source-free JSON."""
    # Keep this grant independent of future registry additions, including for direct Python callers.
    if capability not in get_args(DevboxCapability):
        return "ERROR: unsupported Devbox capability"
    _, task = STRUCTURED_CONTRACTS[capability]
    return await delegate_to_orchestration_agent(capability, context, task)


@mcp.tool()
def list_orchestration_capabilities() -> str:
    """List the Orgitration agent capabilities currently registered, with their owning agent."""
    return "Registered capabilities (capability: primary_agent):\n" + _list_capabilities()


@mcp.tool()
async def run_orchestration_pipeline(
    project_name: str, requirement: str, blueprint: str = "new_feature", framework: str = ""
) -> str:
    """Run the entire multi-agent Orgitration pipeline end-to-end for a given project requirement.

    Because the pipeline can take 10+ minutes, this tool submits the pipeline
    as a background task and returns immediately with a run_id. Poll for
    completion using check_pipeline_status.

    blueprint: one of the catalogue in core/pipeline/config.py (new_feature, quick_backend, docs_update,
    security_review, langgraph_full, langgraph_quick). framework: legacy or langgraph; empty uses the blueprint's
    own framework.
    """
    from pydantic_agents.core.pipeline.config import BLUEPRINTS
    from pydantic_agents.core.pipeline_jobs import submit_pipeline_run

    if error := _check_project_name(project_name):
        return f"ERROR: {error}"
    if blueprint not in BLUEPRINTS:
        return f"ERROR: Unknown blueprint {blueprint!r}. Available: {', '.join(BLUEPRINTS)}"
    run_id = await submit_pipeline_run(project_name, requirement, blueprint=blueprint, framework=framework or None)
    return (
        f"Pipeline run '{run_id}' submitted for project '{project_name}' in the background.\n"
        f"Poll for completion with: check_pipeline_status(run_id='{run_id}')"
    )


@mcp.tool()
async def check_pipeline_status(run_id: str) -> str:
    """Check the status of a background pipeline run.

    Returns current status (pending/running/completed/failed/interrupted) and any result. A run cut off by a
    server restart shows as interrupted; continue it with resume_pipeline_run. With the Turso state backend it
    also lists each stage's verdict per attempt.
    """
    from pydantic_agents.core.pipeline_jobs import get_run

    run = await get_run(run_id)
    if not run:
        return f"No pipeline run found with id '{run_id}'."

    line = f"Run ID: {run_id}\nStatus: {run['status']}\n"
    if run.get("result"):
        line += f"Result: {run['result']}\n"
    if run.get("error"):
        line += f"Error: {run['error']}\n"
    if run.get("completed_at"):
        from datetime import datetime

        dt = datetime.fromisoformat(run["completed_at"])
        line += f"Completed at: {dt.strftime('%Y-%m-%d %H:%M:%S')}\n"
        elapsed = run.get("elapsed_seconds", 0)
        line += f"Elapsed: {elapsed:.1f}s\n"
    from pydantic_agents.core.adapters.stage_events import stage_event_summary

    # Per-stage verdicts and retries, from the Turso audit log (empty with the disk backend).
    line += await asyncio.to_thread(stage_event_summary, str(run.get("project") or ""), run_id)
    return line


@mcp.tool()
async def resume_pipeline_run(run_id: str) -> str:
    """Resume an interrupted, failed or cancelled pipeline run under the same run_id, from its checkpoints."""
    from pydantic_agents.core.pipeline_jobs import resume_pipeline_run as resume

    resumed = await resume(run_id)
    if resumed is None:
        return f"Run '{run_id}' is unknown, still running or already completed; nothing to resume."
    return f"Run '{resumed}' resumed in the background. Poll with check_pipeline_status(run_id='{resumed}')."


_ACTIVE_APPROVABLE_STATUSES = frozenset({"waiting_cto_approval", "running", "pending"})


async def _resolve_approvable_run(project_name: str, run_id: str) -> tuple[str, str | None]:
    """Return ``(resolved_run_id, None)`` for an active run on ``project_name``, or ``("", error_message)``."""
    from pydantic_agents.core.pipeline_jobs import PIPELINE_RUNS, STATUS_WAITING_CTO, get_run

    cleaned = run_id.strip()
    if cleaned:
        run = PIPELINE_RUNS.get(cleaned) or await get_run(cleaned)
        if not run:
            return "", f"ERROR: Unknown run_id {cleaned!r}."
        if run.get("project") != project_name:
            return "", f"ERROR: Run '{cleaned}' belongs to project {run.get('project')!r}, not {project_name!r}."
        status = run.get("status")
        if status not in _ACTIVE_APPROVABLE_STATUSES:
            return "", f"ERROR: Run '{cleaned}' is already {status} and is not waiting for CTO approval."
        return cleaned, None

    waiting = [
        rid
        for rid, rec in PIPELINE_RUNS.items()
        if rec.get("project") == project_name and rec.get("status") == STATUS_WAITING_CTO
    ]
    candidates = waiting or [
        rid
        for rid, rec in PIPELINE_RUNS.items()
        if rec.get("project") == project_name and rec.get("status") in _ACTIVE_APPROVABLE_STATUSES
    ]
    if len(candidates) > 1:
        joined = ", ".join(sorted(candidates))
        return "", f"ERROR: Multiple active runs for project '{project_name}' ({joined}); pass run_id explicitly."
    if len(candidates) == 1:
        return candidates[0], None
    return "", f"ERROR: No active pipeline run for project '{project_name}' is waiting for CTO approval; pass run_id."


@mcp_admin.tool()
async def approve_cto_gate(
    project_name: str,
    approved: bool = True,
    adr_id: str = "",
    adr_content: str = "",
    run_id: str = "",
) -> str:
    """Approve (or reject) the CTO gate of a project's pipeline run that is waiting for approval.

    Exposed exclusively on ``/mcp/admin`` (requires ``MCP_ADMIN_TOKEN``). Binds the marker atomically to the
    target ``run_id`` so late approvals cannot wave through future runs and concurrent runs cannot steal markers.
    """
    from pydantic_agents.core.cto_gate import write_approval

    if error := _check_project_name(project_name):
        return f"ERROR: {error}"
    if approved and not adr_id.strip():
        return "ERROR: approved=true requires adr_id (the decision record this approval is recorded under)."
    if adr_content.strip() and not adr_id.strip():
        return "ERROR: adr_content requires adr_id (nothing to save it under)."
    target_run_id, run_err = await _resolve_approvable_run(project_name, run_id)
    if run_err:
        return run_err
    if adr_content.strip():
        try:
            saved = await asyncio.to_thread(save_adr, adr_id.strip(), adr_content, project_name)
        except Exception as e:
            logger.exception("save_adr failed for %r during approve_cto_gate", adr_id)
            return f"ERROR: save_adr failed ({e}); the CTO gate was not approved so it can be retried."
        if saved.startswith("ERROR"):
            return f"{saved} The CTO gate was not approved so it can be retried."
    path = write_approval(project_name, approved, run_id=target_run_id, adr_id=adr_id.strip())
    suffix = f", ADR {adr_id.strip()} saved" if adr_content.strip() else ""
    return (
        f"CTO gate for '{project_name}' (run '{target_run_id}') set to "
        f"{'approved' if approved else 'rejected'} ({path.name}){suffix}."
    )


@mcp_admin.tool()
async def cancel_pipeline_run(run_id: str) -> str:
    """Cancel a running background pipeline run by its run_id.

    Sends a cancellation request to the background task.  If the task is
    already done (completed, failed, or already cancelled), reports its
    current status.
    """
    from pydantic_agents.core.pipeline_jobs import PIPELINE_RUNS, cancel_run, get_run

    run = PIPELINE_RUNS.get(run_id) or await get_run(run_id)
    if not run:
        return f"No pipeline run found with id '{run_id}'."

    if cancel_run(run_id):
        return f"Cancellation sent for run '{run_id}'."
    return f"Run '{run_id}' is already {run['status']}. No cancellation needed."


def _failed_dependencies(task: Any, results: dict[str, str]) -> list[str]:
    return [d for d in task.dependencies if results.get(d, "").startswith("ERROR")]


def _task_prompt(task: Any, results: dict[str, str]) -> str:
    """The task's prompt, extended with the results of the tasks it depends on."""
    if not task.dependencies:
        return task.prompt
    upstream = "\n\n".join(f"[{d}]\n{results.get(d, '')}" for d in task.dependencies)
    return f"{task.prompt}\n\nResults of the tasks this depends on:\n{upstream}"


async def _run_plan_task(task: Any, results: dict[str, str]) -> None:
    """Run one plan task into ``results``; a failure is recorded as an ``ERROR:`` result, never raised."""
    from pydantic_agents.core.registry import instrumented_query

    failed_deps = _failed_dependencies(task, results)
    if failed_deps:
        results[task.id] = f"ERROR: skipped, dependency failed: {', '.join(failed_deps)}"
        return
    try:
        results[task.id] = await instrumented_query(
            capability=task.capability,
            prompt=_task_prompt(task, results),
            span_name="mcp.plan_task",
            attributes={"task_id": task.id, "capability": task.capability},
        )
    except Exception as e:
        results[task.id] = f"ERROR: {e}"


async def _execute_plan(plan: Any) -> dict[str, str] | str:
    """Run the plan's tasks in dependency order; returns the results, or a message when the plan cannot progress."""
    completed: set[str] = set()
    results: dict[str, str] = {}
    while len(completed) < len(plan.tasks):
        batch = [t for t in plan.tasks if t.id not in completed and all(dep in completed for dep in t.dependencies)]
        if not batch:
            plan_json = plan.model_dump_json(indent=2)
            return f"Plan execution stuck — possible circular dependency.\nPlan: {plan_json}"
        await asyncio.gather(*[_run_plan_task(t, results) for t in batch])
        completed.update(t.id for t in batch)
    return results


def _plan_summary(goal: str, plan: Any, results: dict[str, str]) -> str:
    lines = [f"## Plan Execution: {goal}", ""]
    for t in plan.tasks:
        status = "✗" if results.get(t.id, "").startswith("ERROR") else "✓"
        lines.append(f"  {status} {t.id} ({t.capability}): {t.prompt[:80]}...")
        lines.append(f"     → {results.get(t.id, 'no result')[:200]}")
    return "\n".join(lines)


@mcp.tool()
async def plan_and_execute(goal: str) -> str:
    """Creates a plan to achieve a high-level goal and executes all tasks in dependency order.

    A task's prompt is extended with the results of the tasks it depends on, so dependencies carry data and not
    only order. A task whose dependency failed is skipped and reported as such.
    """
    with logfire.span("mcp.plan_and_execute", goal_length=len(goal), _level="info"):
        run_token = run_id_var.set(run_id_var.get() or f"plan_{uuid.uuid4().hex[:12]}")
        try:
            plan_response = await registry.run("planner", f"Create a plan to achieve this goal: {goal}")
            plan = plan_response.output
            results = await _execute_plan(plan)
        finally:
            run_id_var.reset(run_token)
        if isinstance(results, str):
            return results
        return _plan_summary(goal, plan, results)


@mcp.tool()
async def modify_existing_code(change_description: str, codebase_path: str = "") -> str:
    """
    Modify EXISTING Go backend code through a multi-agent pipeline.
    Use this when you have an existing Go service that needs changes — adding handlers,
    wiring dependencies, refactoring, fixing bugs, adding tracing, or extending features.

    This runs: service_engineer → test_engineer → deterministic verification (go build/vet/test on the changed
    tree) → quality_gate + review in parallel. Each gate reads the verification report.

    The changed files are written under generated-app/<codebase name>/ (they are not applied to the codebase);
    the result lists where.

    Args:
        change_description: What to change and why (e.g., "Add OpenTelemetry tracing
            to the ProcessMessage handler in internal/service/message.go")
        codebase_path: Path to the existing codebase root. Leave empty to auto-detect.
    """
    with logfire.span(
        "mcp.modify_existing_code",
        change_description_length=len(change_description),
        codebase_path=codebase_path or "auto-detect",
        _level="info",
    ):
        from pydantic_agents.agents.registration import register_all_agents
        from pydantic_agents.core.existing_code_handler import format_result_summary, run_existing_code_pipeline

        if codebase_path:
            try:
                resolved_root = _check_codebase_root(codebase_path)
            except PathTraversalError as e:
                return f"Error: {e}"
            codebase_path = str(resolved_root)

        register_all_agents()

        result = await run_existing_code_pipeline(
            change_description=change_description,
            codebase_path=codebase_path,
            run_tests=True,
            run_quality_gate=True,
            run_review=True,
        )

        return format_result_summary(result)


@mcp.tool()
async def scaffold_and_build_service(
    service_name: str,
    bounded_context: str,
    requirement: str = "",
    background: bool = False,
) -> str:
    """
    Scaffold and build a new backend service from scratch using the full Orgitration pipeline.
    This runs the BA → Advisory → Implementation → Test → SRE → Review pipeline.

    Pass ``background=True`` (or call ``run_orchestration_pipeline``) to submit asynchronously and poll with
    ``check_pipeline_status`` instead of holding the MCP request open for 10+ minutes.
    """
    name_err = _check_project_name(service_name)
    if name_err:
        return f"Error: {name_err}"
    requirement = requirement or f"Build a {service_name} service for {bounded_context} bounded context."
    with logfire.span(
        "mcp.scaffold_service",
        service_name=service_name,
        bounded_context=bounded_context,
        background=background,
        _level="info",
    ):
        if background:
            from pydantic_agents.core.pipeline_jobs import submit_pipeline_run

            run_id = await submit_pipeline_run(service_name, requirement, blueprint="new_feature")
            return (
                f"Service '{service_name}' scaffolding pipeline submitted in the background (run_id='{run_id}').\n"
                f"Poll for completion with: check_pipeline_status(run_id='{run_id}')"
            )
        from pydantic_agents.core.pipeline.config import PipelineConfig
        from pydantic_agents.core.pipeline.factory import build_pipeline

        config = PipelineConfig(
            project=service_name,
            step="all",
            resume=False,
            auto_yes=True,
            requirement=requirement,
        )
        pipeline = build_pipeline(config)
        state = await pipeline.execute()
        if not getattr(state, "approved", False):
            failure = getattr(state, "failure_report", None)
            reason = failure.trace if failure is not None else "pipeline finished without gate approval"
            return (
                f"Error: Service '{service_name}' scaffolding pipeline did not pass gates ({reason}). "
                "Unapproved artifacts were not written."
            )
        out = Path(settings.output_dir) / service_name
        return f"Service '{service_name}' scaffolding pipeline completed. Artifacts in {out}/."


# ── Vector DB Tools ────────────────────────────────


def _split_oversized(para: str, max_chars: int) -> tuple[list[str], str]:
    """Hard-split a paragraph on whitespace: the full-size pieces and the remainder (at most ``max_chars``)."""
    pieces: list[str] = []
    while len(para) > max_chars:
        cut = para.rfind(" ", 0, max_chars)
        cut = cut if cut > 0 else max_chars
        pieces.append(para[:cut].strip())
        para = para[cut:].strip()
    return pieces, para


def _text_units(text: str, max_chars: int) -> Iterator[tuple[bool, str]]:
    """The (standalone, text) units of a document. Pieces of an oversized paragraph stand alone; every other
    paragraph can be packed together with its neighbours."""
    for raw in text.split("\n\n"):
        para = raw.strip()
        if not para:
            continue
        pieces, para = _split_oversized(para, max_chars)
        for piece in pieces:
            yield True, piece
        yield False, para


def _chunk_text(text: str, max_chars: int = 900) -> list[str]:
    """Split text into chunks of at most ``max_chars`` on paragraph boundaries.

    The embedding model only sees roughly the first 256 word pieces (~1 KB), so
    whole long files would be indexed by their opening section alone.
    """
    chunks: list[str] = []
    current = ""
    for standalone, unit in _text_units(text, max_chars):
        if standalone:  # an oversized paragraph's pieces close the chunk in progress
            if current:
                chunks.append(current)
                current = ""
            chunks.append(unit)
        elif current and len(current) + len(unit) + 2 > max_chars:
            chunks.append(current)
            current = unit
        else:
            current = f"{current}\n\n{unit}" if current else unit
    if current:
        chunks.append(current)
    return chunks


_AGENTS_DIR = ".agents"
_SEED_SKIP_DIRS = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "site-packages",
        "vendor",
        "dist",
        "build",
        "__pycache__",
        ".tox",
        ".terraform",
        ".worktrees",
    }
)


def _seed_patterns(root: str) -> list[str]:
    join = os.path.join
    return [
        join(root, _AGENTS_DIR, "rules", "**", "*.md"),
        join(root, _AGENTS_DIR, "workflows", "**", "*.md"),
        join(root, "**", "ARCHITECTURE*.md"),
        join(root, "**", "CONVENTIONS*.md"),
        join(root, "**", "CODING_STANDARDS*.md"),
        join(root, "**", "CONTRIBUTING*.md"),
        join(root, "**", "*.adr"),
        join(root, "*.md"),
    ]


def _seed_domain(rel: str, filename: str) -> str:
    """The knowledge domain a context file belongs to, from its lower-cased relative path."""
    if "rule" in rel or "convention" in rel:
        return "conventions"
    if "adr" in rel or "architecture" in rel:
        return "adrs"
    if "workflow" in rel or "pipeline" in rel or "readme" in filename.lower():
        return "project"
    return "architecture"


def _seed_files(root: str) -> list[tuple[str, str]]:
    """The (path, relative path) of every context file under ``root``.

    Vendored directories are skipped, and so is anything that resolves outside ``root`` (a symlink must not pull
    in files from elsewhere on the machine).
    """
    real_root = Path(root).resolve()
    found: list[tuple[str, str]] = []
    seen: set[Path] = set()
    for pattern in _seed_patterns(root):
        for fp in glob.glob(pattern, recursive=True):
            rel = os.path.relpath(fp, root)
            if not os.path.isfile(fp) or _SEED_SKIP_DIRS.intersection(rel.split(os.sep)):
                continue
            resolved = Path(fp).resolve()
            if resolved.is_relative_to(real_root) and resolved not in seen:
                seen.add(resolved)
                found.append((fp, rel))
    return found


def _index_seed_file(fp: str, rel: str, project: str) -> bool:
    """Chunk one file into the vector DB; False when it is empty."""
    with open(fp, encoding="utf-8") as f:
        content = f.read()
    if not content.strip():
        return False
    rel = rel.lower()
    domain = _seed_domain(rel, os.path.basename(fp))
    sanitized = rel.replace("/", "::").replace(chr(92), "::")
    chunks = _chunk_text(content)
    vector_db.add_documents(
        domain,
        chunks,
        [{"source": fp, "domain": domain, "file": rel, "project": project, "chunk": i} for i in range(len(chunks))],
        [f"{project}:file:{sanitized}#{i}" for i in range(len(chunks))],
    )
    return True


def seed_project_files(project_path: str, project: str = "") -> str:
    """Index a project's context files into the vector DB. No path restriction: for trusted callers such as
    ``scripts/seed_projects.py``. The MCP tool ``seed_project_context`` checks the path first."""
    project = project or os.path.basename(os.path.normpath(project_path))
    files_indexed = 0
    errors: list[str] = []
    for fp, rel in _seed_files(project_path):
        try:
            files_indexed += _index_seed_file(fp, rel, project)
        except Exception as e:
            errors.append(f"{fp}: {e}")

    summary = f"Indexed {files_indexed} files into vector DB"
    if files_indexed > 0:
        summary += " across domains: conventions, adrs, project, architecture"
    if errors:
        summary += f"\nErrors: {len(errors)}"
        for err in errors[:5]:
            summary += f"\n  - {err}"
    return summary


def _allowed_seed_roots() -> list[Path]:
    """Directories the MCP seeding tool may read: ``SEED_ROOTS`` (os.pathsep-separated) or the output directory."""
    configured = [r for r in settings.seed_roots.split(os.pathsep) if r.strip()]
    return [Path(r).expanduser().resolve() for r in configured or [str(settings.output_dir)]]


def _check_seed_root(project_path: str) -> Path:
    """The resolved project path, if it sits inside an allowed root; raises PathTraversalError otherwise."""
    candidate = Path(project_path).expanduser().resolve()
    if not any(candidate.is_relative_to(root) for root in _allowed_seed_roots()):
        raise PathTraversalError("project_path is outside the directories this server may read (set SEED_ROOTS)")
    return candidate


def _check_codebase_root(codebase_path: str) -> Path:
    """The resolved codebase path, if inside ``SEED_ROOTS``, ``output_dir``, or ``ORCHESTRATION_CODEBASE_ROOT``."""
    candidate = Path(codebase_path).expanduser().resolve()
    allowed = list(_allowed_seed_roots())
    env_root = os.environ.get("ORCHESTRATION_CODEBASE_ROOT", "").strip()
    if env_root:
        allowed.append(Path(env_root).expanduser().resolve())
    if not any(candidate.is_relative_to(root) for root in allowed):
        raise PathTraversalError(
            "codebase_path is outside the directories this server may access "
            "(set SEED_ROOTS or ORCHESTRATION_CODEBASE_ROOT)"
        )
    return candidate


@_threaded_tool
def seed_project_context(project_path: str, project: str = "") -> str:
    """Seed the vector DB with project files (rules, workflows, READMEs, ADRs).

    Scans the given project path for relevant context files (.md, .adr, rules/) and
    indexes them into the vector DB so agent context retrieval can find them. The path must be
    inside the server's allowed directories (``SEED_ROOTS``, default the output directory).

    Args:
        project_path: Absolute path to the project root (e.g., /Users/jocham/programming/projects/mediusfy/platform)
        project: Project name used to namespace document ids and tag metadata so several
                 repos can share the store without overwriting each other's README.md etc.
                 Defaults to the basename of project_path.
    """
    try:
        root = _check_seed_root(project_path)
    except PathTraversalError as e:
        return f"Error: {e}"
    return seed_project_files(str(root), project or os.path.basename(os.path.normpath(project_path)))


@_threaded_tool
def query_context(query: str, domain: str = "", top_k: int = 5, project: str = "") -> str:
    """Query the vector DB directly for relevant context about any topic.

    Searches all knowledge domains (or a specific one) and returns
    the most relevant snippets.

    Args:
        query: What to search for (e.g., "favorites system", "settings panel")
        domain: Optional domain filter (adrs, architecture, conventions, project).
                Empty string searches all domains.
        top_k: Max results per domain (default 5)
        project: Optional project filter (e.g. "openclaw", "modulex", "infrastructure"), matching the
                 name the documents were seeded under. Empty string searches all projects.
    """
    if domain and domain not in _KNOWN_CONTEXT_DOMAINS:
        return f"Invalid domain {domain!r}: must be one of {', '.join(_KNOWN_CONTEXT_DOMAINS)} (or empty for all)."
    domains = [domain] if domain else list(_KNOWN_CONTEXT_DOMAINS)
    all_results: list[str] = []
    for d in domains:
        all_results.extend(_query_domain(d, query, top_k, project))

    if not all_results:
        return f"No context found for: {query}"

    return "\n".join(all_results)


def _query_domain(domain: str, query: str, top_k: int, project: str) -> list[str]:
    """The formatted lines one domain contributes to ``query_context``: nothing, snippets, or its error."""
    with logfire.span("mcp.query_context", domain=domain, query_length=len(query), _level="info"):
        try:
            results = vector_db.search(domain, query, n_results=top_k, project=project or None)
        except Exception as e:
            return [f"[Domain {domain}] Error: {e}"]
    if not results:
        return []
    lines = [f"\n=== Domain: {domain} ==="]
    lines.extend(f"[{i}] {r[:300] + '...' if len(r) > 300 else r}" for i, r in enumerate(results, 1))
    return lines


# ── Cross-Runtime Memory Bridge Tools ─────────────────────────────────────


@_threaded_tool
def sync_memory(all_runtimes: bool = True, max_entries: int = 50) -> str:
    """Sync memory across all agent runtimes (pgvector ↔ Claude Code ↔ Antigravity).

    First pushes recent pgvector activity logs into Claude Code's agent-memory
    files and Antigravity's implicit memory. Then pulls Claude Code's memory
    back into pgvector for discovery by Orgitration agents.

    Args:
        all_runtimes: If True, sync to both Claude Code and Antigravity.
                      If False, only sync pgvector → Claude Code.
        max_entries: Max recent pgvector entries to process.
    """
    with logfire.span("mcp.sync_memory", all_runtimes=all_runtimes, _level="info"):
        synced_count = sync_memory_to_claude(max_entries=max_entries, include_antigravity=all_runtimes)
        pulled_count = sync_claude_to_pgvector(max_entries)

    return (
        f"Memory sync complete:\n"
        f"  pgvector → Claude Code: {synced_count} entries\n"
        f"  Claude Code → pgvector: {pulled_count} entries"
    )


@_threaded_tool
def memory_bridge_status() -> str:
    """Get the current status of all memory systems (pgvector, Claude Code, Antigravity).

    Reports how many memory files each Claude Code agent has, how many
    Antigravity implicit entries exist, and pgvector table health.
    """
    status = get_bridge_status()
    return (
        f"Memory Bridge Status:\n"
        f"  Claude Code agents: {len(status.get('claude_agent_memory', {}))}\n"
        f"  Claude memory files: {status.get('claude_agent_memory', {})}\n"
        f"  Antigravity implicit entries: {status.get('antigravity_implicit_count', 0)}\n"
        f"  pgvector tables active: {list(status.get('pgvector_tables', {}).keys())}\n"
        f"  Runtime: Orgitration ↔ Claude Code ↔ Antigravity"
    )


@mcp.tool()
async def agent_usage_summary(days: int = 7, agent: str = "") -> str:
    """Read-only usage summary from platform_metrics: per agent runs, success rate, p50/p95 duration, tokens,
    verdict pass/fail counts and the last failure time. `days` is clamped to 1..90; `agent` filters to one agent.
    Only runs through the agent provider are recorded."""
    with logfire.span("mcp.agent_usage_summary", days=days, agent=agent, _level="info"):
        return await platform_metrics.usage_summary(days, agent)


# ── HTTP / Streamable-HTTP + Admin ASGI Application ───────────────────────


def _configured_tokens() -> tuple[str, str]:
    worker = (os.environ.get("MCP_AUTH_TOKEN") or settings.mcp_auth_token or "").strip()
    admin = (os.environ.get("MCP_ADMIN_TOKEN") or settings.mcp_admin_token or "").strip()
    return worker, admin


def _extract_bearer(headers: list[tuple[bytes, bytes]]) -> str | None:
    for key, value in headers:
        if key.lower() == b"authorization":
            decoded = value.decode("latin-1", errors="ignore").strip()
            scheme, _, token = decoded.partition(" ")
            if scheme.lower() == "bearer" and token.strip():
                return token.strip()
            return None
    return None


async def _send_json_error(send: Any, status: int, message: str, *, www_authenticate: bool = False) -> None:
    body = json.dumps({"error": message}).encode("utf-8")
    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
    ]
    if www_authenticate:
        headers.append((b"www-authenticate", b"Bearer"))
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


_ADMIN_PATH_PREFIX = "/mcp/admin"
_REPEATED_SLASHES = re.compile(r"/{2,}")


def _is_admin_path(path: str) -> bool:
    """True for ``/mcp/admin`` and anything beneath it, after collapsing repeated slashes and ignoring case.

    Errs toward admin: a spelling such as ``//mcp/admin/`` or ``/MCP/Admin`` is held to the admin token even though
    the router would not serve it, so no variant can reach the admin app with only the worker token.
    """
    normalized = _REPEATED_SLASHES.sub("/", path).lower()
    return normalized == _ADMIN_PATH_PREFIX or normalized.startswith(_ADMIN_PATH_PREFIX + "/")


def _authorize_request(path: str, bearer: str | None) -> tuple[int, str, bool] | None:
    """Return ``None`` when permitted, or ``(http_status, message, include_www_authenticate)`` when denied."""
    if path in ("/healthz", "/version"):
        return None
    worker_token, admin_token = _configured_tokens()
    is_admin_route = _is_admin_path(path)
    if is_admin_route:
        if not admin_token:
            return 503, "Admin MCP endpoint is disabled (set MCP_ADMIN_TOKEN).", False
        if not bearer:
            return 401, "Missing Bearer token for /mcp/admin.", True
        if hmac.compare_digest(bearer, admin_token):
            return None
        if worker_token and hmac.compare_digest(bearer, worker_token):
            return 403, "Forbidden: worker token is not permitted on /mcp/admin.", False
        return 401, "Invalid Bearer token for /mcp/admin.", True

    if not worker_token:
        return None
    if not bearer:
        return 401, "Missing Bearer token.", True
    if hmac.compare_digest(bearer, worker_token) or (admin_token and hmac.compare_digest(bearer, admin_token)):
        return None
    return 401, "Invalid Bearer token.", True


class _MCPBearerAuthMiddleware:
    """Pure-ASGI Bearer token guard separating worker routes (/mcp, /sse) from fail-closed /mcp/admin."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        bearer = _extract_bearer(scope.get("headers") or [])
        denial = _authorize_request(scope.get("path", ""), bearer)
        if denial is not None:
            status, msg, challenge = denial
            await _send_json_error(send, status, msg, www_authenticate=challenge)
            return
        await self.app(scope, receive, send)


def create_http_app() -> Any:
    """Build the ASGI app: Streamable HTTP (/mcp), fail-closed admin (/mcp/admin), /sse, /healthz and /version."""
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    worker_token, _ = _configured_tokens()
    if not worker_token:
        logger.warning(
            "MCP_AUTH_TOKEN is not set: /mcp and /sse accept unauthenticated requests. "
            "Set it on any shared or cluster deployment; /mcp/admin stays fail-closed regardless."
        )

    from pydantic_agents.core.healthcheck import validate_state_backend

    # Cheap and local (no network): say at startup when checkpoints will not survive a restart.
    for problem in validate_state_backend():
        logger.warning("Checkpoint storage: %s", problem)

    # FastMCP keeps one StreamableHTTPSessionManager per server and its run() works only once,
    # so a second factory call (tests, or a reload) would fail at startup. Each app gets fresh
    # ones, and its lifespan runs the managers its own routes were built with (captured below),
    # not whatever the servers hold when it starts. `_session_manager` is private FastMCP state:
    # fail loudly if an upgrade renames it rather than silently keep the shared manager.
    for server in (mcp, mcp_admin):
        if not hasattr(server, "_session_manager"):
            raise RuntimeError("FastMCP no longer has _session_manager; update create_http_app")
        server._session_manager = None
    worker_streamable = mcp.streamable_http_app()
    admin_streamable = mcp_admin.streamable_http_app()
    worker_manager = mcp.session_manager
    admin_manager = mcp_admin.session_manager
    worker_sse = mcp.sse_app()

    async def healthz(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    release = release_info()

    async def version(_request: Request) -> JSONResponse:
        return JSONResponse(release, headers={"Cache-Control": "no-store"})

    configure_feature_flags()

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        async with contextlib.AsyncExitStack() as stack:
            await stack.enter_async_context(worker_manager.run())
            await stack.enter_async_context(admin_manager.run())
            yield

    routes = [
        Route("/healthz", endpoint=healthz, methods=["GET"]),
        Route("/version", endpoint=version, methods=["GET"]),
        *worker_streamable.routes,
        *admin_streamable.routes,
        # Legacy SSE transport, kept while the LiteLLM gateway still connects over /sse; drop once it uses /mcp.
        *worker_sse.routes,
    ]
    starlette_app = Starlette(debug=mcp.settings.debug, routes=routes, lifespan=lifespan)
    return _MCPBearerAuthMiddleware(starlette_app)


if __name__ == "__main__":
    mcp.run()
