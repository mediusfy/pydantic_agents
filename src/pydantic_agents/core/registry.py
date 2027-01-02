import asyncio
import logging
from collections.abc import Callable
from typing import Any

import logfire
from pydantic_ai import Agent

from pydantic_agents.core.exceptions import (
    AgentExecutionError,
    AgentNotFoundError,
    AmbiguousCapabilityError,
)
from pydantic_agents.core.limits import llm_semaphore, run_id_var
from pydantic_agents.core.models.execution import MANAGER_TASK, ExecutionAdvice, VerificationRun
from pydantic_agents.core.models.verification import RECOMMENDATION_TASK, ClosedMessage, GoObservations
from pydantic_agents.core.session_recorder import current_run_context
from pydantic_agents.core.settings import settings
from pydantic_agents.core.utils import serialize_output

logger = logging.getLogger(__name__)

# These roles use their own name as their sole capability. Generic prompts cannot carry their closed JSON.
STRUCTURED_CONTRACTS: dict[str, tuple[type[ClosedMessage], str]] = {
    "test_recommendation": (GoObservations, RECOMMENDATION_TASK),
    "execution_manager": (VerificationRun, MANAGER_TASK),
}
STRUCTURED_ONLY = frozenset(STRUCTURED_CONTRACTS)


class AgentRegistry:
    def __init__(self) -> None:
        self._agents: dict[str, tuple[Agent[Any, Any], list[str], Callable | None, Callable | None]] = {}
        # capability -> ordered list of agent names that claim it.
        # Multiple owners are *allowed* but query() will refuse to pick for you;
        # callers must pass owner=<agent_name> to disambiguate.
        self._cap_index: dict[str, list[str]] = {}
        self._initialized: set[str] = set()

        from pydantic_agents.core.adapters.agents import PydanticAIAgentProvider

        self._provider = PydanticAIAgentProvider()

    def register(
        self,
        name: str,
        agent: Agent[Any, Any],
        capabilities: list[str],
        deps_factory: Callable | None = None,
        post_process_hook: Callable | None = None,
    ):
        if name in self._agents:
            raise ValueError(f"Agent '{name}' is already registered.")
        if getattr(agent, "name", None) is None:
            agent.name = name
        self._agents[name] = (agent, capabilities, deps_factory, post_process_hook)
        for cap in capabilities:
            owners = self._cap_index.setdefault(cap, [])
            if owners:
                # Escalated from WARNING to ERROR: overlapping capabilities are now
                # a hard config issue because query() will refuse to guess.
                logger.error(
                    "Capability '%s' is now claimed by multiple agents %s; "
                    "callers must pass owner=<agent_name> to query().",
                    cap,
                    [*owners, name],
                )
            owners.append(name)
        # Lazy tool wiring is keyed on agent name; clear any stale entry from a prior register/unregister cycle.
        self._initialized.discard(name)

    def unregister(self, name: str):
        agent_tuple = self._agents.pop(name, None)
        if agent_tuple:
            for cap in agent_tuple[1]:
                owners = self._cap_index.get(cap)
                if not owners:
                    continue
                if name in owners:
                    owners.remove(name)
                if not owners:
                    self._cap_index.pop(cap, None)
        self._initialized.discard(name)

    def owners_of(self, capability: str) -> list[str]:
        """Return the ordered list of agent names that claim a capability.

        Empty list means no agent provides it.
        """
        return list(self._cap_index.get(capability, []))

    def is_registered(self, name: str) -> bool:
        """Whether an agent with this name is currently in the registry."""
        return name in self._agents

    def capabilities(self) -> list[tuple[str, list[str]]]:
        """Return (capability, owners) pairs in stable (sorted) order.

        Useful for building human-facing lists (e.g. MCP capability tools)
        without reaching into the private index.
        """
        return [(cap, list(owners)) for cap, owners in sorted(self._cap_index.items())]

    def get(self, name: str) -> Any:
        agent_tuple = self._agents.get(name)
        if agent_tuple is None:
            raise ValueError(f"Agent '{name}' is not registered.")

        agent = agent_tuple[0]
        if name not in self._initialized:
            self._lazy_init(name, agent)
            self._initialized.add(name)
        return agent

    def _lazy_init(self, name: str, agent: Agent[Any, Any]):
        from pydantic_agents.core.tool_assignments import get_tool_categories
        from pydantic_agents.core.tools import apply_tools

        categories = get_tool_categories(name)
        if categories:
            apply_tools(agent, categories)

    def list_agents(self) -> list[str]:
        return list(self._agents.keys())

    def items(self):
        return self._agents.items()

    def _resolve_owner(self, capability: str, owner: str | None) -> str:
        """Pick the agent that should serve a capability call.

        - No owners registered → AgentNotFoundError.
        - ``owner`` pinned and registered for the capability → use it.
        - ``owner`` pinned but not registered for the capability → AgentNotFoundError.
        - ``owner`` omitted, single owner → use it.
        - ``owner`` omitted, multiple owners → AmbiguousCapabilityError.
        """
        owners = self._cap_index.get(capability)
        if not owners:
            raise AgentNotFoundError(f"No agent found for capability '{capability}'")
        if owner is not None:
            if owner not in owners:
                raise AgentNotFoundError(
                    f"Agent '{owner}' does not provide capability '{capability}'. Available owners: {owners}"
                )
            return owner
        if len(owners) > 1:
            raise AmbiguousCapabilityError(capability, owners)
        return owners[0]

    async def _execute_with_context(
        self,
        name: str,
        agent: Agent[Any, Any],
        prompt: str,
        *,
        deps: Any = None,
        timeout_seconds: float | None = None,
        usage: Any = None,
    ) -> Any:
        if getattr(agent, "name", None) is None:
            agent.name = name
        existing = current_run_context.get() or {}
        visited: frozenset[str] = frozenset({*(existing.get("visited_agents") or ()), name})
        chain: tuple[str, ...] = (*(existing.get("delegation_chain") or ()), name)
        child_sem = asyncio.Semaphore(max(1, settings.max_concurrent_child_delegations))
        run_id = existing.get("run_id") or run_id_var.get() or ""
        token = current_run_context.set(
            {
                **existing,
                "agent_name": name,
                "run_id": run_id,
                "visited_agents": visited,
                "delegation_chain": chain,
                "child_semaphore": child_sem,
            }
        )
        try:
            return await self._provider.run_agent(
                semaphore=llm_semaphore(),
                agent_name=name,
                agent=agent,
                prompt=prompt,
                deps=deps,
                timeout_seconds=timeout_seconds or settings.agent_timeout_seconds,
                usage=usage,
            )
        finally:
            current_run_context.reset(token)

    async def run_subagent(
        self,
        name: str,
        agent: Agent[Any, Any],
        prompt: str,
        *,
        deps: Any = None,
        timeout_seconds: float | None = None,
        usage: Any = None,
    ) -> Any:
        """Run a private/tool-less helper agent through the full guarded provider path without exposing it in the
        public capability/MCP registry."""
        return await self._execute_with_context(
            name, agent, prompt, deps=deps, timeout_seconds=timeout_seconds, usage=usage
        )

    async def run(
        self,
        name: str,
        prompt: str,
        deps: Any = None,
        timeout_seconds: float | None = None,
        usage: Any = None,
    ) -> Any:
        """Run a registered agent by name and return the pydantic_ai run result.

        This is the one way to run an agent: it attaches the agent's tools, resolves its ``deps_factory`` when the
        caller passes no deps, attributes tool activity to the agent, and goes through the provider (permit,
        timeout, retry, usage caps, trace tags). ``usage`` lets a nested call share its caller's budget.

        Raises ``AgentNotFoundError`` for an unknown name; run failures propagate as raised by pydantic_ai.
        """
        agent_tuple = self._agents.get(name)
        if agent_tuple is None:
            raise AgentNotFoundError(f"Agent '{name}' not registered")
        structured_request: ClosedMessage | None = None
        if contract := STRUCTURED_CONTRACTS.get(name):
            schema, task = contract
            structured_request = schema.parse_payload(prompt)
            prompt = f"{structured_request.model_dump_json()}\n{task}"
        agent = self.get(name)
        _agent, _caps, deps_factory, _post_hook = agent_tuple
        resolved_deps = deps
        if resolved_deps is None and callable(deps_factory):
            resolved_deps = deps_factory()

        result = await self._execute_with_context(
            name,
            agent,
            prompt,
            deps=resolved_deps,
            timeout_seconds=timeout_seconds,
            usage=usage,
        )
        if isinstance(structured_request, VerificationRun):
            ExecutionAdvice.model_validate(result.output).validate_for(structured_request)
        return result

    async def query(
        self,
        capability: str,
        prompt: str,
        timeout_seconds: float | None = None,
        deps: dict | None = None,
        owner: str | None = None,
        usage: Any = None,
    ) -> str:
        """Query an agent by capability, returning its response as a string.

        Pass ``owner=<agent_name>`` to pin a specific agent when a capability has
        multiple providers; otherwise an ambiguous capability raises
        :class:`AmbiguousCapabilityError`. ``usage`` shares the caller's budget with the callee.

        Raises :class:`AgentNotFoundError` if no agent (or no matching agent) claims
        the capability, :class:`AmbiguousCapabilityError` on unpinned overlap, and
        :class:`AgentExecutionError` if the agent run itself fails.
        """
        agent_name = self._resolve_owner(capability, owner)
        try:
            result = await self.run(agent_name, prompt, deps=deps or None, timeout_seconds=timeout_seconds, usage=usage)
            return serialize_output(result)
        except TimeoutError as e:
            raise AgentExecutionError(
                f"Agent '{agent_name}' timed out for capability '{capability}'", is_retryable=True
            ) from e
        except Exception as e:
            logger.warning("Agent '%s' failed for capability '%s': %s", agent_name, capability, e)
            raise AgentExecutionError(f"Agent '{agent_name}' failed: {e}", is_retryable=False) from e


async def instrumented_query(
    capability: str,
    prompt: str,
    span_name: str = "registry.query",
    attributes: dict[str, Any] | None = None,
    timeout_seconds: float | None = None,
    delegation_depth: int = 0,
    owner: str | None = None,
    usage: Any = None,
) -> str:
    """Query an agent by capability inside a named span.

    This is the recommended entry point for MCP tools and pipeline stages. It wraps ``registry.query()`` with a
    span recording the capability and the agent that will run, propagates the delegation depth so nested
    delegation stops at ``MAX_DELEGATION_DEPTH``, and pins ``owner`` when a capability has several providers.
    The JSONL telemetry entry is written once, by the provider, so this layer adds none.
    """
    # Resolve up-front so the span attribute is the *actual* agent that will run,
    # not the speculative owners[0]. If resolution fails, the exception surfaces
    # before we open a span, which keeps traces honest.
    agent_name = registry._resolve_owner(capability, owner)
    span_attrs: dict[str, Any] = {
        "capability": capability,
        "agent_name": agent_name,
        "prompt_length": len(prompt),
        **(attributes or {}),
    }

    # Propagate delegation depth into context so the callee inherits the counter.
    ctx_data = current_run_context.get() or {}
    token = None
    if delegation_depth > 0:
        token = current_run_context.set({**ctx_data, "delegation_depth": delegation_depth})

    try:
        with logfire.span(span_name, **span_attrs, _level="info"):
            return await registry.query(capability, prompt, timeout_seconds=timeout_seconds, owner=owner, usage=usage)
    finally:
        if token is not None:
            current_run_context.reset(token)


registry = AgentRegistry()
