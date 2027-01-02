import asyncio
import contextlib
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import Any

import anyio
import logfire
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models import Model, infer_model
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.usage import RunUsage
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from pydantic_agents.core import platform_metrics
from pydantic_agents.core.history_cap import ensure_history_cap
from pydantic_agents.core.limits import (
    check_pipeline_budget,
    is_transient_error,
    permit_held,
    pipeline_usage_var,
    record_pipeline_usage,
    run_id_var,
    run_model_settings,
    usage_limits,
)
from pydantic_agents.core.session_recorder import current_run_context
from pydantic_agents.core.settings import settings
from pydantic_agents.core.telemetry import RECORD_WRITE_TIMEOUT_SECONDS, telemetry

logger = logging.getLogger(__name__)

# Share of the character budget kept from the head of an oversized prompt; the rest is kept from the tail. The tail
# weighs more because the assembled input puts retrieved context first and the actual task last (see
# mcp_server.run_agent_by_name), and a model that loses the task answers the wrong question confidently.
_HEAD_SHARE = 0.3


def prompt_char_budget() -> int:
    """The character budget for one prompt, or 0 when the cap is switched off.

    ``agent_prompt_token_budget`` is a token figure because that is what the model bills and what the incident was
    measured in (a 555k-input-token ``cto`` run), but nothing here can tokenize text without loading a tokenizer per
    model, so it is converted with the ``agent_prompt_chars_per_token`` estimate. A non-positive value for either
    setting disables the cap.
    """
    budget = settings.agent_prompt_token_budget
    ratio = settings.agent_prompt_chars_per_token
    if budget <= 0 or ratio <= 0:
        return 0
    return int(budget * ratio)


def cap_prompt(agent_name: str, prompt: str) -> str:
    """``prompt`` unchanged when it fits the budget, else truncated in the middle with a notice where the cut is.

    This is the last point before ``Agent.run``, so it catches every path that assembles input — MCP context
    enrichment, pipeline artifact dumps, tool output accumulated over a run — instead of each of them needing its
    own limit. The notice is part of the prompt on purpose: a model given a silently shortened context cannot tell
    that it is reasoning about a partial view, and would report what is missing as absent.
    """
    budget = prompt_char_budget()
    if budget <= 0 or len(prompt) <= budget:
        return prompt
    omitted = len(prompt) - budget
    notice = (
        f"\n\n... (TRUNCATED at the {budget}-character prompt budget (agent_prompt_token_budget): "
        f"{omitted} characters from the middle of this input are not shown. "
        f"This is an INCOMPLETE view; say so instead of treating what is missing as absent.)\n\n"
    )
    # The notice spends part of the budget rather than being added on top of it, so the result never exceeds it.
    keep = max(0, budget - len(notice))
    head_len = int(keep * _HEAD_SHARE)
    tail_len = keep - head_len
    logger.warning(
        "agent '%s' prompt is %d characters, over the %d-character budget (agent_prompt_token_budget=%d): "
        "keeping %d characters, %d omitted",
        agent_name,
        len(prompt),
        budget,
        settings.agent_prompt_token_budget,
        keep,
        omitted,
    )
    head = prompt[:head_len]
    tail = prompt[len(prompt) - tail_len :] if tail_len else ""
    return f"{head}{notice}{tail}"


class _CountingModel(WrapperModel):
    """A per-run wrapper around the agent's model that adds up the usage of every request the run itself makes.

    A delegated run is given its caller's usage object so both share one budget, and ``result.usage()`` then returns
    that shared object: the caller's tokens, every sibling's and this run's. This wrapper sees only this run's
    requests, so its totals stay right however delegated runs nest or overlap, and they are kept when the run fails
    after some requests succeeded (a failed run has no result to read usage from).
    """

    def __init__(self, wrapped: Model):
        super().__init__(wrapped)
        self.spent = RunUsage()

    async def request(self, messages: Any, model_settings: Any, model_request_parameters: Any) -> Any:
        self.spent.requests += 1
        response = await self.wrapped.request(messages, model_settings, model_request_parameters)
        self.spent.input_tokens += response.usage.input_tokens or 0
        self.spent.output_tokens += response.usage.output_tokens or 0
        self.spent.cache_read_tokens += response.usage.cache_read_tokens or 0
        return response


def _counting_model(agent_model: Any) -> _CountingModel | None:
    """A counter around the agent's model: a Model instance, or a model name resolved the way pydantic_ai would.

    None for anything else (a test double, no model) or a name that cannot be resolved here; the run then reports
    its own error, and usage falls back to the result.
    """
    if isinstance(agent_model, Model):
        return _CountingModel(agent_model)
    if isinstance(agent_model, str):
        try:
            return _CountingModel(infer_model(agent_model))
        except Exception:
            return None
    return None


def _usage_from_responses(result: Any) -> RunUsage | None:
    """This run's own usage summed from its responses, for a run whose model the counter did not wrap.

    That happens under ``Agent.override(model=...)`` (tests, evals), which takes precedence over the run's model.
    """
    try:
        messages = result.new_messages()
    except Exception:
        return None
    own = RunUsage()
    for message in messages:
        if isinstance(message, ModelResponse):
            own.requests += 1
            own.input_tokens += message.usage.input_tokens or 0
            own.output_tokens += message.usage.output_tokens or 0
            own.cache_read_tokens += message.usage.cache_read_tokens or 0
    return own if own.requests else None


def _own_usage(counter: _CountingModel | None, result: Any, shared_usage: Any) -> RunUsage | None:
    """The tokens and requests of this run alone (never its delegated children's), or None when unknown."""
    if counter is not None and counter.spent.requests:
        return counter.spent
    if result is None:
        return None
    if (own := _usage_from_responses(result)) is not None:
        return own
    if shared_usage is not None:
        return None  # result.usage() is the shared object: it would repeat the caller's tokens
    try:
        total = result.usage()
    except Exception:
        return None
    values = [getattr(total, f, None) for f in ("input_tokens", "output_tokens", "requests")]
    if not any(isinstance(v, int) for v in values[:2]):
        return None
    in_tokens, out_tokens, requests = (v if isinstance(v, int) else 0 for v in values)
    return RunUsage(input_tokens=in_tokens, output_tokens=out_tokens, requests=requests)


async def _record_metric(
    agent_name: str,
    start: float,
    result: Any,
    in_tokens: int | None,
    out_tokens: int | None,
    cached_tokens: int | None = None,
) -> None:
    """One platform_metrics row per agent run (duration, tokens, verdict); best-effort and never raises.

    ``result is None`` means the run failed or was cancelled. The write is shielded from cancellation: the MCP server
    cancels a request through an anyio cancel scope when its client disconnects or times out, and inside that scope
    every await is cancelled again, so the row for exactly those failed runs was never written.
    """
    total_tokens = (in_tokens or 0) + (out_tokens or 0)
    if total_tokens > settings.agent_token_alert_threshold:
        logger.warning(
            "agent '%s' run used %d tokens (in=%s out=%s), over the %d alert threshold (agent_token_alert_threshold)",
            agent_name,
            total_tokens,
            in_tokens,
            out_tokens,
            settings.agent_token_alert_threshold,
        )
    # Bounded inside the shield: a hung database must not hold up the cancellation indefinitely.
    with (
        anyio.CancelScope(shield=True),
        anyio.move_on_after(RECORD_WRITE_TIMEOUT_SECONDS) as scope,
        contextlib.suppress(Exception),
    ):
        await platform_metrics.record_call(
            agent_name,
            run_id=run_id_var.get() or None,
            duration=time.time() - start,
            success=result is not None,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            cost_usd=platform_metrics.estimate_cost_usd(
                agent_name, in_tokens, out_tokens, cached_input_tokens=cached_tokens
            ),
            cached_input_tokens=cached_tokens,
            verdict=platform_metrics.verdict_of(result) if result is not None else None,
        )
    if scope.cancelled_caught:
        logger.warning("platform_metrics write for agent '%s' timed out; the row is lost", agent_name)


class AgentProviderPort(ABC):
    """Abstracts the interaction with the underlying LLM framework."""

    @abstractmethod
    async def run_agent(
        self,
        semaphore: asyncio.Semaphore,
        agent_name: str,
        agent: Any,
        prompt: str,
        deps: Any = None,
        timeout_seconds: float | None = None,
        usage: Any = None,
    ) -> Any:
        pass


class PydanticAIAgentProvider(AgentProviderPort):
    """Concrete implementation using pydantic_ai for agent execution.

    This is the only place that calls ``Agent.run``: it applies the concurrency permit, the per-run usage caps, the
    timeout, the transport retry, the per-call model settings (output cap, Langfuse session tags), the JSONL
    telemetry and an ``agent.run`` span tagged for Langfuse. ``usage`` lets a delegated call share its caller's
    budget instead of getting a fresh one. It is also where the prompt character budget is enforced (``cap_prompt``).
    """

    async def run_agent(
        self,
        semaphore: asyncio.Semaphore,
        agent_name: str,
        agent: Any,
        prompt: str,
        deps: Any = None,
        timeout_seconds: float | None = None,
        usage: Any = None,
    ) -> Any:
        timeout_seconds = timeout_seconds or settings.agent_timeout_seconds
        pipe_usage = pipeline_usage_var.get()
        check_pipeline_budget(pipe_usage)
        prompt = cap_prompt(agent_name, prompt)
        ensure_history_cap(agent)
        counter = _counting_model(getattr(agent, "model", None))

        @retry(
            stop=stop_after_attempt(settings.agent_transport_attempts),
            wait=wait_exponential(multiplier=1, min=2, max=30),
            retry=retry_if_exception(is_transient_error),
            reraise=True,
        )
        async def _run_with_retry() -> Any:
            kwargs: dict[str, Any] = {"usage_limits": usage_limits(agent_name, pipeline_usage=pipe_usage)}
            if (ms := run_model_settings(agent_name)) is not None:
                agent_ms = getattr(agent, "model_settings", None)  # pydantic_ai's Agent(model_settings=...)
                if isinstance(agent_ms, dict) and "max_tokens" in agent_ms:
                    ms = {**ms, "max_tokens": agent_ms["max_tokens"]}  # type: ignore[assignment]
                kwargs["model_settings"] = ms
            if deps is not None:
                kwargs["deps"] = deps
            if usage is not None:
                kwargs["usage"] = usage
            if counter is not None:
                kwargs["model"] = counter
            return await asyncio.wait_for(agent.run(prompt, **kwargs), timeout=timeout_seconds)

        async def _traced() -> Any:
            tags: dict[str, Any] = {
                "langfuse.session.id": run_id_var.get() or "",
                "langfuse.trace.name": f"pydantic-agents/{agent_name}",
            }
            start = time.time()
            result: Any = None
            with logfire.span("agent.run", agent_name=agent_name, prompt_length=len(prompt), **tags, _level="info"):
                try:
                    result = await telemetry.track(agent_name, _run_with_retry)
                    return result
                finally:
                    own = _own_usage(counter, result, usage)
                    # Each run adds only its own requests, so the pipeline total is right when a delegated child
                    # succeeds and its parent then fails, and when parallel children share one usage object.
                    record_pipeline_usage(pipe_usage, own)
                    in_tokens = own.input_tokens if own is not None else None
                    out_tokens = own.output_tokens if own is not None else None
                    cached_tokens = own.cache_read_tokens if own is not None else None
                    await _record_metric(agent_name, start, result, in_tokens, out_tokens, cached_tokens)

        # max(1, ...) matches registry.run: a configured 0 would deadlock every delegation.
        # Delegation fan-out from this run is bounded by a per-run child semaphore (a2a_tools.delegate_to_agent).
        # registry.run sets one, but the pipeline stages call this provider directly, so their runs had none and
        # could start any number of parallel children, which skip the LLM semaphore because the permit is held.
        run_ctx = current_run_context.get() or {}
        ctx_token = None
        if not isinstance(run_ctx.get("child_semaphore"), asyncio.Semaphore):
            ctx_token = current_run_context.set(
                {
                    **run_ctx,
                    "agent_name": run_ctx.get("agent_name") or agent_name,
                    "child_semaphore": asyncio.Semaphore(max(1, settings.max_concurrent_child_delegations)),
                }
            )
        try:
            return await self._run_with_permit(semaphore, _traced)
        finally:
            if ctx_token is not None:
                current_run_context.reset(ctx_token)

    @staticmethod
    async def _run_with_permit(semaphore: asyncio.Semaphore, traced: Callable[[], Awaitable[Any]]) -> Any:
        if permit_held.get():
            # Delegated call: the parent's permit already covers it. The flag is inherited by tasks created while
            # the permit is held (contextvars are copied into new tasks), so a fire-and-forget task spawned from
            # inside an agent run would bypass the limiter too: do not spawn unrelated background work from tools.
            return await traced()

        async with semaphore:
            token = permit_held.set(True)
            try:
                return await traced()
            finally:
                permit_held.reset(token)
