"""promptfoo Python provider: runs a registered agent directly.

Bypasses the MCP server's vector-context enrichment so evals need only the
LiteLLM proxy (LITELLM_BASE_URL / LITELLM_VIRTUAL_KEY), not Postgres.

Select the agent per provider with ``config.agent`` in promptfooconfig.yaml.
Structured outputs are returned as JSON so ``is-json`` / ``javascript``
assertions can inspect fields.

Agents run through ``registry.run``, the guarded production path (deps factory, usage caps, concurrency permit,
transport retry), with a timeout below promptfoo's worker limit so a stalled run (for example a delegation
stuck behind a gateway rate limit) reports an error instead of being killed silently. The agent timeout is
``EVAL_AGENT_TIMEOUT_SECONDS`` (default 240), or ``config.timeout_seconds`` for one provider; give that provider a
promptfoo ``config.timeout`` (milliseconds) above it.

promptfoo keeps one Python worker per provider but runs each ``call_api`` coroutine in a new event loop. The agents'
model clients are built once and keep connections bound to the loop that first used them, so the second case for an
agent failed at once with "Connection error" (``Event loop is closed``). Every run therefore goes to one long-lived
event loop on a background thread, the way the MCP server runs them all on one loop.
"""

import asyncio
import os
import threading
from collections.abc import Coroutine
from typing import Any, TypeVar

from pydantic_core import to_json

# Evals do not export traces; silence logfire's "not configured" warning on every tool call.
os.environ.setdefault("LOGFIRE_IGNORE_NO_CONFIG", "1")

from pydantic_agents.agents.registration import register_all_agents
from pydantic_agents.core.exceptions import AgentNotFoundError
from pydantic_agents.core.registry import registry

_EVAL_TIMEOUT_SECONDS = float(os.environ.get("EVAL_AGENT_TIMEOUT_SECONDS", "240"))

_T = TypeVar("_T")
_loop: asyncio.AbstractEventLoop | None = None
_loop_lock = threading.Lock()


def _agent_loop() -> asyncio.AbstractEventLoop:
    """The worker's one event loop for agent runs, started on a daemon thread on first use. It lives as long as the
    promptfoo worker process; the ``is_closed`` check only guards against a loop someone stopped by hand."""
    global _loop
    with _loop_lock:
        if _loop is None or _loop.is_closed():
            loop = asyncio.new_event_loop()
            threading.Thread(target=loop.run_forever, name="eval-agent-loop", daemon=True).start()
            _loop = loop
        return _loop


async def _run_on_agent_loop(coro: Coroutine[Any, Any, _T]) -> _T:
    """Run ``coro`` on the long-lived loop and await its result from whatever loop promptfoo created."""
    return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, _agent_loop()))


async def call_api(prompt: str, options: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:  # noqa: ARG001 - promptfoo signature
    config = options.get("config") or {}
    agent_name = config.get("agent")
    if not agent_name:
        return {"error": "provider config.agent is required"}
    timeout = float(config.get("timeout_seconds") or _EVAL_TIMEOUT_SECONDS)

    register_all_agents()
    try:
        result = await _run_on_agent_loop(registry.run(agent_name, prompt, timeout_seconds=timeout))
    except AgentNotFoundError as e:
        return {"error": str(e)}
    except TimeoutError:
        return {"error": f"agent '{agent_name}' timed out after {timeout:.0f}s"}
    except Exception as e:
        return {"error": f"agent '{agent_name}' failed: {e}"}

    output = result.output
    # A model, a list of models (ba returns list[UserStory]) or a dict all go out as JSON; str() on a list would
    # give promptfoo a Python repr that no is-json or javascript assertion can read. fallback=str keeps a value
    # pydantic cannot serialize from crashing the worker.
    text = output if isinstance(output, str) else to_json(output, fallback=str).decode()

    usage = result.usage()
    return {
        "output": text,
        "tokenUsage": {
            "prompt": usage.input_tokens or 0,
            "completion": usage.output_tokens or 0,
            "total": (usage.input_tokens or 0) + (usage.output_tokens or 0),
        },
    }
