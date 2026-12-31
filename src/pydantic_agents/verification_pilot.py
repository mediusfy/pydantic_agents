"""One-shot adapter for trusted synthetic Go fixtures. No credentials or worker access."""

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import Field

from pydantic_agents.core.models.verification import (
    RECOMMENDATION_TASK,
    CheckRecommendation,
    ClosedMessage,
    GoObservations,
)

_DELEGATE = "delegate_to_orchestration_agent"
_CAPABILITIES = "list_orchestration_capabilities"
_SPECIALIST = "test_recommendation"
_BASELINE = ("go", "test", "./...")
_RACE = ("go", "test", "-race", "./...")


class Request(ClosedMessage):
    request_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    observations: GoObservations


class Response(ClosedMessage):
    request_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    trace_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    recommendation: CheckRecommendation


class GatewaySession(Protocol):
    """Implement on the authenticated gateway, mapping transport errors to OSError."""

    async def tools(self) -> set[str]: ...

    async def call(self, tool: str, arguments: dict[str, str]) -> tuple[str, str]:
        """Return the text response and the gateway's trace ID."""
        ...


async def delegate(session: GatewaySession, payload: str) -> str:
    """Gateway only. The session owns authentication and supplies the trace ID."""
    request = Request.parse_payload(payload)
    if not {_DELEGATE, _CAPABILITIES} <= await session.tools():
        raise ConnectionError("Missing pilot tools")
    capabilities, _ = await session.call(_CAPABILITIES, {})
    if f"- {_SPECIALIST}: {_SPECIALIST}" not in {line.strip() for line in capabilities.splitlines()}:
        raise ConnectionError("Specialist unavailable")
    arguments = {
        "capability": _SPECIALIST,
        "task": RECOMMENDATION_TASK,
        "context": request.observations.model_dump_json(),
    }
    raw, trace_id = await session.call(_DELEGATE, arguments)
    return Response(
        request_id=request.request_id,
        trace_id=trace_id,
        recommendation=CheckRecommendation.parse_payload(raw),
    ).model_dump_json()


@dataclass(frozen=True)
class LocalScope:
    caller: str
    project: str
    revision: str
    policy: str


@dataclass(frozen=True)
class Plan:
    request_id: str
    scope: LocalScope
    status: Literal["applied", "unavailable", "rejected", "expired", "local_only", "invalid_observations"]
    response: Response | None = None

    def commands(self, current: LocalScope) -> tuple[tuple[str, ...], ...]:
        """Revalidate the local binding before work. Never interpret the rationale."""
        if current != self.scope:
            raise ValueError("Verification scope changed")
        if self.status == "applied" and self.response and self.response.recommendation.decision == "add":
            return _BASELINE, _RACE
        return (_BASELINE,)


async def plan_checks(
    scope: LocalScope,
    observations: str,
    exchange: Callable[[str], Awaitable[str]] | None,
    *,
    timeout: float = 30,
) -> Plan:
    """Mac only. Each invocation accepts one response from its authenticated session."""
    if type(timeout) not in (int, float) or not 0 < timeout <= 30:
        raise ValueError("Timeout must be positive and at most 30 seconds")
    request_id = uuid.uuid4().hex
    if exchange is None:
        return Plan(request_id, scope, "local_only")
    try:
        request = Request(request_id=request_id, observations=GoObservations.parse_payload(observations))
    except (ValueError, TypeError):
        return Plan(request_id, scope, "invalid_observations")
    try:
        deadline = asyncio.get_running_loop().time() + timeout
        async with asyncio.timeout_at(deadline):
            reply = await exchange(request.model_dump_json())
        if asyncio.get_running_loop().time() >= deadline:
            return Plan(request_id, scope, "expired")
        response = Response.parse_payload(reply)
        if response.request_id != request_id:
            return Plan(request_id, scope, "rejected")
    except TimeoutError:
        return Plan(request_id, scope, "expired")
    except OSError:
        return Plan(request_id, scope, "unavailable")
    except (ValueError, TypeError):
        return Plan(request_id, scope, "rejected")
    return Plan(request_id, scope, "applied", response)
