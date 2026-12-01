"""Per-request history cap and the no-retry rule for oversize 429s."""

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart

from pydantic_agents.core.history_cap import cap_message_history, ensure_history_cap
from pydantic_agents.core.limits import is_oversize_rate_limit, is_transient_error
from pydantic_agents.core.settings import settings


def _history(tool_sizes: list[int]) -> list:
    msgs: list = [ModelRequest(parts=[UserPromptPart(content="task")])]
    for i, size in enumerate(tool_sizes):
        msgs.append(ModelResponse(parts=[ToolCallPart(tool_name="t", args={"i": i}, tool_call_id=f"c{i}")]))
        msgs.append(ModelRequest(parts=[ToolReturnPart(tool_name="t", content="x" * size, tool_call_id=f"c{i}")]))
    msgs.append(ModelResponse(parts=[TextPart(content="done")]))
    return msgs


def _chars(msgs: list) -> int:
    return sum(
        len(p.model_response_str()) if isinstance(p, ToolReturnPart) else len(str(getattr(p, "content", "")))
        for m in msgs
        for p in m.parts
    )


@pytest.mark.parametrize(
    ("budget_tokens", "sizes", "shrinks"),
    [
        (150_000, [1_000, 2_000], False),  # fits: untouched
        (0, [900_000], False),  # cap disabled
        (1_000, [10_000, 10_000, 1_000], True),  # over: old results shrink
        (1_000, [300_000], True),  # one huge result
    ],
)
def test_cap_message_history(monkeypatch, budget_tokens, sizes, shrinks):
    monkeypatch.setattr(settings, "agent_request_token_budget", budget_tokens)
    msgs = _history(sizes)
    out = cap_message_history(msgs)
    if not shrinks:
        assert out is msgs
        return
    assert _chars(out) < _chars(msgs)
    assert len(out) == len(msgs)  # pairs intact, nothing dropped
    assert msgs[2].parts[0].content == "x" * sizes[0]  # input not mutated


def test_cap_prefers_shrinking_old_results_over_newest(monkeypatch):
    monkeypatch.setattr(settings, "agent_request_token_budget", 1_000)
    msgs = _history([10_000, 2_000])
    out = cap_message_history(msgs)
    assert out[-2].parts[0].content == "x" * 2_000
    assert len(out[2].parts[0].content) < 10_000


@pytest.mark.parametrize(
    ("exc", "oversize"),
    [
        (
            ModelHTTPError(
                429, "m", body="Rate limit exceeded. Limit type: tokens. Current limit: 500000, Remaining: 500000."
            ),
            True,
        ),
        (ModelHTTPError(429, "m", body="Limit type: tokens. Current limit: 500000, Remaining: 1200."), False),
        (ModelHTTPError(429, "m", body=None), False),
        (ModelHTTPError(500, "m", body="Current limit: 5, Remaining: 5"), False),
        (ModelHTTPError(429, "m", body="Request too large. Limit 30000, Requested 45000."), True),
        (ModelHTTPError(429, "m", body="Rate limit reached. Limit 30000, Requested 1000."), False),
        (ModelHTTPError(429, "m", body="Too many requests, slow down"), False),
        (ValueError("x"), False),
    ],
)
def test_oversize_rate_limit_is_not_retried(exc, oversize):
    assert is_oversize_rate_limit(exc) is oversize
    if oversize:
        assert is_transient_error(exc) is False


def test_ensure_history_cap_is_idempotent():
    class A:
        history_processors: list = []

    a = A()
    a.history_processors = []
    ensure_history_cap(a)
    ensure_history_cap(a)
    assert a.history_processors == [cap_message_history]
    ensure_history_cap(object())  # no attribute: ignored


@pytest.mark.parametrize(
    "huge",
    [
        ModelRequest(parts=[UserPromptPart(content="u" * 100_000)]),
        ModelResponse(parts=[TextPart(content="t" * 100_000)]),
    ],
)
def test_still_over_budget_when_nothing_is_shrinkable(monkeypatch, caplog, huge):
    """No tool results to shrink: history comes back intact and the over-budget warning is logged."""
    monkeypatch.setattr(settings, "agent_request_token_budget", 1_000)
    msgs = [huge, ModelRequest(parts=[UserPromptPart(content="go")])]
    with caplog.at_level("WARNING"):
        out = cap_message_history(msgs)
    assert _chars(out) == _chars(msgs)
    assert "still over" in caplog.text


def test_shrunk_result_keeps_head_and_tail(monkeypatch):
    monkeypatch.setattr(settings, "agent_request_token_budget", 1_000)
    big = "HEAD" + "x" * 20_000 + "TAIL"
    msgs = [
        ModelRequest(parts=[UserPromptPart(content="task")]),
        ModelResponse(parts=[ToolCallPart(tool_name="t", args={}, tool_call_id="c0")]),
        ModelRequest(parts=[ToolReturnPart(tool_name="t", content=big, tool_call_id="c0")]),
        ModelResponse(parts=[ToolCallPart(tool_name="t", args={}, tool_call_id="c1")]),
        ModelRequest(parts=[ToolReturnPart(tool_name="t", content="ok", tool_call_id="c1")]),
    ]
    shrunk = cap_message_history(msgs)[2].parts[0].content
    assert shrunk.startswith("HEAD")
    assert shrunk.endswith("TAIL")
    assert "TRUNCATED" in shrunk
