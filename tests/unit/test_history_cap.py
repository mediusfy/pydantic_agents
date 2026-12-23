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


def test_old_results_are_cut_to_a_fixed_size_that_stays_stable(monkeypatch):
    """A shrunk old result must be byte-identical on the next request, or the provider's prefix cache misses."""
    monkeypatch.setattr(settings, "agent_request_token_budget", 2_000)  # 8,000 characters
    msgs = _history([20_000, 3_000])
    first = cap_message_history(msgs)
    cut = first[2].parts[0].content
    assert "TRUNCATED" in cut
    # The run grows by one more tool round trip; pydantic_ai feeds the processed history back in.
    grown = [*first[:-1], *_history([3_100])[1:]]
    second = cap_message_history(grown)
    assert second[2].parts[0].content == cut


def test_cut_does_not_depend_on_how_far_over_budget(monkeypatch):
    monkeypatch.setattr(settings, "agent_request_token_budget", 2_000)
    a = cap_message_history(_history([20_000, 1_000]))[2].parts[0].content
    b = cap_message_history(_history([20_000, 2_000]))[2].parts[0].content
    assert a == b


def test_results_just_over_the_smallest_cut_still_shrink(monkeypatch):
    """Results between 500 and 750 characters used to be skipped by both fixed cuts, leaving history over budget."""
    monkeypatch.setattr(settings, "agent_request_token_budget", 2_000)  # 8,000 characters
    msgs = _history([740] * 11 + [1])
    assert _chars(msgs) > 8_000
    out = cap_message_history(msgs)
    assert _chars(out) <= 8_000
    assert cap_message_history(out) == out  # and the cut is stable


def test_long_tool_call_arguments_are_cut_and_stay_valid(monkeypatch):
    """A model that echoed a whole artifact as a tool argument must not resend it in full on every request."""
    monkeypatch.setattr(settings, "agent_request_token_budget", 2_000)  # 8,000 characters
    artifact = "A" * 30_000
    msgs = [
        ModelRequest(parts=[UserPromptPart(content="task")]),
        ModelResponse(parts=[ToolCallPart(tool_name="scan", args={"content": artifact, "n": 3}, tool_call_id="c0")]),
        ModelRequest(parts=[ToolReturnPart(tool_name="scan", content="[]", tool_call_id="c0")]),
        ModelResponse(parts=[TextPart(content="done")]),
        ModelRequest(parts=[UserPromptPart(content="next")]),
    ]
    out = cap_message_history(msgs)
    args = out[1].parts[0].args_as_dict()
    assert args["n"] == 3
    assert len(args["content"]) < 2_000
    assert "TRUNCATED" in args["content"]
    assert out[1].parts[0].tool_call_id == "c0"
    assert msgs[1].parts[0].args["content"] == artifact  # input not mutated
    # Stable: the processed history fed back in comes out unchanged.
    assert cap_message_history(out)[1].parts[0].args_as_dict() == args


def test_tool_call_arguments_given_as_a_json_string_are_cut(monkeypatch):
    """Providers can hand back ``args`` as a JSON string; the cut must still apply and the result stay valid."""
    import json

    monkeypatch.setattr(settings, "agent_request_token_budget", 2_000)  # 8,000 characters
    artifact = "B" * 30_000
    raw = json.dumps({"content": artifact, "items": list(range(5))})
    msgs = [
        ModelRequest(parts=[UserPromptPart(content="task")]),
        ModelResponse(parts=[ToolCallPart(tool_name="scan", args=raw, tool_call_id="c0")]),
        ModelRequest(parts=[ToolReturnPart(tool_name="scan", content="[]", tool_call_id="c0")]),
        ModelResponse(parts=[TextPart(content="done")]),
        ModelRequest(parts=[UserPromptPart(content="next")]),
    ]
    out = cap_message_history(msgs)
    args = out[1].parts[0].args_as_dict()
    assert len(args["content"]) < 2_000
    assert "TRUNCATED" in args["content"]
    assert args["items"] == [0, 1, 2, 3, 4]  # non-string values keep their type
    assert msgs[1].parts[0].args == raw  # input not mutated
