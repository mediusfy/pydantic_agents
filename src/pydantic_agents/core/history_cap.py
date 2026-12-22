"""Per-request cap on the message history an agent resends to the model.

``cap_prompt`` (core/adapters/agents.py) only bounds the *first* prompt. Inside one ``Agent.run`` the tool loop resends
the whole growing history on every request, so a long run can push a single request far past the gateway's token limit
(a LiteLLM 429 "Limit type: tokens ... Remaining == limit" means exactly that: one request bigger than the bucket).
This history processor runs before every model request and shrinks the oldest, largest tool results until the
estimated request fits ``settings.agent_request_token_budget``.

Only tool-return contents are shrunk: they are the part that grows unboundedly, and truncating them keeps every
tool-call/tool-return pair intact (dropping whole messages would produce an invalid history). The newest messages are
shrunk only as a last resort, so the model normally sees the latest tool results in full.

Old results are cut to fixed sizes (``_OLD_KEEP_TIERS``), never "just enough to fit". pydantic_ai stores the processed
history back into the run, and the provider's prompt cache (DeepSeek bills a cache hit at about 1/30 of a miss) only
matches a byte-identical prefix. A cut sized by the current overshoot changed on every request as the history grew,
rewriting an early message and turning the rest of every later request into a cache miss. A fixed cut is made once and
then stays the same, so the prefix up to the newest message stays cacheable.
"""

import dataclasses
import logging
import threading
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart

from pydantic_agents.core.settings import settings

logger = logging.getLogger(__name__)

# The most recent messages are left whole: the model is acting on them right now.
_PROTECTED_TAIL = 2
# A shrunk tool result keeps at least this many characters (head only) plus the notice.
_MIN_KEPT_CHARS = 500
# Fixed sizes an old (unprotected) tool result is cut to, largest first: every old result is tried at the first size
# before any is cut to the next one. Fixed sizes keep a shrunk message identical across requests (see module docs).
_OLD_KEEP_TIERS = (2_000, _MIN_KEPT_CHARS)
# A string argument of an old tool call longer than this (plus the notice) is cut to this size. Tools such as
# scan_for_secrets(content) make the model write a whole artifact out as an argument, and that copy was resent on
# every later request: only tool results were ever shrunk.
_OLD_ARG_KEEP_CHARS = 1_000
# Share of a shrunk result kept from its head; the rest is kept from its tail (errors and summaries sit at the end).
_HEAD_SHARE = 0.7
# Start of the notice _shrunk() inserts: marks a result that was already cut.
_NOTICE_MARK = "... (TRUNCATED: "
# Room for the truncation notice appended to a shrunk result, so the notice itself does not leave us over budget.
_NOTICE_RESERVE = 250


def _budget_chars() -> int:
    budget = settings.agent_request_token_budget
    ratio = settings.agent_prompt_chars_per_token
    if budget <= 0 or ratio <= 0:
        return 0
    return int(budget * ratio)


def _part_chars(part: Any) -> int:
    if isinstance(part, ToolReturnPart):
        return len(part.model_response_str())
    content = getattr(part, "content", None)
    if isinstance(content, str):
        return len(content)
    args = getattr(part, "args", None)  # ToolCallPart
    if isinstance(args, str):
        return len(args)
    if args is not None:
        return len(str(args))
    return len(str(content)) if content is not None else 0


def _message_chars(message: ModelMessage) -> int:
    return sum(_part_chars(p) for p in message.parts)


def _shrunk(part: ToolReturnPart, keep: int) -> ToolReturnPart:
    text = part.model_response_str()
    dropped = len(text) - keep
    head = int(keep * _HEAD_SHARE)
    tail = keep - head
    notice = (
        f"\n... (TRUNCATED: {dropped} characters from the middle of this tool result were dropped to fit the "
        "request budget; call the tool again with a narrower query if the missing part matters) ...\n"
    )
    return dataclasses.replace(part, content=text[:head] + notice + (text[len(text) - tail :] if tail else ""))


def _shrink_pass(out: list[ModelMessage], indices: range, total: int, budget: int, fixed_keep: int | None) -> int:
    """Shrink tool results at ``indices`` of ``out`` (in place) until ``total`` fits; return the new total.

    ``fixed_keep`` cuts every result longer than it (plus the notice) to exactly that many characters, so a result
    already cut to this size is left alone on the next request. ``None`` cuts just enough to fit, which is only used
    on the newest messages as a last resort.
    """
    for i in indices:
        if total <= budget:
            break
        msg = out[i]
        if not isinstance(msg, ModelRequest):
            continue
        new_parts = list(msg.parts)
        changed = False
        for j, part in enumerate(new_parts):
            if total <= budget:
                break
            if not isinstance(part, ToolReturnPart):
                continue
            size = len(part.model_response_str())
            if fixed_keep is not None:
                # Already cut to this size or smaller: leave it byte-identical. Otherwise cut it whenever the cut
                # is actually shorter, even when the original is only a little over the size.
                if size <= fixed_keep or (
                    size <= fixed_keep + _NOTICE_RESERVE and _NOTICE_MARK in part.model_response_str()
                ):
                    continue
                keep = fixed_keep
            else:
                keep = max(_MIN_KEPT_CHARS, size - (total - budget) - _NOTICE_RESERVE)
                if size <= _MIN_KEPT_CHARS or keep >= size:
                    continue
            shrunk = _shrunk(part, keep)
            if len(shrunk.model_response_str()) >= size:
                continue
            new_parts[j] = shrunk
            total -= size - len(shrunk.model_response_str())
            changed = True
        if changed:
            out[i] = dataclasses.replace(msg, parts=new_parts)
    return total


def _cut_arg(value: str, keep: int) -> str:
    head = int(keep * _HEAD_SHARE)
    tail = keep - head
    notice = f"\n... (TRUNCATED: {len(value) - keep} characters of this argument dropped from history) ...\n"
    return value[:head] + notice + (value[len(value) - tail :] if tail else "")


def _shrink_args_pass(out: list[ModelMessage], indices: range, total: int, budget: int) -> int:
    """Cut long string arguments of old tool calls to ``_OLD_ARG_KEEP_CHARS``; return the new total.

    Only string values inside dict arguments are cut, so the arguments stay valid JSON for the provider. The cut is a
    fixed size, so a shrunk call stays the same on later requests (see the module docs on the prefix cache).
    """
    limit = _OLD_ARG_KEEP_CHARS + _NOTICE_RESERVE
    for i in indices:
        if total <= budget:
            break
        msg = out[i]
        if not isinstance(msg, ModelResponse):
            continue
        new_parts = list(msg.parts)
        changed = False
        for j, part in enumerate(new_parts):
            if not isinstance(part, ToolCallPart) or _part_chars(part) <= limit:
                continue
            try:
                args = part.args_as_dict()
            except Exception:
                continue
            cut = {
                k: _cut_arg(v, _OLD_ARG_KEEP_CHARS) if isinstance(v, str) and len(v) > limit else v
                for k, v in args.items()
            }
            if cut == args:
                continue
            before = _part_chars(part)
            new_parts[j] = dataclasses.replace(part, args=cut)
            total -= before - _part_chars(new_parts[j])
            changed = True
        if changed:
            out[i] = dataclasses.replace(msg, parts=new_parts)
    return total


def cap_message_history(messages: list[ModelMessage]) -> list[ModelMessage]:
    """``messages`` unchanged when the estimated request fits the budget, else with old tool results shrunk."""
    budget = _budget_chars()
    if budget <= 0:
        return messages
    total = sum(_message_chars(m) for m in messages)
    if total <= budget:
        return messages

    out = list(messages)
    protected_from = max(0, len(out) - _PROTECTED_TAIL)
    # Oldest results first; the newest messages only as a last resort, since a request over the limit fails anyway.
    total = _shrink_pass(out, range(protected_from), total, budget, _OLD_KEEP_TIERS[0])
    total = _shrink_args_pass(out, range(protected_from), total, budget)
    for keep in _OLD_KEEP_TIERS[1:]:
        total = _shrink_pass(out, range(protected_from), total, budget, keep)
    total = _shrink_pass(out, range(protected_from, len(out)), total, budget, None)

    if total > budget:
        logger.warning(
            "message history is ~%d characters after shrinking old tool results, still over the %d-character "
            "request budget (agent_request_token_budget=%d)",
            total,
            budget,
            settings.agent_request_token_budget,
        )
    else:
        logger.warning(
            "message history over the %d-character request budget (agent_request_token_budget=%d): "
            "shrank old tool results",
            budget,
            settings.agent_request_token_budget,
        )
    return out


_attach_lock = threading.Lock()


def ensure_history_cap(agent: Any) -> None:
    """Attach ``cap_message_history`` to ``agent`` once (idempotent; ignores objects without a processor list).

    The check-and-append is locked so agents shared across threads never get the processor twice.
    """
    processors = getattr(agent, "history_processors", None)
    if not isinstance(processors, list):
        return
    with _attach_lock:
        if cap_message_history not in processors:
            processors.append(cap_message_history)
