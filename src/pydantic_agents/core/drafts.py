"""Code drafts that a sub-agent tool generated, so the calling agent can put them in its Artifact by reference.

``create_component`` and the test generators run a private writer agent and return its code to the calling agent.
The caller then copied that code into its ``Artifact.files`` verbatim, so every generated file was paid for twice as
output tokens (once by the writer, once by the caller). Now the tool stores the code under a short id for the current
run and tells the model it may write ``@draft:<id>`` as a file's content instead; ``expand_drafts`` swaps the
reference back for the stored code before the Artifact leaves the agent.

The store is keyed by ``RunContext.run_id``. Only the most recent runs are kept, so an abandoned run cannot grow it
without bound.
"""

import itertools
import logging
import re
from collections import OrderedDict
from typing import Any

from pydantic_ai import ModelRetry

from pydantic_agents.core.models.core import Artifact

_MAX_RUNS = 32
_MAX_DRAFTS_PER_RUN = 64
_REFERENCE = re.compile(r"@draft:(d\d+)")

_drafts: OrderedDict[str, dict[str, str]] = OrderedDict()
# Ids are unique for the process, never per run: a run whose store was evicted and then recreated must not hand out
# `d1` again, or an earlier `@draft:d1` would silently expand to different code. An evicted id is simply unknown,
# which makes the model retry with the full content.
_next_id = itertools.count(1)

logger = logging.getLogger(__name__)


def _run_key(ctx: Any) -> str | None:
    run_id = getattr(ctx, "run_id", None)
    return run_id if isinstance(run_id, str) and run_id else None


def save_draft(ctx: Any, code: str) -> str:
    """Store ``code`` for this run and return a note, to append to the tool result, on how to reference it.

    Without a run id (a direct call outside an agent run) nothing is stored and the note is empty.
    """
    key = _run_key(ctx)
    if key is None:
        return ""
    run = _drafts.setdefault(key, {})
    _drafts.move_to_end(key)
    while len(_drafts) > _MAX_RUNS:
        _drafts.popitem(last=False)
    if len(run) >= _MAX_DRAFTS_PER_RUN:
        logger.info("Draft store full for run %s; returning the code without a reference", key)
        return ""
    draft_id = f"d{next(_next_id)}"
    run[draft_id] = code
    return (
        f"\n\n[Draft {draft_id}. To put this code in your artifact unchanged, set that file's content to exactly "
        f"`@draft:{draft_id}` instead of repeating it. Write the full content only if you change it.]"
    )


def expand_drafts(ctx: Any, artifact: Artifact) -> Artifact:
    """Output validator: replace ``@draft:<id>`` file contents with the stored code.

    An unknown id asks the model to retry with the full content. Streaming partial outputs pass through unchanged.
    """
    if getattr(ctx, "partial_output", False):
        return artifact
    run = _drafts.get(_run_key(ctx) or "", {})
    expanded: dict[str, str] = {}
    for path, content in artifact.files.items():
        match = _REFERENCE.fullmatch(content.strip())
        if match is None:
            expanded[path] = content
            continue
        code = run.get(match.group(1))
        if code is None:
            logger.info(
                "Unknown draft reference %s in %s; asking the model for the full content", content.strip(), path
            )
            raise ModelRetry(
                f"`{content.strip()}` for {path} names no draft from this run. Write the file's full content instead."
            )
        expanded[path] = code
        logger.debug("Expanded draft %s into %s (%d chars)", match.group(1), path, len(code))
    return artifact.model_copy(update={"files": expanded})
