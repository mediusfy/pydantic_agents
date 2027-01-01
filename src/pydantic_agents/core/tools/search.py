import asyncio
import glob as pyglob
import os
import re
from pathlib import Path
from typing import Any

from pydantic_ai import RunContext

from pydantic_agents.core.exceptions import PathTraversalError
from pydantic_agents.core.tools.fs_tools import cap_listing
from pydantic_agents.core.tools.registry import register_tool
from pydantic_agents.core.utils import kill_and_reap, resolve_sandboxed, sandbox_root


async def search_codebase(ctx: RunContext[Any], pattern: str, path: str = ".", include: str = "*.go") -> list[str]:
    """Search the codebase for a text pattern using ripgrep.

    Args:
        pattern: The text pattern or regex to search for.
        path: The directory path to search in (defaults to current directory ".").
        include: Glob pattern for files to include (e.g. "*.go", "*.py"). Defaults to "*.go".

    Returns absolute paths of the matching files (inside the workspace root).
    """
    try:
        try:
            full_path = resolve_sandboxed(path)
        except PathTraversalError:
            return ["Error: Path traversal detected. You can only search within the workspace."]

        # -e and -- stop model-chosen text from being parsed as rg flags (e.g. --pre=<cmd>).
        proc = await asyncio.create_subprocess_exec(
            "rg",
            "-l",
            f"--glob={include}",
            "-e",
            pattern,
            "--",
            str(full_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=60.0)
        except asyncio.CancelledError:
            await kill_and_reap(proc)
            raise
        except TimeoutError:
            await kill_and_reap(proc)
            return ["Error: Search timed out after 60 seconds. Path might be too large."]
        if proc.returncode == 0:
            return cap_listing(stdout.decode().strip().splitlines())
        elif proc.returncode == 1:
            return []
        else:
            return [f"rg error: {stderr.decode().strip()}"]
    except FileNotFoundError:
        return ["ripgrep (rg) not installed - consider installing it or use search_pattern_in_content"]
    except Exception as e:
        return [f"Search failed: {e}"]


def search_pattern_in_content(ctx: RunContext[Any], pattern: str, content: str) -> list[dict]:
    """Search a string for a regex pattern, returning line matches.

    Args:
        pattern: The regex pattern to search for.
        content: The actual multiline text content to search inside.
    """
    try:
        compiled = re.compile(pattern)
    except re.error as e:
        return [{"error": f"Invalid regex pattern: {e}"}]
    results = []
    for i, line in enumerate(content.splitlines(), 1):
        if compiled.search(line):
            results.append({"line": i, "content": line.strip()})
    return results


def search_files(ctx: RunContext[Any], glob: str) -> list[str]:
    """Search for files matching a glob pattern relative to the workspace (e.g. '**/*.go')."""
    root = sandbox_root()
    if os.path.isabs(glob) or ".." in Path(glob).parts:
        return []
    matches = pyglob.glob(glob, root_dir=root, recursive=True)
    return cap_listing([m for m in matches if (root / m).resolve().is_relative_to(root)])


register_tool(
    "search_codebase",
    search_codebase,
    "Search the codebase for a text pattern using ripgrep",
    ["search", "security", "code_review"],
    requires_workspace=True,
)
register_tool(
    "search_pattern_in_content",
    search_pattern_in_content,
    "Search a string for regex pattern, returns line matches",
    ["search", "security"],
)
register_tool(
    "search_files",
    search_files,
    "Search the filesystem using a glob pattern",
    ["search", "code_review"],
    requires_workspace=True,
)
