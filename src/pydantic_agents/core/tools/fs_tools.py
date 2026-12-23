import os

from pydantic_agents.core.exceptions import PathTraversalError
from pydantic_agents.core.tools.registry import register_tool
from pydantic_agents.core.utils import resolve_sandboxed, safe_write, sandbox_root

# One read_file result is resent with every later request of the run, so it is kept to about 12k tokens; a longer
# file is read in pages with ``offset``. (It was 256 KB, about 64k tokens, per call.)
_READ_FILE_MAX_CHARS = 48_000
# Most entries a listing returns; the rest are counted, not shown.
MAX_LISTED_ENTRIES = 200


def cap_listing(entries: list[str], offset: int | None = None) -> list[str]:
    """``entries`` cut to ``MAX_LISTED_ENTRIES``, with a last line saying how many were left out.

    With ``offset`` (a caller that pages), the page starts there and the last line names the next offset, so the
    whole listing stays reachable; without it the line asks the caller to narrow the path or pattern.
    """
    start = max(0, offset or 0)
    page = entries[start : start + MAX_LISTED_ENTRIES]
    left_out = len(entries) - start - len(page)
    if left_out <= 0:
        return page
    if offset is None:
        return [*page, f"... ({left_out} more not shown; narrow the path or pattern)"]
    return [*page, f"... ({left_out} more not shown; call again with offset={start + len(page)} for the next page)"]


def read_file(filepath: str, offset: int = 0) -> str:
    """Read a file from the repository. Useful for reusing existing code.

    Args:
        filepath: Path of the file, relative to the repository root.
        offset: Character to start from. A long file is returned in pages; the truncation notice gives the next offset.
    """
    try:
        path = resolve_sandboxed(filepath)
    except PathTraversalError as e:
        return f"Error reading file: {e}"
    try:
        content = path.read_text(errors="replace")
    except Exception as e:
        return f"Error reading file: {e}"
    offset = max(0, offset)
    page = content[offset : offset + _READ_FILE_MAX_CHARS]
    end = offset + len(page)
    if end < len(content):
        return page + (
            f"\n... (truncated: characters {offset}-{end} of {len(content)} shown; "
            f"call read_file again with offset={end} for more)"
        )
    return page


def list_dir(directory: str = ".", offset: int = 0) -> str:
    """List the files in the given directory, 200 at a time; pass ``offset`` for the next page."""
    try:
        return "\n".join(cap_listing(sorted(os.listdir(resolve_sandboxed(directory))), offset=offset))
    except Exception as e:
        return f"Error listing directory: {e}"


def write_file(filepath: str, content: str) -> str:
    """Write or overwrite a file with the given content."""
    try:
        root = sandbox_root()
        # Re-validate through resolve_sandboxed so absolute paths inside the root are accepted.
        relative = resolve_sandboxed(filepath).relative_to(root)
        safe_write(root, str(relative), content)
        return f"Successfully wrote {len(content)} characters to {filepath}"
    except Exception as e:
        return f"Error writing file: {e}"


# Read access is limited to agents that inspect code. write_file lives in its own category that no agent is
# assigned by default: Artifact-producing agents hand their files to the pipeline writer instead.
register_tool(
    "read_file",
    read_file,
    "Read the contents of a file from the repository. Useful for understanding existing codebase or finding reusable utilities.",
    ["fs_read"],
    requires_workspace=True,
)

register_tool(
    "list_dir",
    list_dir,
    "List the files in the given directory, 200 at a time (pass offset for the next page). "
    "Useful for exploring the repository layout.",
    ["fs_read"],
    requires_workspace=True,
)

register_tool(
    "write_file",
    write_file,
    "Write or overwrite a file with the given content.",
    ["fs_write"],
)
