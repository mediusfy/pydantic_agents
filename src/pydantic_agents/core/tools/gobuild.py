"""Go build and vet tools for shift-left validation during code generation."""

import asyncio
import tempfile

from pydantic_agents.core.exceptions import SandboxUnavailableError
from pydantic_agents.core.sandbox import spawn_untrusted_subprocess
from pydantic_agents.core.tools.go_common import init_and_tidy
from pydantic_agents.core.tools.registry import register_tool
from pydantic_agents.core.utils import WRITE_NAME_ERRORS, kill_and_reap, safe_write

GO_BUILD_TIMEOUT = 60.0
GO_VET_TIMEOUT = 60.0
_MAX_OUTPUT_CHARS = 16_000


def _write_files(temp_dir: str, files: dict[str, str]) -> None:
    """Write a dict of file paths to content into temp_dir; raises (see WRITE_NAME_ERRORS) if a name escapes it or is invalid."""
    for filename, content in files.items():
        safe_write(temp_dir, filename, content)


async def _run_go_cmd(
    temp_dir: str,
    subcommand: str,
    label: str,
    timeout: float,
    success_msg: str,
    timeout_msg: str,
) -> str:
    """Run ``go <subcommand> ./...`` inside the sandbox and return a formatted result string."""
    try:
        proc = await spawn_untrusted_subprocess("go", subcommand, "./...", cwd=temp_dir, allow_network=False)
    except SandboxUnavailableError as e:
        return f"{label} FAILED: {e}"
    except FileNotFoundError:
        return f"{label} FAILED: the 'go' toolchain is not installed."
    try:
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        await kill_and_reap(proc)
        return f"{label} FAILED: {timeout_msg}"

    if proc.returncode == 0:
        return success_msg
    return f"{label} FAILED:\n{stderr.decode(errors='replace')[-_MAX_OUTPUT_CHARS:]}"


async def _run_build(temp_dir: str) -> str:
    """Run go build inside the sandbox and return result string."""
    return await _run_go_cmd(
        temp_dir,
        "build",
        "BUILD",
        GO_BUILD_TIMEOUT,
        "SUCCESS: Code compiled successfully.",
        "'go build' timed out (possible circular dependency or slow proxy).",
    )


async def _run_vet(temp_dir: str) -> str:
    """Run go vet inside the sandbox and return result string."""
    return await _run_go_cmd(
        temp_dir,
        "vet",
        "VET",
        GO_VET_TIMEOUT,
        "SUCCESS: Code passed go vet.",
        "'go vet' timed out.",
    )


async def _run_go_check(
    files: dict[str, str],
    subcommand: str,
    label: str,
    timeout: float,
    success_msg: str,
    timeout_msg: str,
) -> str:
    """Write ``files`` to a temporary module, tidy dependencies, and run ``go <subcommand> ./...``."""
    with tempfile.TemporaryDirectory() as temp_dir:
        try:
            _write_files(temp_dir, files)
        except WRITE_NAME_ERRORS as e:
            return f"{label} FAILED: cannot write the given files: {e}"
        err = await init_and_tidy(temp_dir)
        if err:
            return f"{label} FAILED: {err}"
        return await _run_go_cmd(temp_dir, subcommand, label, timeout, success_msg, timeout_msg)


async def run_go_build(files: dict[str, str]) -> str:
    """
    Writes the provided Go files to a temporary directory and runs
    'go mod init', 'go mod tidy', and 'go build ./...'.

    Returns 'SUCCESS' if it compiles, or the compiler error output if it fails.

    Args:
        files: A dictionary mapping file paths (e.g., 'main.go') to their string content.
    """
    return await _run_go_check(
        files,
        "build",
        "BUILD",
        GO_BUILD_TIMEOUT,
        "SUCCESS: Code compiled successfully.",
        "'go build' timed out (possible circular dependency or slow proxy).",
    )


async def run_go_vet(files: dict[str, str]) -> str:
    """
    Writes the provided Go files to a temporary directory and runs
    'go mod init', 'go mod tidy', and 'go vet ./...'.

    Returns 'SUCCESS' if it passes, or the vet error output if it fails.

    Args:
        files: A dictionary mapping file paths (e.g., 'main.go') to their string content.
    """
    return await _run_go_check(
        files,
        "vet",
        "VET",
        GO_VET_TIMEOUT,
        "SUCCESS: Code passed go vet.",
        "'go vet' timed out.",
    )


register_tool(
    "run_go_build",
    run_go_build,
    "Compile Go code to check for syntax and import errors. Pass a dict of filename -> content.",
    ["go_build"],
)

register_tool(
    "run_go_vet",
    run_go_vet,
    "Run go vet on Go code to check for suspicious constructs. Pass a dict of filename -> content.",
    ["go_build"],
)
