"""Frontend build and validation tools."""

import asyncio
import json
import os
import tempfile
from pathlib import Path

from pydantic_agents.core.exceptions import SandboxUnavailableError
from pydantic_agents.core.sandbox import spawn_untrusted_subprocess
from pydantic_agents.core.tools.registry import register_tool
from pydantic_agents.core.utils import WRITE_NAME_ERRORS, kill_and_reap, safe_write

FRONTEND_VALIDATE_TIMEOUT = 60.0
_MAX_OUTPUT_CHARS = 16_000


# Global node_modules of the image's Node toolchain (Dockerfile ``nodetoolchain`` stage). The lint and type-check
# configs written next to the component import from it through a ``node_modules`` link, so nothing is installed or
# fetched at validation time.
DEFAULT_FRONTEND_NODE_MODULES = "/usr/local/lib/node_modules"
# Names in the temp dir the validator itself writes; a component may not take them.
_RESERVED_NAMES = frozenset({"node_modules", "eslint.config.mjs", "tsconfig.json"})
FRONTEND_PACKAGES = ("eslint", "eslint-plugin-vue", "typescript", "typescript-eslint", "vue", "vue-tsc")

# ESLint 9+ refuses to run without a flat config, and cannot parse a .vue file without eslint-plugin-vue: with no config
# every component failed validation, however good, so the frontend agent could never reach SUCCESS (found 2026-12-29).
_ESLINT_CONFIG = """import pluginVue from "eslint-plugin-vue";
import tseslint from "typescript-eslint";

export default [
  ...pluginVue.configs["flat/essential"],
  ...tseslint.configs.recommended.map((c) => ({ ...c, files: ["**/*.ts", "**/*.tsx"] })),
  { files: ["**/*.vue"], languageOptions: { parserOptions: { parser: tseslint.parser } } },
];
"""


def _tsconfig(file_name: str) -> str:
    """Strict type check of the one component, with the DOM and ES2022 libs and Vue's types (vue-tsc has none alone)."""
    return json.dumps(
        {
            "compilerOptions": {
                "target": "ES2022",
                "module": "ESNext",
                "moduleResolution": "Bundler",
                "lib": ["ES2022", "DOM", "DOM.Iterable"],
                "strict": True,
                "noEmit": True,
                "skipLibCheck": True,
                "jsx": "preserve",
            },
            "include": [file_name],
        }
    )


def _frontend_node_modules() -> Path | None:
    """The toolchain's node_modules when every package the validation needs is in it, else None."""
    root = Path(os.environ.get("FRONTEND_NODE_MODULES", DEFAULT_FRONTEND_NODE_MODULES))
    if all((root / pkg / "package.json").is_file() for pkg in FRONTEND_PACKAGES):
        return root
    return None


async def _run_check(temp_dir: str, label: str, *cmd: str) -> tuple[int | None, str]:
    """Run one offline check in the sandbox; (returncode, output), or (None, message) when it could not finish."""
    try:
        proc = await spawn_untrusted_subprocess(*cmd, cwd=temp_dir, allow_network=False)
    except SandboxUnavailableError as e:
        return None, f"VALIDATION FAILED: {e}"
    except FileNotFoundError:
        return None, f"VALIDATION UNAVAILABLE: the frontend {label} ('npx' / '{cmd[2]}') is not installed."
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=FRONTEND_VALIDATE_TIMEOUT)
    except TimeoutError:
        await kill_and_reap(proc)
        return None, f"VALIDATION FAILED: {label.capitalize()} timed out."
    output = f"{stdout.decode(errors='replace')}\n{stderr.decode(errors='replace')}".strip()
    return proc.returncode, output[-_MAX_OUTPUT_CHARS:]


async def validate_frontend_code(file_name: str, source_code: str) -> str:
    """
    Validates a frontend component (e.g., Vue or TSX) by writing it to an isolated temporary directory and running
    offline 'npx --no-install eslint' (eslint-plugin-vue, typescript-eslint) and 'npx --no-install vue-tsc' (strict).

    Args:
        file_name: The name of the file (e.g. 'Button.vue')
        source_code: The string content of the component.

    Returns:
        'SUCCESS' when both the linter and the type check pass; 'VALIDATION FAILED: ...' with their errors; or
        'VALIDATION UNAVAILABLE: ...' when this machine has no frontend toolchain, which says nothing about the code.
    """
    node_modules = _frontend_node_modules()
    if Path(file_name).parts[:1] and Path(file_name).parts[0] in _RESERVED_NAMES:
        return f"VALIDATION FAILED: {file_name!r} is reserved for the validator's own config; rename the component."
    with tempfile.TemporaryDirectory() as temp_dir:
        try:
            filepath = str(safe_write(temp_dir, file_name, source_code))
        except WRITE_NAME_ERRORS as e:
            return f"VALIDATION FAILED: cannot write {file_name!r}: {e}"
        if node_modules is None:
            return (
                "VALIDATION UNAVAILABLE: the frontend toolchain (" + ", ".join(FRONTEND_PACKAGES) + ") is not "
                "installed here, so the component was not checked. This is not an error in the code."
            )
        # safe_write returns the resolved path; on macOS the temp dir sits under the /var -> /private/var link.
        relative = os.path.relpath(filepath, os.path.realpath(temp_dir))
        Path(temp_dir, "node_modules").symlink_to(node_modules, target_is_directory=True)
        Path(temp_dir, "eslint.config.mjs").write_text(_ESLINT_CONFIG, encoding="utf-8")
        Path(temp_dir, "tsconfig.json").write_text(_tsconfig(relative), encoding="utf-8")

        lint_rc, lint_out = await _run_check(temp_dir, "linter", "npx", "--no-install", "eslint", filepath)
        if lint_rc is None:
            return lint_out
        tsc_rc, tsc_out = await _run_check(
            temp_dir, "compiler", "npx", "--no-install", "vue-tsc", "--noEmit", "-p", "tsconfig.json"
        )
        if tsc_rc is None:
            if lint_rc != 0:  # real lint errors must not be hidden behind a type checker that could not run
                return f"VALIDATION FAILED:\nLinter Errors:\n{lint_out}\n(type check did not run: {tsc_out})"
            return tsc_out

        failures = []
        if tsc_rc != 0:
            failures.append(f"Compiler Errors:\n{tsc_out}")
        if lint_rc != 0:
            failures.append(f"Linter Errors:\n{lint_out}")
        if not failures:
            return "SUCCESS"
        return "VALIDATION FAILED:\n" + "\n".join(failures)


register_tool(
    "validate_frontend_code",
    validate_frontend_code,
    "Lints and type-checks a Vue/TSX component offline. Use it before returning frontend code.",
    ["frontend_validation"],
)
