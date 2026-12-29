"""validate_frontend_code: real lint and type-check configs, both checks always run, and a missing toolchain is
reported as unavailable rather than as an error in the component."""

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic_agents.core.sandbox import unwrap_sandbox_command
from pydantic_agents.core.tools import frontend_tools


def _proc(returncode: int, out: bytes = b"") -> MagicMock:
    return MagicMock(returncode=returncode, communicate=AsyncMock(return_value=(out, b"")))


async def test_without_the_toolchain_it_reports_unavailable_and_runs_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("FRONTEND_NODE_MODULES", str(tmp_path / "missing"))
    with patch("asyncio.create_subprocess_exec", AsyncMock()) as spawn:
        result = await frontend_tools.validate_frontend_code("Button.vue", "<template/>")
    assert result.startswith("VALIDATION UNAVAILABLE")
    assert "not an error in the code" in result
    spawn.assert_not_awaited()


async def test_a_partial_toolchain_is_unavailable(frontend_toolchain, monkeypatch):
    (frontend_toolchain / "eslint-plugin-vue" / "package.json").unlink()
    with patch("asyncio.create_subprocess_exec", AsyncMock()) as spawn:
        result = await frontend_tools.validate_frontend_code("Button.vue", "<template/>")
    assert result.startswith("VALIDATION UNAVAILABLE")
    spawn.assert_not_awaited()


async def test_configs_and_the_toolchain_link_sit_next_to_the_component(frontend_toolchain, monkeypatch):
    monkeypatch.setenv("SANDBOX_BACKEND", "none")
    seen: dict[str, object] = {}

    async def spawn(*args, **kwargs):
        cwd = Path(kwargs["cwd"])
        seen["link"] = (cwd / "node_modules").resolve()
        seen["eslint"] = (cwd / "eslint.config.mjs").read_text()
        seen["tsconfig"] = json.loads((cwd / "tsconfig.json").read_text())
        return _proc(0)

    with patch("asyncio.create_subprocess_exec", spawn):
        result = await frontend_tools.validate_frontend_code("components/Button.vue", "<template/>")

    assert result == "SUCCESS"
    assert seen["link"] == frontend_toolchain.resolve()
    assert "eslint-plugin-vue" in str(seen["eslint"]) and "typescript-eslint" in str(seen["eslint"])
    tsconfig = seen["tsconfig"]
    assert isinstance(tsconfig, dict)
    assert tsconfig["include"] == ["components/Button.vue"]
    assert tsconfig["compilerOptions"]["strict"] is True
    assert "DOM" in tsconfig["compilerOptions"]["lib"]


async def test_a_type_error_fails_even_when_the_linter_passes(frontend_toolchain):
    """Before 2026-12-29 a clean lint returned SUCCESS without running vue-tsc at all."""
    procs = [_proc(0), _proc(2, b"Button.vue(3,1): error TS2322")]
    with patch("asyncio.create_subprocess_exec", AsyncMock(side_effect=procs)) as spawn:
        result = await frontend_tools.validate_frontend_code("Button.vue", "<template/>")
    assert result.startswith("VALIDATION FAILED:\nCompiler Errors:\nButton.vue(3,1): error TS2322")
    assert "Linter Errors" not in result
    tsc = unwrap_sandbox_command(spawn.await_args_list[1].args)
    assert tsc[2:] == ("vue-tsc", "--noEmit", "-p", "tsconfig.json")


async def test_a_missing_type_checker_is_unavailable_not_a_lint_result(frontend_toolchain):
    with patch("asyncio.create_subprocess_exec", AsyncMock(side_effect=[_proc(0), FileNotFoundError("npx")])):
        result = await frontend_tools.validate_frontend_code("Button.vue", "<template/>")
    assert result.startswith("VALIDATION UNAVAILABLE") and "vue-tsc" in result


async def test_the_type_check_finds_the_component_under_a_symlinked_temp_dir(frontend_toolchain, tmp_path, monkeypatch):
    """macOS: TMPDIR sits under the /var -> /private/var link and safe_write returns the resolved path, so a relative
    path computed against the unresolved temp dir pointed outside it ("TS18003: No inputs were found")."""
    real = tmp_path / "real-tmp"
    real.mkdir()
    link = tmp_path / "link-tmp"
    link.symlink_to(real, target_is_directory=True)
    monkeypatch.setattr(frontend_tools.tempfile, "tempdir", str(link))
    seen: dict[str, object] = {}

    async def spawn(*_args, **kwargs):
        seen["tsconfig"] = json.loads((Path(kwargs["cwd"]) / "tsconfig.json").read_text())
        return _proc(0)

    with patch("asyncio.create_subprocess_exec", spawn):
        assert await frontend_tools.validate_frontend_code("Button.vue", "<template/>") == "SUCCESS"
    tsconfig = seen["tsconfig"]
    assert isinstance(tsconfig, dict)
    assert tsconfig["include"] == ["Button.vue"]


async def test_lint_errors_survive_a_type_checker_that_could_not_run(frontend_toolchain):
    with patch("asyncio.create_subprocess_exec", AsyncMock(side_effect=[_proc(1, b"lint err"), FileNotFoundError()])):
        result = await frontend_tools.validate_frontend_code("Button.vue", "<template/>")
    assert result.startswith("VALIDATION FAILED:\nLinter Errors:\nlint err")
    assert "type check did not run: VALIDATION UNAVAILABLE" in result


async def test_the_validators_own_file_names_are_refused(frontend_toolchain):
    for name in ("tsconfig.json", "eslint.config.mjs", "node_modules/Button.vue"):
        with patch("asyncio.create_subprocess_exec", AsyncMock()) as spawn:
            result = await frontend_tools.validate_frontend_code(name, "<template/>")
        assert result.startswith("VALIDATION FAILED") and "reserved" in result, name
        spawn.assert_not_awaited()
