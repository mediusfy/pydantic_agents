"""Guard the narrow scope of the offline OpenClaw policy renderer."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.devbox_verifier import render

NODE = "ab" * 32
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "devbox_verifier.py"


@pytest.mark.parametrize("node", ["", "Drew Mac", "*", NODE[:-1], NODE + "1", NODE + "\n", "z" * 64])
def test_node_requires_complete_id(node):
    with pytest.raises(ValueError, match="node ID"):
        render(node, "dev")


@pytest.mark.parametrize("user", ["", "root", "../dev", "dev/*", "a b", "dev;", "$USER", "dev\n", "a" * 33])
def test_user_cannot_modify_the_pattern(user):
    with pytest.raises(ValueError, match="short user"):
        render(NODE, user)


def test_cli_is_read_only_and_limited_to_one_agent(tmp_path):
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--node-id", NODE, "--mac-user", "build_user"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    assert not list(tmp_path.iterdir())
    policy = json.loads(result.stdout)
    agent = policy["gateway"]["agents"]["entries"]["devbox-verifier"]
    assert policy["gateway"] == {"agents": {"entries": {"devbox-verifier": agent}}}
    assert agent["skills"] == []
    assert agent["model"] == {"primary": "litellm/subagent", "fallbacks": []}
    assert agent["tools"] == {
        "allow": ["exec"],
        "elevated": {"enabled": False},
        "exec": {
            "host": "node",
            "node": NODE,
            "mode": "allowlist",
            "safeBins": [],
            "strictInlineEval": True,
            "timeoutSeconds": 1800,
        },
    }
    executable = "/Users/build_user/.local/share/devbox/pilot/devbox-pilot"
    rule = {"pattern": executable, "argPattern": "^--apply$"}
    assert policy["mac"] == {
        "agents": {
            "devbox-verifier": {
                "security": "allowlist",
                "ask": "off",
                "askFallback": "deny",
                "allowAlways": False,
                "autoAllowSkills": False,
                "allowlist": [rule],
            }
        }
    }
    assert executable + " --apply" in policy["instructions"]
    assert re.fullmatch(rule["argPattern"], "--apply")
    assert not re.fullmatch(rule["argPattern"], "--apply --all")


@pytest.mark.parametrize(
    "arguments,reason",
    [
        (["--node-id", NODE, "--mac-user", "dev", "--command", "go"], "unrecognized arguments"),
        (["--node-id", NODE, "--mac-user", "root"], "unprivileged Mac"),
        (["--node-id", NODE[:-1], "--mac-user", "dev"], "full paired Mac"),
    ],
)
def test_cli_rejects_invalid_arguments(tmp_path, arguments, reason):
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), *arguments],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 2
    assert reason in result.stderr
    assert "Traceback" not in result.stderr
    assert not result.stdout
    assert not list(tmp_path.iterdir())
