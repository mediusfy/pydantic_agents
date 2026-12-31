"""Render reviewable OpenClaw fragments for the fixed, local Devbox pilot. No writes or API calls."""

import argparse
import json
import re
from typing import Any

VERIFIER = "devbox-verifier"


def render(node_id: str, mac_user: str) -> dict[str, Any]:
    """Pin one paired Mac and one literal executable. Never accept a command or checkout from the caller."""
    if not re.fullmatch(r"[a-f0-9]{64}", node_id):
        raise ValueError("use the full paired Mac node ID")
    if not re.fullmatch(r"[a-z_][a-z0-9_-]{0,31}", mac_user) or mac_user == "root":
        raise ValueError("expected an unprivileged Mac short user name")

    executable = f"/Users/{mac_user}/.local/share/devbox/pilot/devbox-pilot"
    agent = {
        "name": "Devbox verifier",
        "workspace": "~/.openclaw/workspace-devbox-verifier",
        "model": {"primary": "litellm/subagent", "fallbacks": []},
        "skills": [],
        "tools": {
            "allow": ["exec"],
            "elevated": {"enabled": False},
            "exec": {
                "host": "node",
                "node": node_id,
                "mode": "allowlist",
                "safeBins": [],
                "strictInlineEval": True,
                "timeoutSeconds": 1800,
            },
        },
    }
    approval = {
        "security": "allowlist",
        "ask": "off",
        "askFallback": "deny",
        "allowAlways": False,
        "autoAllowSkills": False,
        "allowlist": [{"pattern": executable, "argPattern": "^--apply$"}],
    }
    return {
        "gateway": {"agents": {"entries": {VERIFIER: agent}}},
        "mac": {"agents": {VERIFIER: approval}},
        "instructions": (
            "For an authorized bundled Devbox fixture verification, run exactly once on your pinned node: "
            f"{executable} --apply\n"
            "Reject requests for a different command, path, environment, argument or node. "
            "Do not retry or switch hosts on failure. Report the individual verdicts and overall pilot outcome. "
            "Never report a project as verified from this synthetic result."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node-id", required=True)
    parser.add_argument("--mac-user", required=True)
    args = parser.parse_args()
    try:
        result = render(args.node_id, args.mac_user)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
