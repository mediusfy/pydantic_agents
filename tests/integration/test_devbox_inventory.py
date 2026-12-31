"""Exercise the CLI against recorded-format provider responses, without cloud access."""

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "devbox_inventory.py"


@pytest.fixture
def provider(tmp_path):
    cli = tmp_path / "hcloud"
    cli.write_text(
        """#!/usr/bin/env python3
import os, sys
from pathlib import Path
Path("provider-called").touch()
assert not any(k.startswith("HCLOUD_") for k in os.environ)
assert sys.argv[1:3] == ["--context", "personal"]
assert sys.argv[3] in ("server", "primary-ip")
assert sys.argv[4:] == ["list", "-o", "json"]
print(Path(sys.argv[3]).read_text())
"""
    )
    cli.chmod(0o700)

    def serve(servers, ips):
        (tmp_path / "server").write_text(json.dumps(servers))
        (tmp_path / "primary-ip").write_text(json.dumps(ips))

    return serve


def run(tmp_path, *args):
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--context", "personal", *args],
        cwd=tmp_path,
        env={**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", "HCLOUD_CONTEXT": "other"},
        timeout=15,
        capture_output=True,
        text=True,
        check=False,
    )


def server(identifier, ip):
    return {"id": identifier, "public_net": {"ipv4": {"id": ip}, "ipv6": None}, "name": "private-host-name"}


def address(identifier, owner):
    return {"id": identifier, "assignee_id": owner, "assignee_type": "server", "ip": "192.0.2.1"}


def test_read_only_drill(tmp_path, provider):
    before = tmp_path / "before"
    active = tmp_path / "active"
    check = ("verify", "--before", before, "--active", active, "--server-id", "2")
    provider([server(1, 11)], [address(11, 1)])
    assert run(tmp_path, "capture", before).returncode == 0
    assert stat.S_IMODE(before.stat().st_mode) == 0o600
    assert json.loads(before.read_text()) == {"context": "personal", "servers": [1], "assignments": [[11, 1]]}
    provider([server(1, 11), server(2, 22)], [address(11, 1), address(22, 2)])
    assert run(tmp_path, "capture", before).returncode == 2
    assert run(tmp_path, "capture", active).returncode == 0
    assert run(tmp_path, *check).returncode == 2
    provider([server(1, 11)], [address(11, 1), address(22, None)])
    assert run(tmp_path, *check).returncode == 2
    provider([server(1, 11)], [address(11, 1)])
    assert run(tmp_path, *check).returncode == 0
    (tmp_path / "primary-ip").unlink()
    assert run(tmp_path, *check).returncode == 2


@pytest.mark.parametrize(
    "before,active,server_id,error",
    [
        ("other", "personal", "2", "Context changed"),
        ("personal", "other", "2", "Context changed"),
        ("other", "other", "2", "Context changed"),
        ("personal", "personal", "0", "Invalid inventory"),
        ("personal", "personal", "-1", "Invalid inventory"),
        ("personal", "personal", "3", "Expected exactly the bound server"),
    ],
)
def test_invalid_allocation_never_queries_provider(tmp_path, provider, before, active, server_id, error):
    (tmp_path / "before").write_text(json.dumps({"context": before, "servers": [1], "assignments": []}))
    (tmp_path / "active").write_text(json.dumps({"context": active, "servers": [1, 2], "assignments": [[22, 2]]}))
    result = run(tmp_path, "verify", "--before", "before", "--active", "active", "--server-id", server_id)
    assert result.returncode == 2
    assert error in result.stderr
    assert not (tmp_path / "provider-called").exists()


@pytest.mark.parametrize(
    "ips", [None, [], [address(11, 2)], [address(11, 1), address(11, 1)], [address(11, 1) | {"assignee_type": None}]]
)
def test_bad_provider_data_cannot_create_evidence(tmp_path, provider, ips):
    provider([server(1, 11)], ips)
    result = run(tmp_path, "capture", "snapshot")
    assert result.returncode == 2
    assert "private-host-name" not in result.stderr
    assert not (tmp_path / "snapshot").exists()
