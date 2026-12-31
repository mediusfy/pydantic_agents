"""Read-only evidence for a supervised single-worker Hetzner expiry drill."""

import argparse
import os
import subprocess
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

ResourceID = Annotated[int, Field(strict=True, gt=0)]
Context = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")]


class Address(BaseModel):
    id: ResourceID


class PublicNet(BaseModel):
    ipv4: Address | None
    ipv6: Address | None


class Server(BaseModel):
    id: ResourceID
    public_net: PublicNet


class PrimaryIP(BaseModel):
    id: ResourceID
    assignee_id: ResourceID | None
    assignee_type: Literal["server"] | None


class Snapshot(BaseModel):
    """Retain IDs and assignments only. Never persist full hcloud responses."""

    model_config = ConfigDict(extra="forbid")
    context: Context
    servers: list[ResourceID]
    assignments: list[tuple[ResourceID, ResourceID | None]]

    @model_validator(mode="after")
    def check_inventory(self) -> "Snapshot":
        servers = set(self.servers)
        if not servers or len(servers) != len(self.servers):
            raise ValueError("Missing or duplicate reference servers")
        if len(dict(self.assignments)) != len(self.assignments):
            raise ValueError("Duplicate primary IP")
        if any(owner is not None and owner not in servers for _, owner in self.assignments):
            raise ValueError("Unknown primary IP owner")
        return self


def inventory(context: str) -> Snapshot:
    """Cross-check server attachments against an independent list of all project primary IPs."""
    context = TypeAdapter(Context).validate_python(context)

    def listing(resource: str) -> bytes:
        # Ambient token, endpoint and context overrides must not change the selected account.
        return subprocess.run(
            ["hcloud", "--context", context, resource, "list", "-o", "json"],
            env={key: os.environ[key] for key in ("HOME", "PATH") if key in os.environ},
            check=True,
            capture_output=True,
            timeout=20,
        ).stdout

    servers = TypeAdapter(list[Server]).validate_json(listing("server"))
    ips = TypeAdapter(list[PrimaryIP]).validate_json(listing("primary-ip"))
    attached = sorted(
        (address.id, server.id)
        for server in servers
        for address in (server.public_net.ipv4, server.public_net.ipv6)
        if address is not None
    )
    if any(ip.assignee_id is not None and ip.assignee_type != "server" for ip in ips):
        raise ValueError("Unknown primary IP assignee type")
    if attached != sorted((ip.id, ip.assignee_id) for ip in ips if ip.assignee_id is not None):
        raise ValueError("Conflicting provider listings")
    return Snapshot(
        context=context,
        servers=sorted(server.id for server in servers),
        assignments=sorted(((ip.id, ip.assignee_id) for ip in ips), key=lambda pair: pair[0]),
    )


def verify_allocation(before: Snapshot, active: Snapshot, server_id: int) -> None:
    """Compare the exact bound worker against a stable baseline, never a name or slot."""
    server_id = TypeAdapter(ResourceID).validate_python(server_id)
    if before.context != active.context:
        raise ValueError("Context changed")
    baseline = set(before.servers)
    if server_id in baseline or set(active.servers) != baseline | {server_id}:
        raise ValueError("Expected exactly the bound server to appear")
    owned = {ip for ip, owner in active.assignments if owner == server_id}
    if not owned or owned.intersection(dict(before.assignments)):
        raise ValueError("Expected new primary IPs on the bound server")
    if {(ip, owner) for ip, owner in active.assignments if ip not in owned} != set(before.assignments):
        raise ValueError("Unrelated IP inventory changed during allocation")


def verify_release(before: Snapshot, current: Snapshot) -> None:
    """Require the project inventory to return to its original state."""
    if current.context != before.context:
        raise ValueError("Context changed")
    if set(current.servers) != set(before.servers) or set(current.assignments) != set(before.assignments):
        raise ValueError("Release unconfirmed or unrelated inventory changed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("capture").add_argument("output", type=Path)
    check = commands.add_parser("verify")
    check.add_argument("--before", type=Path, required=True)
    check.add_argument("--active", type=Path, required=True)
    check.add_argument("--server-id", type=int, required=True)
    args = parser.parse_args()
    try:
        if args.command == "capture":
            snapshot = inventory(args.context)
            with open(args.output, "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
                stream.write(snapshot.model_dump_json())
            print(f"Recorded {len(snapshot.servers)} servers and {len(snapshot.assignments)} primary IPs.")
            return
        before = Snapshot.model_validate_json(args.before.read_bytes())
        active = Snapshot.model_validate_json(args.active.read_bytes())
        if before.context != args.context:
            raise ValueError("Context changed")
        verify_allocation(before, active, args.server_id)
        verify_release(before, inventory(args.context))
        print("Bound server and its new primary IPs absent. Other IDs and assignments match the baseline.")
    except ValidationError:
        parser.error("Invalid inventory or context. Release unconfirmed.")
    except (OSError, subprocess.SubprocessError) as error:
        parser.error(f"{type(error).__name__} reading or recording inventory. Release unconfirmed.")
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
