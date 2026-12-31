"""Only a witnessed new server and its new addresses can pass a release check."""

import pytest
from pydantic import ValidationError

from scripts.devbox_inventory import Snapshot, verify_allocation, verify_release

BEFORE = Snapshot(context="personal", servers=[1], assignments=[(11, 1), (12, None)])
ACTIVE = Snapshot(context="personal", servers=[1, 2], assignments=[(11, 1), (12, None), (21, 2), (22, 2)])


def test_confirm_exact_release_independent_of_order():
    final = Snapshot(context="personal", servers=[1], assignments=[(12, None), (11, 1)])
    verify_allocation(BEFORE, ACTIVE, 2)
    verify_release(BEFORE, final)


@pytest.mark.parametrize(
    "change",
    [
        {"servers": []},
        {"servers": [1, 1]},
        {"servers": [True]},
        {"servers": [0]},
        {"servers": ["1"]},
        {"assignments": [(11, 1), (11, None)]},
        {"assignments": [(11, 2)]},
        {"context": "--help"},
        {"context": "../config"},
        {"unexpected": True},
    ],
)
def test_reject_incomplete_or_ambiguous_snapshot(change):
    with pytest.raises(ValidationError):
        Snapshot.model_validate(BEFORE.model_dump() | change)


@pytest.mark.parametrize(
    "change",
    [
        {"context": "other"},
        {"servers": [1, 2, 3]},
        {"assignments": [(11, 1), (12, 2)]},
        {"assignments": [(11, 1), (12, None)]},
        {"assignments": [(11, 1), (21, 2)]},
        {"assignments": [(11, 1), (12, None), (21, 2), (22, None)]},
        {"assignments": [(11, None), (12, None), (21, 2)]},
    ],
)
def test_reject_unrelated_changes_or_reused_ip(change):
    active = Snapshot.model_validate(ACTIVE.model_dump() | change)
    with pytest.raises(ValueError):
        verify_allocation(BEFORE, active, 2)


@pytest.mark.parametrize("server", [1, 3, 0, False, "2"])
def test_require_exact_new_server_id(server):
    with pytest.raises(ValueError):
        verify_allocation(BEFORE, ACTIVE, server)


@pytest.mark.parametrize(
    "change",
    [
        {"context": "other"},
        {"servers": [1, 2]},
        {"servers": [1, 3]},
        {"assignments": [(11, 1), (12, None), (21, None)]},
        {"assignments": [(11, 1), (12, None), (22, 1)]},
        {"assignments": [(11, 1)]},
    ],
)
def test_reject_retained_resources_and_drift(change):
    current = Snapshot.model_validate(BEFORE.model_dump() | change)
    with pytest.raises(ValueError):
        verify_release(BEFORE, current)
