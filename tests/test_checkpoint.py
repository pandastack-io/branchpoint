"""Tests for the Checkpoint DAG node (pure — no SDK)."""

from __future__ import annotations

import dataclasses

import pytest

from branchpoint._ids import checkpoint_id
from branchpoint.checkpoint import Checkpoint


def make_cp(**overrides) -> Checkpoint:
    base = dict(
        snapshot_id="snap_0001",
        parent_id=None,
        label="root",
        template="code-interpreter",
        created_at="2026-06-15T10:00:00Z",
    )
    base.update(overrides)
    cid = checkpoint_id(
        snapshot_id=base["snapshot_id"],
        parent_id=base["parent_id"],
        label=base["label"],
        created_at=base["created_at"],
    )
    return Checkpoint(id=cid, **base)


def test_id_is_deterministic_for_same_content():
    a = checkpoint_id(snapshot_id="snap_1", parent_id=None, label="x", created_at="t")
    b = checkpoint_id(snapshot_id="snap_1", parent_id=None, label="x", created_at="t")
    assert a == b


def test_id_is_8_hex_chars():
    cid = checkpoint_id(snapshot_id="snap_1", parent_id="abc", label="y", created_at="t")
    assert len(cid) == 8
    assert all(c in "0123456789abcdef" for c in cid)


def test_id_changes_with_any_field():
    base = dict(snapshot_id="snap_1", parent_id="p", label="L", created_at="t")
    base_id = checkpoint_id(**base)
    assert checkpoint_id(**{**base, "snapshot_id": "snap_2"}) != base_id
    assert checkpoint_id(**{**base, "parent_id": "q"}) != base_id
    assert checkpoint_id(**{**base, "label": "M"}) != base_id
    assert checkpoint_id(**{**base, "created_at": "u"}) != base_id


def test_to_dict_from_dict_round_trip():
    cp = make_cp(step=5, metadata={"k": "v"}, source_sandbox_id="sbx_1")
    d = cp.to_dict()
    assert isinstance(d, dict)
    cp2 = Checkpoint.from_dict(d)
    assert cp2 == cp


def test_from_dict_tolerates_missing_optional_fields():
    minimal = {
        "id": "deadbeef",
        "snapshot_id": "snap_1",
        "parent_id": None,
        "label": "x",
        "template": "code-interpreter",
        "created_at": "2026-06-15T10:00:00Z",
    }
    cp = Checkpoint.from_dict(minimal)
    assert cp.step is None
    assert cp.metadata == {}
    assert cp.source_sandbox_id is None


def test_checkpoint_is_frozen():
    cp = make_cp()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cp.label = "mutated"  # type: ignore[misc]


def test_checkpoint_uses_slots():
    cp = make_cp()
    # slots=True means no __dict__; assigning an unknown attr is rejected
    # (the exact exception type differs across CPython versions for frozen+slots).
    assert not hasattr(cp, "__dict__")
    with pytest.raises((AttributeError, dataclasses.FrozenInstanceError, TypeError)):
        cp.bogus = 1  # type: ignore[attr-defined]


def test_short_aliases_id():
    cp = make_cp()
    assert cp.short == cp.id


def test_metadata_default_is_independent():
    a = make_cp(label="a")
    b = make_cp(label="b")
    # frozen + default_factory => each instance gets its own empty dict.
    assert a.metadata is not b.metadata
