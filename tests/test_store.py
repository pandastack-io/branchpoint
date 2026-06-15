"""Tests for the CheckpointStore protocol + JSONStore."""

from __future__ import annotations

import json

import pytest

from branchpoint.checkpoint import Checkpoint
from branchpoint.errors import CheckpointNotFound, StoreError
from branchpoint.store import CheckpointStore, JSONStore, default_store_path


def cp(id_: str, parent: str | None, label: str = "") -> Checkpoint:
    return Checkpoint(
        id=id_,
        snapshot_id=f"snap_{id_}",
        parent_id=parent,
        label=label,
        template="code-interpreter",
        created_at="2026-06-15T10:00:00Z",
    )


def test_jsonstore_is_a_checkpointstore(json_store):
    assert isinstance(json_store, CheckpointStore)


def test_add_get_round_trip(json_store):
    c = cp("aaaaaaaa", None, "root")
    json_store.add("main", c)
    assert json_store.get("main", "aaaaaaaa") == c


def test_get_missing_raises(json_store):
    with pytest.raises(CheckpointNotFound):
        json_store.get("main", "nope")


def test_all_preserves_insertion_order(json_store):
    a, b, c = cp("aaaaaaaa", None), cp("bbbbbbbb", "aaaaaaaa"), cp("cccccccc", "bbbbbbbb")
    for x in (a, b, c):
        json_store.add("main", x)
    assert [x.id for x in json_store.all("main")] == ["aaaaaaaa", "bbbbbbbb", "cccccccc"]


def test_head_set_and_get(json_store):
    json_store.add("main", cp("aaaaaaaa", None))
    assert json_store.head("main") is None
    json_store.set_head("main", "aaaaaaaa")
    assert json_store.head("main") == "aaaaaaaa"


def test_add_is_idempotent_for_identical_node(json_store):
    c = cp("aaaaaaaa", None)
    json_store.add("main", c)
    json_store.add("main", c)  # no error
    assert len(json_store.all("main")) == 1


def test_conflicting_add_raises_storeerror(json_store):
    json_store.add("main", cp("aaaaaaaa", None, "first"))
    conflicting = cp("aaaaaaaa", None, "DIFFERENT label")
    with pytest.raises(StoreError):
        json_store.add("main", conflicting)


def test_remove_with_children_rejected(json_store):
    json_store.add("main", cp("aaaaaaaa", None))
    json_store.add("main", cp("bbbbbbbb", "aaaaaaaa"))
    with pytest.raises(StoreError):
        json_store.remove("main", "aaaaaaaa")


def test_remove_leaf_ok(json_store):
    json_store.add("main", cp("aaaaaaaa", None))
    json_store.add("main", cp("bbbbbbbb", "aaaaaaaa"))
    json_store.remove("main", "bbbbbbbb")
    assert [x.id for x in json_store.all("main")] == ["aaaaaaaa"]


def test_multi_timeline_isolation(json_store):
    json_store.add("main", cp("aaaaaaaa", None, "main-cp"))
    json_store.add("experiment", cp("bbbbbbbb", None, "exp-cp"))
    assert [x.id for x in json_store.all("main")] == ["aaaaaaaa"]
    assert [x.id for x in json_store.all("experiment")] == ["bbbbbbbb"]
    assert set(json_store.timelines()) == {"main", "experiment"}


def test_persistence_across_instances(store_path):
    s1 = JSONStore(store_path)
    s1.add("main", cp("aaaaaaaa", None, "persisted"))
    s1.set_head("main", "aaaaaaaa")
    s1.flush()

    s2 = JSONStore(store_path)
    assert s2.get("main", "aaaaaaaa").label == "persisted"
    assert s2.head("main") == "aaaaaaaa"


def test_atomic_write_produces_valid_json(store_path):
    s = JSONStore(store_path)
    s.add("main", cp("aaaaaaaa", None))
    s.flush()
    raw = json.loads(store_path.read_text())
    assert raw["schema"] == 1
    assert "main" in raw["timelines"]


def test_schema_version_recorded(store_path):
    s = JSONStore(store_path)
    s.add("main", cp("aaaaaaaa", None))
    s.flush()
    raw = json.loads(store_path.read_text())
    assert raw.get("schema") == 1


def test_empty_timeline_returns_empty_list(json_store):
    assert json_store.all("never-created") == []
    assert json_store.head("never-created") is None


def test_default_store_path_under_home(branchpoint_home):
    p = default_store_path()
    assert str(p).startswith(str(branchpoint_home))
    assert p.name == "store.json"


def test_set_head_to_none_clears(json_store):
    json_store.add("main", cp("aaaaaaaa", None))
    json_store.set_head("main", "aaaaaaaa")
    json_store.set_head("main", None)
    assert json_store.head("main") is None


def test_corrupt_store_raises_storeerror(store_path):
    store_path.write_text("{ this is not valid json")
    with pytest.raises(StoreError):
        JSONStore(store_path).all("main")
