"""Tests for retention policies + the garbage collector.

Key invariant under test: GC is non-destructive to HEAD's lineage. HEAD and ALL
its ancestors are always kept, so a purely linear chain is entirely un-prunable.
Pruning only removes nodes that are NOT ancestors of HEAD — abandoned branches —
and only when their whole subtree is also removable.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from branchpoint.checkpoint import Checkpoint
from branchpoint.gc import GarbageCollector, GCResult, RetentionPolicy
from branchpoint.store import JSONStore


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


BASE = datetime(2026, 6, 15, 10, 0, 0, tzinfo=timezone.utc)


def cp(id_: str, parent: str | None, *, label: str = "", minutes: int = 0) -> Checkpoint:
    return Checkpoint(
        id=id_,
        snapshot_id=f"snap_{id_}",
        parent_id=parent,
        label=label,
        template="code-interpreter",
        created_at=iso(BASE + timedelta(minutes=minutes)),
    )


def store_with(tmp_path, nodes, head) -> JSONStore:
    s = JSONStore(tmp_path / "store.json")
    for n in nodes:
        s.add("main", n)
    s.set_head("main", head)
    return s


def branched_store(tmp_path) -> JSONStore:
    """A DAG with an abandoned branch:

    r -> a -> b -> HEAD            (the kept lineage)
          \\-> x -> y               (abandoned branch, prunable)
    """
    nodes = [
        cp("rrrrrrrr", None, minutes=0),
        cp("aaaaaaaa", "rrrrrrrr", minutes=1),
        cp("bbbbbbbb", "aaaaaaaa", minutes=2),
        cp("hhhhhhhh", "bbbbbbbb", minutes=3),  # HEAD
        cp("xxxxxxxx", "aaaaaaaa", minutes=4),  # abandoned branch off a
        cp("yyyyyyyy", "xxxxxxxx", minutes=5),  # abandoned branch tip
    ]
    return store_with(tmp_path, nodes, "hhhhhhhh")


# ---------------------------------------------------------------------------
# Linear chains are un-prunable (the non-destructive invariant).
# ---------------------------------------------------------------------------
def test_linear_chain_keeps_everything_even_with_small_keep_last(tmp_path):
    nodes = [cp(f"{i:08x}", None if i == 0 else f"{i - 1:08x}", minutes=i) for i in range(6)]
    store = store_with(tmp_path, nodes, f"{5:08x}")
    gc = GarbageCollector(
        store, RetentionPolicy(keep_last=1, keep_labeled=False, keep_leaves=False)
    )
    result = gc.run("main")
    # HEAD + all ancestors are always kept -> nothing removable on a single line.
    assert result.removed == []
    assert result.kept == 6


# ---------------------------------------------------------------------------
# Abandoned branches are prunable.
# ---------------------------------------------------------------------------
def test_abandoned_branch_pruned(tmp_path):
    store = branched_store(tmp_path)
    gc = GarbageCollector(
        store, RetentionPolicy(keep_last=None, keep_labeled=False, keep_leaves=False)
    )
    result = gc.run("main")
    remaining = {c.id for c in store.all("main")}
    # The abandoned branch (x, y) is gone; the HEAD lineage survives.
    assert "xxxxxxxx" not in remaining
    assert "yyyyyyyy" not in remaining
    assert {"rrrrrrrr", "aaaaaaaa", "bbbbbbbb", "hhhhhhhh"} <= remaining
    assert set(result.removed) == {"xxxxxxxx", "yyyyyyyy"}


def test_head_and_ancestors_always_kept(tmp_path):
    store = branched_store(tmp_path)
    gc = GarbageCollector(
        store, RetentionPolicy(keep_last=1, keep_labeled=False, keep_leaves=False)
    )
    gc.run("main")
    remaining = {c.id for c in store.all("main")}
    for ancestor in ("rrrrrrrr", "aaaaaaaa", "bbbbbbbb", "hhhhhhhh"):
        assert ancestor in remaining


def test_keep_labeled_protects_abandoned_branch(tmp_path):
    nodes = [
        cp("rrrrrrrr", None, minutes=0),
        cp("hhhhhhhh", "rrrrrrrr", minutes=1),  # HEAD
        cp("xxxxxxxx", "rrrrrrrr", label="important", minutes=2),  # abandoned but labeled
    ]
    store = store_with(tmp_path, nodes, "hhhhhhhh")
    gc = GarbageCollector(store, RetentionPolicy(keep_last=1, keep_labeled=True, keep_leaves=False))
    gc.run("main")
    remaining = {c.id for c in store.all("main")}
    assert "xxxxxxxx" in remaining  # labeled, protected


def test_auto_labels_do_not_protect(tmp_path):
    nodes = [
        cp("rrrrrrrr", None, minutes=0),
        cp("hhhhhhhh", "rrrrrrrr", minutes=1),  # HEAD
        cp("xxxxxxxx", "rrrrrrrr", label="step 7", minutes=2),  # auto label -> prunable
    ]
    store = store_with(tmp_path, nodes, "hhhhhhhh")
    gc = GarbageCollector(store, RetentionPolicy(keep_last=1, keep_labeled=True, keep_leaves=False))
    gc.run("main")
    remaining = {c.id for c in store.all("main")}
    assert "xxxxxxxx" not in remaining  # "step 7" is auto, not protected


def test_keep_leaves_protects_branch_tips(tmp_path):
    store = branched_store(tmp_path)
    gc = GarbageCollector(
        store, RetentionPolicy(keep_last=None, keep_labeled=False, keep_leaves=True)
    )
    gc.run("main")
    remaining = {c.id for c in store.all("main")}
    # The abandoned tip y is a leaf -> protected -> its ancestors x, a, r kept too.
    assert "yyyyyyyy" in remaining
    assert "xxxxxxxx" in remaining


def test_never_orphan_a_kept_descendant(tmp_path):
    store = branched_store(tmp_path)
    gc = GarbageCollector(
        store, RetentionPolicy(keep_last=None, keep_labeled=False, keep_leaves=False)
    )
    gc.run("main")
    remaining = {c.id for c in store.all("main")}
    by_id = {c.id: c for c in store.all("main")}
    for c in remaining:
        parent = by_id[c].parent_id
        if parent is not None:
            assert parent in remaining  # no dangling parent_id


def test_plan_is_non_mutating(tmp_path):
    store = branched_store(tmp_path)
    before = {c.id for c in store.all("main")}
    gc = GarbageCollector(
        store, RetentionPolicy(keep_last=None, keep_labeled=False, keep_leaves=False)
    )
    plan = gc.plan("main")
    after = {c.id for c in store.all("main")}
    assert before == after  # plan never removes
    assert isinstance(plan, GCResult)
    assert plan.removed  # but it reports what *would* be removed (x, y)


def test_dry_run_parity_with_plan(tmp_path):
    store = branched_store(tmp_path)
    gc = GarbageCollector(
        store, RetentionPolicy(keep_last=None, keep_labeled=False, keep_leaves=False)
    )
    plan = gc.plan("main")
    dry = gc.run("main", dry_run=True)
    assert set(plan.removed) == set(dry.removed)
    # untouched
    assert len(store.all("main")) == 6


def test_orphaned_snapshots_reported(tmp_path):
    store = branched_store(tmp_path)
    gc = GarbageCollector(
        store, RetentionPolicy(keep_last=None, keep_labeled=False, keep_leaves=False)
    )
    result = gc.run("main")
    # x and y removed; their snapshot ids are reported as orphaned.
    assert set(result.orphaned_snapshots) == {"snap_xxxxxxxx", "snap_yyyyyyyy"}


def test_keep_within_protects_recent_abandoned(tmp_path):
    now = datetime(2026, 6, 15, 12, 0, 0, tzinfo=timezone.utc)

    def at(dt):
        return iso(dt)

    nodes = [
        Checkpoint(
            "rrrrrrrr", "snap_r", None, "", "code-interpreter", at(now - timedelta(days=30))
        ),
        Checkpoint(
            "hhhhhhhh", "snap_h", "rrrrrrrr", "", "code-interpreter", at(now - timedelta(minutes=1))
        ),
        Checkpoint(
            "xxxxxxxx", "snap_x", "rrrrrrrr", "", "code-interpreter", at(now - timedelta(minutes=5))
        ),
    ]
    store = store_with(tmp_path, nodes, "hhhhhhhh")
    gc = GarbageCollector(
        store,
        RetentionPolicy(
            keep_last=None, keep_within=timedelta(hours=1), keep_labeled=False, keep_leaves=False
        ),
    )
    plan = gc.plan("main")
    # x is abandoned but within the time window -> kept.
    assert "xxxxxxxx" not in plan.removed


def test_protect_explicit_ids(tmp_path):
    store = branched_store(tmp_path)
    gc = GarbageCollector(
        store,
        RetentionPolicy(
            keep_last=None, keep_labeled=False, keep_leaves=False, protect=frozenset({"yyyyyyyy"})
        ),
    )
    gc.run("main")
    remaining = {c.id for c in store.all("main")}
    # y explicitly protected -> y and its ancestor x survive.
    assert "yyyyyyyy" in remaining
    assert "xxxxxxxx" in remaining


def test_run_actually_removes(tmp_path):
    store = branched_store(tmp_path)
    gc = GarbageCollector(
        store, RetentionPolicy(keep_last=None, keep_labeled=False, keep_leaves=False)
    )
    result = gc.run("main", dry_run=False)
    remaining = {c.id for c in store.all("main")}
    assert remaining.isdisjoint(set(result.removed))
    assert len(remaining) == result.kept


def test_empty_timeline_no_op(tmp_path):
    store = JSONStore(tmp_path / "store.json")
    gc = GarbageCollector(store)
    result = gc.run("main")
    assert result.removed == []
    assert result.kept == 0
