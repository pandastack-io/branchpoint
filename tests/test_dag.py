"""Tests for the CheckpointDAG (pure — no SDK)."""

from __future__ import annotations

import pytest

from branchpoint._ids import checkpoint_id
from branchpoint.checkpoint import Checkpoint
from branchpoint.dag import CheckpointDAG
from branchpoint.errors import CheckpointNotFound


def cp(id_: str, parent: str | None, label: str = "", step: int | None = None) -> Checkpoint:
    return Checkpoint(
        id=id_,
        snapshot_id=f"snap_{id_}",
        parent_id=parent,
        label=label,
        template="code-interpreter",
        created_at="2026-06-15T10:00:00Z",
        step=step,
    )


def linear_dag() -> CheckpointDAG:
    # a -> b -> c
    nodes = [
        cp("aaaaaaaa", None, "root"),
        cp("bbbbbbbb", "aaaaaaaa", "mid"),
        cp("cccccccc", "bbbbbbbb", "head"),
    ]
    return CheckpointDAG(nodes, head="cccccccc")


def test_edges_derived_from_parent_id():
    dag = linear_dag()
    assert dag.parent("cccccccc").id == "bbbbbbbb"
    assert dag.parent("aaaaaaaa") is None
    assert [c.id for c in dag.children("aaaaaaaa")] == ["bbbbbbbb"]


def test_branch_is_two_children_of_one_node():
    nodes = [
        cp("aaaaaaaa", None),
        cp("bbbbbbbb", "aaaaaaaa"),  # branch 1
        cp("cccccccc", "aaaaaaaa"),  # branch 2
    ]
    dag = CheckpointDAG(nodes, head="bbbbbbbb")
    children = {c.id for c in dag.children("aaaaaaaa")}
    assert children == {"bbbbbbbb", "cccccccc"}
    assert {leaf.id for leaf in dag.leaves()} == {"bbbbbbbb", "cccccccc"}


def test_roots_and_leaves():
    dag = linear_dag()
    assert [r.id for r in dag.roots()] == ["aaaaaaaa"]
    assert [leaf.id for leaf in dag.leaves()] == ["cccccccc"]


def test_ancestry_head_first_to_root():
    dag = linear_dag()
    chain = [c.id for c in dag.ancestry("cccccccc")]
    assert chain == ["cccccccc", "bbbbbbbb", "aaaaaaaa"]


def test_walk_is_newest_first():
    dag = linear_dag()
    walked = [c.id for c in dag.walk()]
    # newest (head/leaf) first, root last
    assert walked[0] == "cccccccc"
    assert walked[-1] == "aaaaaaaa"


def test_walk_from_id_limits_to_ancestry():
    dag = linear_dag()
    walked = [c.id for c in dag.walk(from_id="bbbbbbbb")]
    assert "cccccccc" not in walked
    assert set(walked) == {"bbbbbbbb", "aaaaaaaa"}


def test_get_by_exact_id():
    dag = linear_dag()
    assert dag.get("bbbbbbbb").id == "bbbbbbbb"


def test_get_by_unique_prefix():
    dag = linear_dag()
    assert dag.get("ccc").id == "cccccccc"


def test_get_ambiguous_prefix_raises():
    nodes = [cp("ab111111", None), cp("ab222222", "ab111111")]
    dag = CheckpointDAG(nodes, head="ab222222")
    with pytest.raises(CheckpointNotFound):
        dag.get("ab")


def test_get_missing_raises():
    dag = linear_dag()
    with pytest.raises(CheckpointNotFound):
        dag.get("zzzzzzzz")


def test_contains_and_len():
    dag = linear_dag()
    assert "bbbbbbbb" in dag
    assert "nope" not in dag
    assert len(dag) == 3


def test_head_property():
    dag = linear_dag()
    assert dag.head.id == "cccccccc"
    dag.set_head(None)
    assert dag.head is None


def test_add_relengthens_on_id_collision():
    # Two distinct checkpoints whose short id collides; add() must relengthen.
    n1 = cp("dddddddd", None, "first")
    dag = CheckpointDAG([n1], head="dddddddd")
    # Forge a second node with the SAME 8-char id but different content.
    n2 = Checkpoint(
        id="dddddddd",
        snapshot_id="snap_different",
        parent_id="dddddddd",
        label="second",
        template="code-interpreter",
        created_at="2026-06-15T11:00:00Z",
    )
    stored = dag.add(n2)
    assert stored.id != "dddddddd"
    assert len(stored.id) >= 12
    assert "dddddddd" in dag
    assert stored.id in dag


def test_add_idempotent_for_identical_node():
    n1 = cp("eeeeeeee", None)
    dag = CheckpointDAG([n1], head="eeeeeeee")
    again = dag.add(cp("eeeeeeee", None))
    assert again.id == "eeeeeeee"
    assert len(dag) == 1


def test_render_log_marks_head_and_lists_lines():
    cid_a = checkpoint_id(snapshot_id="s1", parent_id=None, label="root", created_at="t1")
    cid_b = checkpoint_id(snapshot_id="s2", parent_id=cid_a, label="before rm -rf", created_at="t2")
    nodes = [
        Checkpoint(cid_a, "s1", None, "root", "code-interpreter", "2026-06-15T10:00:00Z"),
        Checkpoint(
            cid_b, "s2", cid_a, "before rm -rf", "code-interpreter", "2026-06-15T10:22:01Z", step=40
        ),
    ]
    dag = CheckpointDAG(nodes, head=cid_b)
    out = dag.render_log()
    assert cid_b[:8] in out or cid_b in out
    assert "HEAD" in out
    assert "before rm -rf" in out
    # newest first
    assert out.index("before rm -rf") < out.index("root")


def test_render_log_respects_max_count():
    nodes = [cp(f"{i:08x}", None if i == 0 else f"{i - 1:08x}", f"step {i}") for i in range(5)]
    dag = CheckpointDAG(nodes, head=f"{4:08x}")
    out = dag.render_log(max_count=2)
    # only the 2 most recent along head lineage
    assert "step 4" in out
    assert "step 3" in out
    assert "step 0" not in out


def test_iter_equals_walk():
    dag = linear_dag()
    assert [c.id for c in dag] == [c.id for c in dag.walk()]
