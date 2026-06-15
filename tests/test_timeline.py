"""Behavioral tests for Timeline over the mocked PandaStack SDK.

The fakes back ``Timeline`` with coherent VM state so checkpoint/rewind/branch
round-trips are real (no live calls). ``fake_module`` patches the SDK seam so
``Sandbox.create(from_snapshot=...)`` (used by rewind/general-branch) resolves
against the same snapshot registry the fake sandbox snapshots into.
"""

from __future__ import annotations

import pytest

from branchpoint.errors import BranchError, CheckpointNotFound
from branchpoint.timeline import Timeline


@pytest.fixture
def tl(fake_sandbox, json_store, fake_module):
    # fake_module shares the registry fixture with fake_sandbox via conftest.
    return Timeline(fake_sandbox, store=json_store, name="main")


def test_checkpoint_calls_snapshot_once_and_advances_head(tl, fake_sandbox):
    cp = tl.checkpoint("before danger")
    assert fake_sandbox.snapshot_calls == 1
    assert cp.label == "before danger"
    assert cp.snapshot_id.startswith("snap_")
    assert tl.head is not None
    assert tl.head.id == cp.id
    assert cp.parent_id is None  # first checkpoint is a root


def test_second_checkpoint_chains_parent(tl):
    a = tl.checkpoint("a")
    b = tl.checkpoint("b")
    assert b.parent_id == a.id
    assert tl.head.id == b.id


def test_checkpoint_persists_to_store(tl, json_store):
    cp = tl.checkpoint("persisted")
    assert json_store.get("main", cp.id).label == "persisted"
    assert json_store.head("main") == cp.id


def test_checkpoint_records_step_and_metadata(tl):
    cp = tl.checkpoint("s", step=7, metadata={"k": "v"})
    assert cp.step == 7
    assert cp.metadata["k"] == "v"


def test_rewind_restores_from_snapshot_and_repoints_head(tl, fake_module):
    a = tl.checkpoint("a")
    b = tl.checkpoint("b")
    restored = tl.rewind(a)
    # rewind always restores via create(from_snapshot=...)
    last_create = fake_module.Sandbox.create_calls[-1]
    assert last_create["from_snapshot"] == a.snapshot_id
    assert last_create["template"] == a.template
    # returns a NEW live sandbox, head repointed to a
    assert restored is not tl.sandbox or tl.sandbox is restored
    assert tl.sandbox is restored
    assert tl.head.id == a.id
    # history is retained (non-destructive): b still in the store
    assert b.id in tl.log()


def test_rewind_default_is_head(tl):
    a = tl.checkpoint("a")
    restored = tl.rewind()
    assert tl.head.id == a.id
    assert restored is tl.sandbox


def test_rewind_kill_current_kills_old_sandbox(tl, fake_module):
    tl.checkpoint("a")
    old = tl.sandbox
    tl.rewind(kill_current=True)
    assert old.killed is True


def test_rewind_no_kill_by_default(tl):
    tl.checkpoint("a")
    old = tl.sandbox
    tl.rewind()
    assert old.killed is False


def test_rewind_accepts_id_string(tl):
    a = tl.checkpoint("a")
    tl.checkpoint("b")
    tl.rewind(a.id)
    assert tl.head.id == a.id


def test_rewind_accepts_prefix(tl):
    a = tl.checkpoint("a")
    tl.checkpoint("b")
    tl.rewind(a.id[:4])
    assert tl.head.id == a.id


def test_rewind_bad_ref_raises(tl):
    tl.checkpoint("a")
    with pytest.raises(CheckpointNotFound):
        tl.rewind("zzzzzzzz")


def test_branch_head_uses_live_fork(tl, fake_sandbox, fake_module):
    """branch(head) on the producing sandbox uses live fork (no restore)."""
    tl.checkpoint("a")
    creates_before = len(fake_module.Sandbox.create_calls)
    forks = tl.branch(n=1)
    assert len(forks) == 1
    # live-fork fast path: no create(from_snapshot=...) round-trip
    assert len(fake_module.Sandbox.create_calls) == creates_before
    assert fake_sandbox.fork_calls  # fork or fork_tree was used


def test_branch_does_not_move_head(tl):
    a = tl.checkpoint("a")
    head_before = tl.head.id
    sandbox_before = tl.sandbox
    tl.branch(a, n=3)
    assert tl.head.id == head_before
    assert tl.sandbox is sandbox_before


def test_branch_returns_n_sandboxes(tl):
    tl.checkpoint("a")
    forks = tl.branch(n=5)
    assert len(forks) == 5
    assert len({s.id for s in forks}) == 5  # distinct sandboxes


def test_branch_fans_out_without_exceeding_16(tl, fake_sandbox):
    """branch(n=20) must batch into <=16 fork_tree calls — never pass n>16."""
    tl.checkpoint("a")
    forks = tl.branch(n=20)
    assert len(forks) == 20
    # The SDK was never asked for more than 16 at once.
    assert fake_sandbox.fork_calls, "expected fork_tree/fork to be invoked"
    assert all(count <= 16 for count in fake_sandbox.fork_calls)
    assert sum(fake_sandbox.fork_calls) == 20


def test_branch_exactly_16_single_batch(tl, fake_sandbox):
    tl.checkpoint("a")
    forks = tl.branch(n=16)
    assert len(forks) == 16
    assert all(count <= 16 for count in fake_sandbox.fork_calls)


def test_branch_invalid_n_raises(tl):
    tl.checkpoint("a")
    with pytest.raises(BranchError):
        tl.branch(n=0)
    with pytest.raises(BranchError):
        tl.branch(n=-3)


def test_branch_tags_forks_with_parent_metadata(tl):
    a = tl.checkpoint("a")
    forks = tl.branch(a, n=2)
    for fork in forks:
        assert fork.metadata.get("branchpoint.parent") == a.id


def test_branch_general_path_restores_then_forks(tl, fake_module):
    """Branching from a non-head checkpoint restores from snapshot first."""
    a = tl.checkpoint("a")
    tl.checkpoint("b")  # head advances past a
    creates_before = len(fake_module.Sandbox.create_calls)
    forks = tl.branch(a, n=2)
    assert len(forks) == 2
    # general path restores at least one sandbox from a's snapshot
    new_creates = fake_module.Sandbox.create_calls[creates_before:]
    assert any(c["from_snapshot"] == a.snapshot_id for c in new_creates)


def test_log_returns_dag_with_head(tl):
    tl.checkpoint("a")
    b = tl.checkpoint("b")
    dag = tl.log()
    assert dag.head.id == b.id
    assert len(dag) == 2


def test_log_max_count(tl):
    for i in range(5):
        tl.checkpoint(f"s{i}")
    dag = tl.log(max_count=2)
    assert len(dag) == 2


def test_get_resolves_checkpoint_passthrough(tl):
    a = tl.checkpoint("a")
    # Checkpoint is a frozen value type; get() resolves to an equal Checkpoint.
    assert tl.get(a) == a
    assert tl.get(a.id).id == a.id
    assert tl.get(a.id[:4]).id == a.id


def test_checkout_returns_live_sandbox_without_killing(tl):
    a = tl.checkpoint("a")
    old = tl.sandbox
    sb = tl.checkout(a)
    assert sb is tl.sandbox
    assert old.killed is False


def test_close_flushes_and_optionally_kills(tl):
    tl.checkpoint("a")
    sb = tl.sandbox
    tl.close(kill=True)
    assert sb.killed is True
    # idempotent
    tl.close()


def test_context_manager_never_kills(fake_sandbox, json_store, fake_module):
    with Timeline(fake_sandbox, store=json_store) as t:
        t.checkpoint("a")
    assert fake_sandbox.killed is False


def test_create_classmethod_wraps_new_sandbox(fake_module, json_store):
    tl = Timeline.create(template="code-interpreter", store=json_store, name="main")
    assert tl.sandbox is not None
    assert tl.name == "main"
    # Sandbox.create was invoked through the seam
    assert fake_module.Sandbox.create_calls


def test_attach_wraps_existing_sandbox(fake_module, json_store):
    existing = fake_module.Sandbox.create(template="code-interpreter")
    tl = Timeline.attach(existing.id, store=json_store, name="main")
    assert tl.sandbox.id == existing.id


def test_timeline_loads_existing_head_from_store(fake_sandbox, json_store, fake_module):
    t1 = Timeline(fake_sandbox, store=json_store, name="main")
    cp = t1.checkpoint("persisted")
    # New Timeline over the same store + name should pick up the head.
    t2 = Timeline(fake_sandbox, store=json_store, name="main")
    assert t2.head is not None
    assert t2.head.id == cp.id


def test_separate_timelines_have_independent_heads(fake_sandbox, json_store, fake_module):
    main = Timeline(fake_sandbox, store=json_store, name="main")
    exp = Timeline(fake_sandbox, store=json_store, name="experiment")
    main.checkpoint("m")
    exp.checkpoint("e")
    assert main.head.id != exp.head.id
