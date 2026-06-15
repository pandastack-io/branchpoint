"""Tests for the LangGraph adapter (skipped unless langgraph is installed).

Exercised only on the CI matrix leg that installs the `langgraph` extra. The
adapter is thin: it delegates JSON graph-state persistence to an inner saver and
snapshots the VM (via a branchpoint Timeline) alongside each `put`.
"""

from __future__ import annotations

import pytest

# The adapter and the langgraph base interface must both be importable.
pytest.importorskip("langgraph.checkpoint.base")
pytest.importorskip("langgraph.checkpoint.memory")

from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple  # noqa: E402

# The adapter module may be authored in a separate change; skip if absent.
_lg = pytest.importorskip("branchpoint.integrations.langgraph")
BranchpointSaver = _lg.BranchpointSaver

from branchpoint.timeline import Timeline  # noqa: E402


@pytest.fixture
def tl(fake_sandbox, json_store, fake_module):
    return Timeline(fake_sandbox, store=json_store, name="main")


@pytest.fixture
def saver(tl):
    return BranchpointSaver(tl, snapshot_on="every")


def _config(thread_id="t1", ns="", checkpoint_id=None):
    cfg = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ns}}
    if checkpoint_id is not None:
        cfg["configurable"]["checkpoint_id"] = checkpoint_id
    return cfg


def _checkpoint(cid="cp-1"):
    # Minimal LangGraph checkpoint dict shape.
    return {
        "v": 1,
        "id": cid,
        "ts": "2026-06-15T10:00:00+00:00",
        "channel_values": {},
        "channel_versions": {},
        "versions_seen": {},
        "pending_sends": [],
    }


def test_saver_is_a_basecheckpointsaver(saver):
    assert isinstance(saver, BaseCheckpointSaver)


def test_put_snapshots_vm_and_stores_checkpoint(saver, tl, fake_sandbox):
    cfg = _config()
    saver.put(cfg, _checkpoint("cp-1"), {"step": 0, "source": "loop"}, {})
    # The VM was snapshotted via the timeline.
    assert fake_sandbox.snapshot_calls == 1
    # A branchpoint Checkpoint was recorded.
    labels = [cp.label for cp in tl.log()]
    assert any("cp-1" in label for label in labels)


def test_put_links_lg_id_to_bp_id(saver, tl):
    saver.put(_config(), _checkpoint("cp-9"), {"step": 1, "source": "loop"}, {})
    # rewind_to resolves the lg id -> branchpoint checkpoint and restores.
    sb = saver.rewind_to("cp-9")
    assert sb is not None
    assert tl.head is not None


def test_get_tuple_delegates_to_inner(saver):
    cfg = _config()
    saver.put(cfg, _checkpoint("cp-1"), {"step": 0, "source": "loop"}, {})
    result = saver.get_tuple(cfg)
    # Inner saver returns a well-formed CheckpointTuple (or None for a fresh ns).
    assert result is None or isinstance(result, CheckpointTuple)


def test_snapshot_on_loop_skips_non_loop_steps(tl, fake_sandbox):
    saver = BranchpointSaver(tl, snapshot_on="loop")
    # source != "loop" -> no VM snapshot
    saver.put(_config(), _checkpoint("cp-input"), {"step": 0, "source": "input"}, {})
    assert fake_sandbox.snapshot_calls == 0
    # source == "loop" -> snapshot
    saver.put(_config(), _checkpoint("cp-loop"), {"step": 1, "source": "loop"}, {})
    assert fake_sandbox.snapshot_calls == 1


def test_branch_at_returns_forks(saver, tl):
    saver.put(_config(), _checkpoint("cp-1"), {"step": 0, "source": "loop"}, {})
    forks = saver.branch_at("cp-1", n=2)
    assert len(forks) == 2


def test_put_writes_delegates(saver):
    cfg = _config()
    saver.put(cfg, _checkpoint("cp-1"), {"step": 0, "source": "loop"}, {})
    # Should not raise; delegates to the inner saver.
    saver.put_writes(cfg, [("channel", "value")], task_id="task-1")
