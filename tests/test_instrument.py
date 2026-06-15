"""Tests for the @autocheckpoint decorator and checkpoint_each ctx manager."""

from __future__ import annotations

import pytest

from branchpoint.instrument import autocheckpoint, checkpoint_each
from branchpoint.timeline import Timeline


@pytest.fixture
def tl(fake_sandbox, json_store, fake_module):
    return Timeline(fake_sandbox, store=json_store, name="main")


def test_decorator_checkpoints_after_each_call(tl, fake_sandbox):
    @autocheckpoint(tl)
    def step(x):
        return x * 2

    assert step(1) == 2
    assert step(2) == 4
    assert fake_sandbox.snapshot_calls == 2


def test_decorator_records_monotonic_step(tl):
    @autocheckpoint(tl)
    def step():
        return None

    step()
    step()
    step()
    dag = tl.log()
    steps = sorted(cp.step for cp in dag if cp.step is not None)
    assert steps == [0, 1, 2]


def test_decorator_every_n_cadence(tl, fake_sandbox):
    @autocheckpoint(tl, every=2)
    def step():
        return None

    for _ in range(4):
        step()
    # checkpoint on calls 2 and 4 -> 2 snapshots
    assert fake_sandbox.snapshot_calls == 2


def test_decorator_label_callable(tl):
    @autocheckpoint(tl, label=lambda task: f"task-{task}")
    def step(task):
        return task

    step("alpha")
    labels = [cp.label for cp in tl.log()]
    assert "task-alpha" in labels


def test_decorator_label_string(tl):
    @autocheckpoint(tl, label="fixed-label")
    def step():
        return None

    step()
    assert any(cp.label == "fixed-label" for cp in tl.log())


def test_decorator_on_error_checkpoint_then_reraise(tl, fake_sandbox):
    @autocheckpoint(tl, on_error="checkpoint")
    def step():
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        step()
    # snapshotted the pre-explosion state despite the raise
    assert fake_sandbox.snapshot_calls == 1


def test_decorator_on_error_skip_no_checkpoint(tl, fake_sandbox):
    @autocheckpoint(tl, on_error="skip")
    def step():
        raise ValueError("boom")

    with pytest.raises(ValueError):
        step()
    assert fake_sandbox.snapshot_calls == 0


def test_decorator_on_error_raise_no_checkpoint(tl, fake_sandbox):
    @autocheckpoint(tl, on_error="raise")
    def step():
        raise RuntimeError("nope")

    with pytest.raises(RuntimeError):
        step()
    assert fake_sandbox.snapshot_calls == 0


def test_decorator_preserves_return_value(tl):
    @autocheckpoint(tl)
    def step(a, b):
        return a + b

    assert step(3, 4) == 7


def test_checkpoint_each_recorder(tl, fake_sandbox):
    with checkpoint_each(tl) as rec:
        for i in range(3):
            cp = rec.checkpoint(label=f"task {i}")
            assert cp.step == i
    assert fake_sandbox.snapshot_calls == 3


def test_checkpoint_each_step_property(tl):
    with checkpoint_each(tl) as rec:
        assert rec.step == 0
        rec.checkpoint(label="one")
        assert rec.step == 1
        rec.checkpoint(label="two")
        assert rec.step == 2


def test_checkpoint_each_metadata_passthrough(tl):
    with checkpoint_each(tl) as rec:
        cp = rec.checkpoint(label="m", metadata={"k": "v"})
    assert cp.metadata["k"] == "v"
