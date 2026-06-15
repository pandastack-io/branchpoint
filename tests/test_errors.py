"""Tests for the error hierarchy + SDK error translation at the seam."""

from __future__ import annotations

import builtins

import pytest

from branchpoint.errors import (
    BranchpointError,
    CheckpointNotFound,
    SandboxLost,
    SDKError,
    StoreError,
)
from branchpoint.timeline import Timeline
from tests.fakes import make_failure


def test_error_hierarchy():
    for exc in (CheckpointNotFound, SandboxLost, SDKError, StoreError):
        assert issubclass(exc, BranchpointError)
    assert issubclass(BranchpointError, Exception)


@pytest.fixture
def tl(fake_sandbox, json_store, fake_module):
    return Timeline(fake_sandbox, store=json_store, name="main")


def test_not_found_translates_to_sandbox_lost(tl, fake_sandbox):
    tl.checkpoint("a")
    fake_sandbox.fail_next("snapshot", make_failure("not_found", "gone"))
    with pytest.raises(SandboxLost) as ei:
        tl.checkpoint("b")
    # cause chain preserved
    assert ei.value.__cause__ is not None
    assert "gone" in str(ei.value.__cause__)


def test_generic_pandastack_error_translates_to_sdkerror(tl, fake_sandbox):
    tl.checkpoint("a")
    fake_sandbox.fail_next("snapshot", make_failure("server", "500 boom"))
    with pytest.raises(SDKError) as ei:
        tl.checkpoint("b")
    assert ei.value.__cause__ is not None


def test_auth_error_translates_to_sdkerror(tl, fake_sandbox):
    tl.checkpoint("a")
    fake_sandbox.fail_next("snapshot", make_failure("auth", "bad key"))
    with pytest.raises(SDKError):
        tl.checkpoint("b")


def test_rewind_create_failure_translates(tl, fake_module):
    a = tl.checkpoint("a")
    fake_module.Sandbox.fail_create_next(make_failure("server", "restore failed"))
    with pytest.raises((SDKError, BranchpointError)):
        tl.rewind(a)


def test_branch_fork_failure_translates(tl, fake_sandbox):
    tl.checkpoint("a")
    fake_sandbox.fail_next("fork_tree", make_failure("server", "fork failed"))
    fake_sandbox.fail_next("fork", make_failure("server", "fork failed"))
    with pytest.raises(BranchpointError):
        tl.branch(n=1)


def test_missing_pandastack_install_hint(monkeypatch):
    """sdk() must raise SDKError with an install hint if pandastack is absent."""
    import branchpoint._pandastack as seam

    # Force the lazy import to fail.
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pandastack" or name.startswith("pandastack."):
            raise ImportError("No module named 'pandastack'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    # Clear any cached module reference.
    if hasattr(seam, "_SDK"):
        monkeypatch.setattr(seam, "_SDK", None, raising=False)

    with pytest.raises(SDKError) as ei:
        seam.sdk()
    assert "pip install" in str(ei.value).lower() or "pandastack" in str(ei.value).lower()


def test_checkpoint_not_found_from_bad_ref(tl):
    tl.checkpoint("a")
    with pytest.raises(CheckpointNotFound):
        tl.get("nonexistent")
