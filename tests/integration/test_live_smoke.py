"""Opt-in live smoke test against a real PandaStack account.

This test is marked ``live`` and is SKIPPED unless ``BRANCHPOINT_LIVE=1`` is set
(see ``tests/conftest.py``). It NEVER runs in CI. To run it locally:

    export PANDASTACK_API_KEY=pds_...
    export BRANCHPOINT_LIVE=1
    pytest -m live tests/integration

It exercises the full create -> checkpoint -> mutate -> rewind loop against a
real microVM and asserts the rewound machine reflects the checkpointed state.
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.live


@pytest.fixture
def require_live():
    if os.environ.get("BRANCHPOINT_LIVE") != "1":
        pytest.skip("set BRANCHPOINT_LIVE=1 to run live tests")
    if not os.environ.get("PANDASTACK_API_KEY"):
        pytest.skip("PANDASTACK_API_KEY required for live tests")


def test_create_checkpoint_rewind_roundtrip(require_live):
    from branchpoint.timeline import Timeline

    tl = Timeline.create(template="code-interpreter", name="live-smoke")
    try:
        # Write a file, checkpoint, then delete it and rewind.
        tl.sandbox.filesystem.write("/root/marker.txt", "before")
        cp = tl.checkpoint("before delete")

        tl.sandbox.exec("rm -f /root/marker.txt")
        assert tl.sandbox.filesystem.exists("/root/marker.txt") is False

        restored = tl.rewind(cp, kill_current=True)
        # The rewound machine has the file back.
        assert restored.filesystem.exists("/root/marker.txt") is True
        assert restored.filesystem.read("/root/marker.txt").decode() == "before"
    finally:
        tl.close(kill=True)


def test_branch_diverges_live(require_live):
    from branchpoint.timeline import Timeline

    tl = Timeline.create(template="code-interpreter", name="live-branch")
    try:
        tl.sandbox.filesystem.write("/root/base.txt", "shared")
        cp = tl.checkpoint("base")
        forks = tl.branch(cp, n=2)
        assert len(forks) == 2
        # Each fork sees the shared file (CoW from the live VM).
        for fork in forks:
            assert fork.filesystem.exists("/root/base.txt") is True
        for fork in forks:
            fork.kill()
    finally:
        tl.close(kill=True)
