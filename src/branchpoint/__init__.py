"""branchpoint -- git for your agent's entire OS.

Checkpoint / rewind / branch / diff an AI agent's **running** state (memory +
disk + kernel), not just its conversation. Built on PandaStack.

The headline object is :class:`Timeline`: a git-like version-control layer over
a *running* PandaStack sandbox. ``checkpoint()`` snapshots the live VM (durable),
``rewind()`` restores a new live sandbox to a past point, ``branch()`` forks live
divergent copies, ``log()`` shows the checkpoint DAG, and ``diff()`` reports
filesystem + process divergence between two checkpoints.

Example::

    from branchpoint import Timeline

    tl = Timeline.create(template="code-interpreter")
    tl.checkpoint("before danger")
    tl.sandbox.exec("rm -rf /app/data")
    sandbox = tl.rewind()  # back to "before danger", live, in-RAM state intact

The LangGraph adapter is intentionally **not** exported here; it lives at
``branchpoint.integrations.langgraph`` and imports ``langgraph`` lazily so the
base package never hard-depends on it.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .checkpoint import Checkpoint
from .dag import CheckpointDAG
from .diff import (
    Diff,
    FileChange,
    FilesystemDiff,
    ProcessChange,
    ProcessDiff,
)
from .errors import (
    BranchError,
    BranchpointError,
    CheckpointNotFound,
    RewindError,
    SandboxLost,
    SDKError,
    StoreError,
)
from .gc import GarbageCollector, GCResult, RetentionPolicy
from .instrument import autocheckpoint, checkpoint_each
from .store import CheckpointStore, JSONStore
from .timeline import Timeline

__all__ = [
    "__version__",
    # headline
    "Timeline",
    # value types
    "Checkpoint",
    "CheckpointDAG",
    "Diff",
    "FilesystemDiff",
    "ProcessDiff",
    "FileChange",
    "ProcessChange",
    # store
    "CheckpointStore",
    "JSONStore",
    # instrumentation
    "autocheckpoint",
    "checkpoint_each",
    # gc
    "RetentionPolicy",
    "GarbageCollector",
    "GCResult",
    # errors
    "BranchpointError",
    "CheckpointNotFound",
    "StoreError",
    "SandboxLost",
    "RewindError",
    "BranchError",
    "SDKError",
]
