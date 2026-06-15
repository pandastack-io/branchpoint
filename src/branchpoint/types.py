"""Shared type aliases, enums, and TypedDicts used across branchpoint.

Kept dependency-free (stdlib ``typing`` only) so every other module can import
from here without creating import cycles.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

if sys.version_info >= (3, 11):
    from typing import Literal, NotRequired, TypedDict
else:  # pragma: no cover - exercised only on 3.10
    from typing import Literal

    from typing_extensions import NotRequired, TypedDict

__all__ = [
    "ChangeKind",
    "ProcessKind",
    "SnapshotOn",
    "OnError",
    "CheckpointRef",
    "Metadata",
    "PathSpec",
    "DEFAULT_DIFF_PATHS",
    "FORK_TREE_MAX",
    "CheckpointDict",
    "TimelineDict",
    "StoreDict",
]

# --- enums / literals -------------------------------------------------------

#: How a file changed between two checkpoints.
ChangeKind = Literal["added", "removed", "modified"]

#: How a process changed between two checkpoints.
ProcessKind = Literal["started", "stopped"]

#: When the LangGraph adapter should snapshot the VM.
SnapshotOn = Literal["every", "loop"]

#: Behaviour of the ``@autocheckpoint`` decorator when the wrapped step raises.
OnError = Literal["checkpoint", "skip", "raise"]


# --- aliases ----------------------------------------------------------------

#: Anything that can identify a checkpoint: a ``Checkpoint`` instance (passed
#: through), a full id, or a unique id prefix / symbolic ref.
#:
#: Declared as :class:`object` here to avoid importing ``Checkpoint`` (which
#: would create an import cycle); callers narrow it with ``isinstance``.
CheckpointRef = str | object

#: User-supplied free-form metadata. PandaStack metadata values are strings,
#: so we keep checkpoint/branch metadata string-valued for round-trip fidelity.
Metadata = dict[str, str]

#: A sequence of absolute guest paths to scan during a filesystem diff.
PathSpec = Sequence[str]

#: Default filesystem roots probed by :meth:`Timeline.diff`.
DEFAULT_DIFF_PATHS: tuple[str, ...] = ("/root", "/home", "/app", "/tmp")

#: PandaStack ``fork_tree`` hard cap. branchpoint fans out in batches of this
#: size; it never passes a larger ``count`` to the SDK.
FORK_TREE_MAX: int = 16


# --- serialization shapes ---------------------------------------------------


class CheckpointDict(TypedDict):
    """Serialized form of a :class:`~branchpoint.checkpoint.Checkpoint`."""

    id: str
    snapshot_id: str
    parent_id: str | None
    label: str
    template: str
    created_at: str
    step: NotRequired[int | None]
    metadata: NotRequired[Metadata]
    source_sandbox_id: NotRequired[str | None]


class TimelineDict(TypedDict):
    """Serialized form of a single timeline namespace inside the store."""

    head: str | None
    checkpoints: dict[str, CheckpointDict]


class StoreDict(TypedDict):
    """Top-level on-disk schema for :class:`~branchpoint.store.JSONStore`."""

    schema: int
    timelines: dict[str, TimelineDict]
