"""branchpoint exception hierarchy.

Every error branchpoint raises derives from :class:`BranchpointError`, so callers
can catch the whole family with a single ``except BranchpointError``.

The translation policy is deliberate and load-bearing: only :mod:`branchpoint._pandastack`
imports ``pandastack.exceptions`` and converts SDK errors into this hierarchy
(``NotFoundError`` -> :class:`SandboxLost`, every other ``PandastackError`` ->
:class:`SDKError`). The rest of the codebase never touches the SDK exception
module, which keeps mocking clean and lets users catch one exception family.
"""

from __future__ import annotations

__all__ = [
    "BranchpointError",
    "CheckpointNotFound",
    "StoreError",
    "SandboxLost",
    "RewindError",
    "BranchError",
    "SDKError",
]


class BranchpointError(Exception):
    """Base class for every error raised by branchpoint.

    Catch this to handle any branchpoint failure uniformly.
    """


class CheckpointNotFound(BranchpointError):
    """A checkpoint reference could not be resolved.

    Raised when an id, unique prefix, or symbolic ref (``HEAD``, ``HEAD~k``)
    does not match a known checkpoint, or when a prefix is ambiguous.
    """


class StoreError(BranchpointError):
    """The checkpoint store is corrupt or rejected an operation.

    Raised for unreadable/invalid store files, lock-acquisition failures,
    conflicting :meth:`~branchpoint.store.CheckpointStore.add` of an id whose
    payload differs from what is already stored, and attempts to remove a
    checkpoint that still has children.
    """


class SandboxLost(BranchpointError):
    """The underlying PandaStack sandbox is gone.

    Wraps the SDK's ``NotFoundError``. Typically means the sandbox was killed,
    reaped for idleness, or never existed. The chained ``__cause__`` holds the
    original SDK exception.
    """


class RewindError(BranchpointError):
    """Restoring a live sandbox from a checkpoint failed."""


class BranchError(BranchpointError):
    """Forking diverging branches from a checkpoint failed.

    Raised for an invalid fan-out count (``n < 1``) or when the SDK fork
    operation fails.
    """


class SDKError(BranchpointError):
    """A PandaStack SDK call failed for a reason branchpoint does not specialise.

    Wraps any ``pandastack.exceptions.PandastackError`` that is not a
    ``NotFoundError``. The chained ``__cause__`` holds the original SDK
    exception. Also raised (with an install hint) when the ``pandastack``
    package is not importable.
    """
