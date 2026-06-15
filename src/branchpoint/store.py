"""Durable, content-addressed checkpoint persistence.

The store is intentionally a *dumb, durable* map from checkpoint id to node,
namespaced by timeline, with a per-timeline HEAD pointer. All graph logic
(edges, branches, walks) lives in :mod:`branchpoint.dag`, which projects a
:class:`~branchpoint.dag.CheckpointDAG` from what the store returns. This keeps
the store a single-responsibility key->node map.

The default :class:`JSONStore` writes one JSON file per machine, atomically
(write temp -> ``os.replace``) and guarded by a cross-process lock so the CLI
and a library process can share it safely.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import (
    Protocol,
    runtime_checkable,
)

from .checkpoint import Checkpoint
from .errors import CheckpointNotFound, StoreError
from .types import StoreDict, TimelineDict

__all__ = [
    "CheckpointStore",
    "JSONStore",
    "default_store_path",
    "SCHEMA_VERSION",
]

#: On-disk schema version. Bumped if the JSON layout ever changes incompatibly.
SCHEMA_VERSION = 1

#: Environment variable for overriding the branchpoint home directory.
HOME_ENV = "BRANCHPOINT_HOME"


def default_store_path() -> Path:
    """Resolve the default store file path.

    Honors ``$BRANCHPOINT_HOME`` (the store lives at ``$BRANCHPOINT_HOME/store.json``);
    otherwise falls back to ``~/.branchpoint/store.json``. The directory is not
    created here -- :class:`JSONStore` creates it lazily on first write.

    Returns:
        Absolute path to the store JSON file.
    """
    home = os.environ.get(HOME_ENV)
    base = Path(home) if home else Path.home() / ".branchpoint"
    return base / "store.json"


@runtime_checkable
class CheckpointStore(Protocol):
    """Protocol for checkpoint persistence backends.

    Implementations must be safe for the access pattern branchpoint uses:
    short, transactional read/modify/write cycles. The default
    :class:`JSONStore` satisfies this via atomic file replacement plus a
    cross-process lock.
    """

    def add(self, timeline: str, cp: Checkpoint) -> None:
        """Persist ``cp`` under ``timeline``.

        Adding an id that already exists is idempotent **iff** the stored
        payload equals ``cp``; a conflicting payload must raise
        :class:`~branchpoint.errors.StoreError`.
        """
        ...

    def get(self, timeline: str, checkpoint_id: str) -> Checkpoint:
        """Return the checkpoint with exact id ``checkpoint_id``.

        Raises :class:`~branchpoint.errors.CheckpointNotFound` if absent. This
        is an exact lookup; prefix resolution is the DAG's job.
        """
        ...

    def all(self, timeline: str) -> list[Checkpoint]:
        """Return every checkpoint in ``timeline`` in insertion order."""
        ...

    def head(self, timeline: str) -> str | None:
        """Return the HEAD checkpoint id for ``timeline``, or ``None``."""
        ...

    def set_head(self, timeline: str, checkpoint_id: str | None) -> None:
        """Set (or clear, with ``None``) the HEAD pointer for ``timeline``."""
        ...

    def remove(self, timeline: str, checkpoint_id: str) -> None:
        """Remove a checkpoint.

        Must raise :class:`~branchpoint.errors.StoreError` if the checkpoint
        still has children (removing it would orphan a subtree).
        """
        ...

    def timelines(self) -> list[str]:
        """Return the names of all known timelines."""
        ...

    def flush(self) -> None:
        """Persist any buffered state. May be a no-op for some backends."""
        ...


class JSONStore:
    """Default store: a single versioned JSON file, namespaced by timeline.

    The on-disk schema is::

        {
          "schema": 1,
          "timelines": {
            "main": {
              "head": "a1b2c3d4",
              "checkpoints": {"<id>": {...Checkpoint.to_dict()...}, ...}
            }
          }
        }

    Every mutating method performs a load -> mutate -> atomic-write cycle under
    a cross-process lock, so concurrent CLI and library access never corrupt the
    file or read a half-written one. Writes go to a temp file in the same
    directory and are promoted with :func:`os.replace` (atomic on POSIX and
    Windows).

    A lightweight in-memory cache mirrors the last-written state for fast reads
    within a process; every mutation reloads from disk first to pick up changes
    made by other processes, so the cache never goes stale across a mutation.
    """

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        """Create a JSON store.

        Args:
            path: Store file location. Defaults to :func:`default_store_path`.
                The parent directory is created lazily on first write.
        """
        self._path = Path(path) if path is not None else default_store_path()
        self._lock_path = self._path.with_suffix(self._path.suffix + ".lock")
        self._cache: StoreDict | None = None

    # ------------------------------------------------------------------ paths

    @property
    def path(self) -> Path:
        """The resolved store file path."""
        return self._path

    # --------------------------------------------------------------- locking

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Acquire a cross-process lock for the duration of the block.

        Uses ``filelock`` when installed (a hard, robust lock). Otherwise falls
        back to an atomic ``O_CREAT | O_EXCL`` sentinel file with bounded
        spin-wait -- best-effort but enough to serialize a CLI invocation
        against an in-process library call on the same host.

        Raises:
            StoreError: If the lock cannot be acquired within the timeout.
        """
        self._path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import filelock  # type: ignore[import-untyped]
        except ImportError:
            filelock = None

        if filelock is not None:
            lock = filelock.FileLock(str(self._lock_path), timeout=10)
            try:
                with lock:
                    yield
            except filelock.Timeout as exc:  # pragma: no cover - timing dependent
                raise StoreError(f"could not acquire store lock: {self._lock_path}") from exc
            return

        # Fallback: best-effort exclusive sentinel file.
        deadline = time.monotonic() + 10.0
        fd: int | None = None
        while True:
            try:
                fd = os.open(str(self._lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except FileExistsError:
                if time.monotonic() >= deadline:  # pragma: no cover - timing dependent
                    raise StoreError(f"could not acquire store lock: {self._lock_path}") from None
                time.sleep(0.02)
        try:
            yield
        finally:
            if fd is not None:
                os.close(fd)
            with contextlib.suppress(FileNotFoundError):  # pragma: no cover - racing unlink
                os.unlink(self._lock_path)

    # ------------------------------------------------------------- (de)serialize

    def _empty(self) -> StoreDict:
        return {"schema": SCHEMA_VERSION, "timelines": {}}

    def _load(self) -> StoreDict:
        """Read and validate the store file, returning an empty doc if absent."""
        if not self._path.exists():
            self._cache = self._empty()
            return self._cache
        try:
            raw = self._path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, json.JSONDecodeError) as exc:
            raise StoreError(f"corrupt or unreadable store at {self._path}: {exc}") from exc
        if not isinstance(data, dict) or "timelines" not in data:
            raise StoreError(f"invalid store schema at {self._path}")
        schema = data.get("schema")
        if schema != SCHEMA_VERSION:
            raise StoreError(
                f"unsupported store schema {schema!r} at {self._path} (expected {SCHEMA_VERSION})"
            )
        if not isinstance(data["timelines"], dict):
            raise StoreError(f"invalid store schema at {self._path}: timelines must be a mapping")
        self._cache = data  # type: ignore[assignment]
        return data  # type: ignore[return-value]

    def _write(self, data: StoreDict) -> None:
        """Atomically write the store document to disk."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(
            dir=str(self._path.parent), prefix=self._path.name + ".", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, sort_keys=True)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self._path)
        except BaseException:
            with contextlib.suppress(FileNotFoundError):  # pragma: no cover - cleanup race
                os.unlink(tmp)
            raise
        self._cache = data

    def _timeline_doc(self, data: StoreDict, timeline: str) -> TimelineDict:
        """Return (creating if needed) the per-timeline sub-document."""
        tls = data["timelines"]
        doc = tls.get(timeline)
        if doc is None:
            doc = {"head": None, "checkpoints": {}}
            tls[timeline] = doc
        return doc

    # --------------------------------------------------------------- CheckpointStore

    def add(self, timeline: str, cp: Checkpoint) -> None:
        """See :meth:`CheckpointStore.add`. Idempotent on identical payloads."""
        with self._locked():
            data = self._load()
            doc = self._timeline_doc(data, timeline)
            existing = doc["checkpoints"].get(cp.id)
            new_payload = cp.to_dict()
            if existing is not None:
                if existing != new_payload:
                    raise StoreError(
                        f"conflicting add for checkpoint {cp.id!r} in timeline "
                        f"{timeline!r}: stored payload differs"
                    )
                return  # idempotent no-op
            doc["checkpoints"][cp.id] = new_payload
            self._write(data)

    def get(self, timeline: str, checkpoint_id: str) -> Checkpoint:
        """See :meth:`CheckpointStore.get`."""
        data = self._load()
        doc = data["timelines"].get(timeline)
        if doc is None or checkpoint_id not in doc["checkpoints"]:
            raise CheckpointNotFound(
                f"checkpoint {checkpoint_id!r} not found in timeline {timeline!r}"
            )
        return Checkpoint.from_dict(doc["checkpoints"][checkpoint_id])

    def all(self, timeline: str) -> list[Checkpoint]:
        """See :meth:`CheckpointStore.all`. Insertion order preserved by dict."""
        data = self._load()
        doc = data["timelines"].get(timeline)
        if doc is None:
            return []
        return [Checkpoint.from_dict(d) for d in doc["checkpoints"].values()]

    def head(self, timeline: str) -> str | None:
        """See :meth:`CheckpointStore.head`."""
        data = self._load()
        doc = data["timelines"].get(timeline)
        return doc["head"] if doc is not None else None

    def set_head(self, timeline: str, checkpoint_id: str | None) -> None:
        """See :meth:`CheckpointStore.set_head`.

        Raises:
            CheckpointNotFound: If ``checkpoint_id`` is not ``None`` and does not
                exist in ``timeline``.
        """
        with self._locked():
            data = self._load()
            doc = self._timeline_doc(data, timeline)
            if checkpoint_id is not None and checkpoint_id not in doc["checkpoints"]:
                raise CheckpointNotFound(
                    f"cannot set head to unknown checkpoint {checkpoint_id!r} "
                    f"in timeline {timeline!r}"
                )
            doc["head"] = checkpoint_id
            self._write(data)

    def remove(self, timeline: str, checkpoint_id: str) -> None:
        """See :meth:`CheckpointStore.remove`.

        Rejects removal of a checkpoint that still has children, and clears HEAD
        if it pointed at the removed node.

        Raises:
            CheckpointNotFound: If the checkpoint does not exist.
            StoreError: If the checkpoint has children.
        """
        with self._locked():
            data = self._load()
            doc = data["timelines"].get(timeline)
            if doc is None or checkpoint_id not in doc["checkpoints"]:
                raise CheckpointNotFound(
                    f"checkpoint {checkpoint_id!r} not found in timeline {timeline!r}"
                )
            children = [
                cid for cid, d in doc["checkpoints"].items() if d.get("parent_id") == checkpoint_id
            ]
            if children:
                raise StoreError(
                    f"cannot remove checkpoint {checkpoint_id!r}: it has "
                    f"{len(children)} child(ren) {children!r}"
                )
            del doc["checkpoints"][checkpoint_id]
            if doc["head"] == checkpoint_id:
                doc["head"] = None
            self._write(data)

    def timelines(self) -> list[str]:
        """See :meth:`CheckpointStore.timelines`."""
        data = self._load()
        return list(data["timelines"].keys())

    def flush(self) -> None:
        """No-op: every mutation already persists atomically."""
        return None
