"""The :class:`Checkpoint` value type: one node in the checkpoint DAG.

A ``Checkpoint`` is **durable, serializable, and content-addressed**. It records
*that a snapshot exists* plus its lineage and metadata. It is emphatically **not**
a live sandbox: it holds a PandaStack snapshot *id*, never a ``Sandbox`` object.
The snapshot bytes live in PandaStack/GCS; the ``Checkpoint`` is the lightweight
pointer + DAG node that branchpoint stores and walks.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from ._ids import checkpoint_id
from .types import CheckpointDict, Metadata

__all__ = ["Checkpoint", "utc_now_iso", "auto_label"]


def utc_now_iso() -> str:
    """Return the current UTC time as a second-precision ISO-8601 string.

    Example: ``"2026-06-15T10:22:01Z"``. Second precision keeps ids and rendered
    logs stable and human-readable.
    """
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def auto_label(step: int | None) -> str:
    """Synthesize a label for an unlabeled checkpoint.

    Args:
        step: Agent-loop step index, if known.

    Returns:
        ``"step {n}"`` when a step is given, otherwise ``"checkpoint"``.
    """
    return f"step {step}" if step is not None else "checkpoint"


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """An immutable DAG node describing one VM checkpoint.

    Instances are hashable and comparable by value, which lets the store dedup
    by content and lets tests assert equality cheaply.

    Attributes:
        id: Short content id (git-style, 8 hex chars by default; 12 on a rare
            in-DAG collision). Derived from snapshot id + lineage + label +
            timestamp; see :mod:`branchpoint._ids`.
        snapshot_id: PandaStack snapshot id returned by ``sb.snapshot()``. This
            is what :meth:`Timeline.rewind`/``diff`` restore from.
        parent_id: Id of the parent checkpoint, or ``None`` for the root.
        label: Human-readable label, e.g. ``"before rm -rf"``.
        template: Template of the source sandbox; required to restore via
            ``Sandbox.create(from_snapshot=..., template=...)``.
        created_at: ISO-8601 UTC creation timestamp.
        step: Optional agent-loop step index (set by autocheckpoint / LangGraph).
        metadata: Free-form string-keyed/valued metadata.
        source_sandbox_id: Id of the sandbox that produced the snapshot. Debug
            provenance only; **not** used for restore (the snapshot id is).
    """

    id: str
    snapshot_id: str
    parent_id: str | None
    label: str
    template: str
    created_at: str
    step: int | None = None
    metadata: Metadata = field(default_factory=dict)
    source_sandbox_id: str | None = None

    # ------------------------------------------------------------------ build

    @classmethod
    def new(
        cls,
        *,
        snapshot_id: str,
        template: str,
        parent_id: str | None = None,
        label: str = "",
        step: int | None = None,
        metadata: Mapping[str, str] | None = None,
        source_sandbox_id: str | None = None,
        created_at: str | None = None,
    ) -> Checkpoint:
        """Construct a checkpoint, deriving its content id automatically.

        This is the canonical constructor used by :class:`Timeline`. It fills in
        ``created_at`` (now, UTC) and an ``auto_label`` when ``label`` is empty,
        then computes the content-addressed :attr:`id`.

        Args:
            snapshot_id: PandaStack snapshot id from ``sb.snapshot()``.
            template: Source sandbox template (needed to restore).
            parent_id: Parent checkpoint id, or ``None`` for the root.
            label: Human label. Empty -> derived from ``step`` via
                :func:`auto_label`.
            step: Agent-loop step index.
            metadata: Optional string metadata (copied defensively).
            source_sandbox_id: Provenance only.
            created_at: Override timestamp (mainly for tests / re-import).

        Returns:
            A frozen :class:`Checkpoint`.
        """
        ts = created_at or utc_now_iso()
        effective_label = label or auto_label(step)
        cid = checkpoint_id(snapshot_id, parent_id, effective_label, ts)
        return cls(
            id=cid,
            snapshot_id=snapshot_id,
            parent_id=parent_id,
            label=effective_label,
            template=template,
            created_at=ts,
            step=step,
            metadata=dict(metadata or {}),
            source_sandbox_id=source_sandbox_id,
        )

    def with_id(self, new_id: str) -> Checkpoint:
        """Return a copy of this checkpoint with a different :attr:`id`.

        Used by :class:`~branchpoint.dag.CheckpointDAG` to relengthen an id on a
        short-hash collision. Since the dataclass is frozen, this returns a new
        instance rather than mutating in place.
        """
        return Checkpoint(
            id=new_id,
            snapshot_id=self.snapshot_id,
            parent_id=self.parent_id,
            label=self.label,
            template=self.template,
            created_at=self.created_at,
            step=self.step,
            metadata=dict(self.metadata),
            source_sandbox_id=self.source_sandbox_id,
        )

    # ----------------------------------------------------------- serialization

    def to_dict(self) -> CheckpointDict:
        """Serialize to a JSON-safe dict (used by every ``CheckpointStore``)."""
        d: CheckpointDict = {
            "id": self.id,
            "snapshot_id": self.snapshot_id,
            "parent_id": self.parent_id,
            "label": self.label,
            "template": self.template,
            "created_at": self.created_at,
            "step": self.step,
            "metadata": dict(self.metadata),
            "source_sandbox_id": self.source_sandbox_id,
        }
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Checkpoint:
        """Reconstruct a checkpoint from its serialized form.

        Tolerant of missing optional keys (``step``, ``metadata``,
        ``source_sandbox_id``) so older store files still load. The stored
        :attr:`id` is trusted as-is (it may have been relengthened past the
        default short length).

        Args:
            d: A mapping shaped like :meth:`to_dict`'s output.

        Returns:
            A frozen :class:`Checkpoint`.

        Raises:
            KeyError: If a required field (``id``, ``snapshot_id``, ``label``,
                ``template``, ``created_at``) is absent.
        """
        return cls(
            id=d["id"],
            snapshot_id=d["snapshot_id"],
            parent_id=d.get("parent_id"),
            label=d["label"],
            template=d["template"],
            created_at=d["created_at"],
            step=d.get("step"),
            metadata=dict(d.get("metadata") or {}),
            source_sandbox_id=d.get("source_sandbox_id"),
        )

    # -------------------------------------------------------------- ergonomics

    @property
    def short(self) -> str:
        """Alias of :attr:`id`, for CLI symmetry with ``git``."""
        return self.id

    @property
    def is_root(self) -> bool:
        """``True`` if this checkpoint has no parent."""
        return self.parent_id is None

    def __str__(self) -> str:
        return f"{self.id} {self.label}"
