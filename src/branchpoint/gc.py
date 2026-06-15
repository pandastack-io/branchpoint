"""Retention policies and garbage collection for the checkpoint DAG.

GC prunes the **local DAG** under a :class:`RetentionPolicy`, never breaking
lineage: a node is only removed if its entire subtree is also removable, and
HEAD plus all of HEAD's ancestors are always kept.

A deliberate honesty note (also stated in the README): **v0.1 does not delete
PandaStack snapshot bytes.** The verified SDK exposes no ``delete_snapshot``
method, so GC cannot reclaim remote storage. Instead it removes DAG nodes and
*reports* the snapshot ids that no surviving checkpoint references
(:attr:`GCResult.orphaned_snapshots`) -- actual byte deletion is a PandaStack-side
concern / future SDK capability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from .checkpoint import Checkpoint
from .dag import CheckpointDAG
from .store import CheckpointStore

__all__ = ["RetentionPolicy", "GCResult", "GarbageCollector"]


def _parse_iso(ts: str) -> datetime | None:
    """Parse an ISO-8601 timestamp (tolerating a trailing ``Z``)."""
    try:
        normalized = ts.replace("Z", "+00:00")
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


@dataclass(frozen=True)
class RetentionPolicy:
    """Rules governing which checkpoints survive a GC pass.

    Attributes:
        keep_last: Keep the ``N`` most-recent checkpoints along the HEAD
            lineage. ``None`` disables this rule.
        keep_within: Keep any checkpoint newer than ``now - keep_within``.
            ``None`` disables this rule.
        keep_labeled: When ``True``, never GC a checkpoint with a non-empty,
            non-auto label. (Auto labels like ``"step 4"`` / ``"checkpoint"`` do
            not protect.)
        protect: Explicit checkpoint ids to always keep.
        keep_leaves: When ``True``, never GC a leaf (removing a branch tip would
            silently drop a divergent line).
    """

    keep_last: int | None = 20
    keep_within: timedelta | None = None
    keep_labeled: bool = True
    protect: frozenset[str] = frozenset()
    keep_leaves: bool = True


@dataclass(frozen=True)
class GCResult:
    """The outcome (or plan) of a GC pass.

    Attributes:
        removed: Checkpoint ids dropped from the store (empty for a dry-run plan
            that didn't mutate, but still populated with what *would* be removed).
        orphaned_snapshots: PandaStack snapshot ids no surviving checkpoint
            references. Informational only -- see the module docstring.
        kept: Count of checkpoints retained.
    """

    removed: list[str] = field(default_factory=list)
    orphaned_snapshots: list[str] = field(default_factory=list)
    kept: int = 0

    @property
    def removed_count(self) -> int:
        """Number of checkpoints removed (or that would be removed)."""
        return len(self.removed)


# Auto labels produced by branchpoint when no explicit label is supplied. These
# must not count as "labeled" for ``keep_labeled`` purposes.
_AUTO_LABEL_PREFIXES = ("step ",)
_AUTO_LABELS = {"checkpoint", ""}


def _is_explicit_label(label: str) -> bool:
    """Return ``True`` if ``label`` is a user-supplied (non-auto) label."""
    if label in _AUTO_LABELS:
        return False
    if any(label.startswith(p) for p in _AUTO_LABEL_PREFIXES):
        # Distinguish auto "step 4" from a user label that happens to start with
        # "step " by requiring the remainder to be a bare integer for the auto case.
        remainder = label[len("step ") :]
        if remainder.isdigit():
            return False
    return True


class GarbageCollector:
    """Plans and executes retention-policy-driven pruning of a timeline's DAG."""

    def __init__(
        self,
        store: CheckpointStore,
        policy: RetentionPolicy = RetentionPolicy(),
    ) -> None:
        """Create a collector.

        Args:
            store: The store whose timeline(s) will be pruned.
            policy: Retention rules. Defaults to keep-last-20.
        """
        self._store = store
        self._policy = policy

    @property
    def policy(self) -> RetentionPolicy:
        """The active retention policy."""
        return self._policy

    def plan(self, timeline: str) -> GCResult:
        """Compute what GC *would* do without mutating the store (dry run).

        Args:
            timeline: Timeline namespace to evaluate.

        Returns:
            A :class:`GCResult` describing prospective removals.
        """
        return self._compute(timeline)

    def run(self, timeline: str, *, dry_run: bool = False) -> GCResult:
        """Execute (or, with ``dry_run``, just plan) garbage collection.

        Removal order is leaves-first so the store's "no removing a node with
        children" invariant is never violated. Because the keep-set already
        guarantees a removable node has no surviving descendants, this ordering
        is always satisfiable.

        Args:
            timeline: Timeline namespace to prune.
            dry_run: If ``True``, compute the plan but do not mutate the store
                (identical result to :meth:`plan`).

        Returns:
            The :class:`GCResult` actually applied (or planned).
        """
        result = self._compute(timeline)
        if dry_run or not result.removed:
            return result

        dag = self._load_dag(timeline)
        remove_set = set(result.removed)
        # Order removals so children precede parents (leaves first).
        ordered = self._order_leaves_first(dag, remove_set)
        for cid in ordered:
            self._store.remove(timeline, cid)
        self._store.flush()
        return result

    # ------------------------------------------------------------- internals

    def _load_dag(self, timeline: str) -> CheckpointDAG:
        return CheckpointDAG(self._store.all(timeline), head=self._store.head(timeline))

    def _compute(self, timeline: str) -> GCResult:
        """Core keep-set computation shared by :meth:`plan` and :meth:`run`."""
        dag = self._load_dag(timeline)
        nodes = list(dag.walk())
        if not nodes:
            return GCResult(removed=[], orphaned_snapshots=[], kept=0)

        by_id: dict[str, Checkpoint] = {cp.id: cp for cp in nodes}
        keep: set[str] = set()

        # 1. HEAD and all ancestors are always kept.
        head_id = dag.head_id
        if head_id is not None and head_id in by_id:
            for cp in dag.ancestry(head_id):
                keep.add(cp.id)

        # 2. keep_last most-recent along the HEAD lineage.
        if self._policy.keep_last is not None and head_id is not None and head_id in by_id:
            for cp in dag.ancestry(head_id)[: self._policy.keep_last]:
                keep.add(cp.id)

        # 3. keep_within: anything newer than the cutoff.
        if self._policy.keep_within is not None:
            cutoff = datetime.now(timezone.utc) - self._policy.keep_within
            for cp in nodes:
                dt = _parse_iso(cp.created_at)
                if dt is not None and dt >= cutoff:
                    keep.add(cp.id)

        # 4. keep_labeled: explicit (non-auto) labels.
        if self._policy.keep_labeled:
            for cp in nodes:
                if _is_explicit_label(cp.label):
                    keep.add(cp.id)

        # 5. keep_leaves: never drop a branch tip.
        if self._policy.keep_leaves:
            for leaf in dag.leaves():
                keep.add(leaf.id)

        # 6. Explicit protections.
        keep.update(pid for pid in self._policy.protect if pid in by_id)

        # 7. Never remove a node that has a *kept* descendant (would break
        #    lineage). Propagate "kept" downward-to-upward: if any descendant is
        #    kept, the ancestor must be kept too.
        keep = self._close_under_kept_descendants(dag, by_id, keep)

        removed = [cid for cid in by_id if cid not in keep]
        # Order removed ids deterministically by recency (newest first) for
        # stable reporting.
        removed.sort(key=lambda cid: by_id[cid].created_at, reverse=True)

        surviving_snapshots = {by_id[cid].snapshot_id for cid in keep}
        orphaned = sorted({by_id[cid].snapshot_id for cid in removed} - surviving_snapshots)

        return GCResult(
            removed=removed,
            orphaned_snapshots=orphaned,
            kept=len(keep),
        )

    @staticmethod
    def _close_under_kept_descendants(
        dag: CheckpointDAG,
        by_id: dict[str, Checkpoint],
        keep: set[str],
    ) -> set[str]:
        """Expand ``keep`` so every ancestor of a kept node is also kept.

        Guarantees the removable set is a union of complete subtrees, so removal
        never orphans a surviving checkpoint.
        """
        result = set(keep)
        for cid in list(keep):
            cur = by_id.get(cid)
            seen: set[str] = set()
            while cur is not None and cur.parent_id is not None and cur.parent_id not in seen:
                seen.add(cur.id)
                result.add(cur.parent_id)
                cur = by_id.get(cur.parent_id)
        return result

    @staticmethod
    def _order_leaves_first(dag: CheckpointDAG, remove_set: set[str]) -> list[str]:
        """Order ids in ``remove_set`` so children precede parents."""
        depth: dict[str, int] = {}

        def node_depth(cid: str) -> int:
            if cid in depth:
                return depth[cid]
            cp = dag.get(cid)
            pid = cp.parent_id
            if pid is None or pid not in remove_set:
                depth[cid] = 0
            else:
                depth[cid] = node_depth(pid) + 1
            return depth[cid]

        return sorted(remove_set, key=node_depth, reverse=True)
