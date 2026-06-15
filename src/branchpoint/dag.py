"""The in-memory checkpoint DAG: a projection over stored checkpoints.

A :class:`CheckpointDAG` is built fresh from a
:class:`~branchpoint.store.CheckpointStore` on demand. It owns all graph logic:
deriving forward (parent->child) edges from each node's ``parent_id``, resolving
unique-prefix references the way ``git`` does, walking ancestry, and rendering a
``git log``-style view. The store stays a dumb key->node map; the DAG is the
graph.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from ._ids import LONG_LEN
from .checkpoint import Checkpoint
from .errors import CheckpointNotFound

__all__ = ["CheckpointDAG"]


class CheckpointDAG:
    """An adjacency view over a set of checkpoints with git-log rendering.

    Nodes are keyed by :attr:`Checkpoint.id`. Edges are implicit: a node's
    ``parent_id`` defines its single inbound edge, and forward edges are derived
    lazily. The DAG is a forest -- multiple roots are allowed (e.g. an imported
    store with unrelated lineages) and branches are simply two children of one
    node.
    """

    def __init__(
        self,
        checkpoints: Iterable[Checkpoint] = (),
        head: str | None = None,
    ) -> None:
        """Build a DAG from an iterable of checkpoints.

        Args:
            checkpoints: Checkpoints to insert, in any order. Insertion order is
                preserved for stable iteration among same-depth siblings.
            head: The HEAD checkpoint id, if any.
        """
        self._nodes: dict[str, Checkpoint] = {}
        self._order: list[str] = []
        self._head: str | None = None
        for cp in checkpoints:
            # Use direct insertion (not add()) to trust pre-existing, possibly
            # relengthened ids from the store without collision re-checks.
            if cp.id not in self._nodes:
                self._order.append(cp.id)
            self._nodes[cp.id] = cp
        if head is not None:
            self.set_head(head)

    # --------------------------------------------------------------- mutation

    def add(self, cp: Checkpoint) -> Checkpoint:
        """Insert a checkpoint, relengthening its id on a short-hash collision.

        If ``cp.id`` already exists with an *equal* payload, this is an
        idempotent no-op returning the stored node. If the id collides with a
        *different* checkpoint, the id is recomputed at :data:`~branchpoint._ids.LONG_LEN`
        (12 chars); the returned :class:`Checkpoint` carries the new id and is
        what the caller should persist.

        Args:
            cp: The checkpoint to add.

        Returns:
            The inserted checkpoint -- the same object on a clean insert, or a
            relengthened copy (via :meth:`Checkpoint.with_id`) on collision.
        """
        existing = self._nodes.get(cp.id)
        if existing is not None and existing == cp:
            return existing
        if existing is not None:
            # Genuine short-id collision: lengthen deterministically.
            from ._ids import checkpoint_id

            long_id = checkpoint_id(
                cp.snapshot_id, cp.parent_id, cp.label, cp.created_at, length=LONG_LEN
            )
            cp = cp.with_id(long_id)
            if cp.id in self._nodes and self._nodes[cp.id] != cp:  # pragma: no cover
                raise CheckpointNotFound(
                    f"id collision at length {LONG_LEN} for checkpoint {cp.id!r}"
                )
        if cp.id not in self._nodes:
            self._order.append(cp.id)
        self._nodes[cp.id] = cp
        return cp

    def set_head(self, checkpoint_id: str | None) -> None:
        """Point HEAD at ``checkpoint_id`` (or clear it with ``None``).

        Raises:
            CheckpointNotFound: If a non-``None`` id is not in the DAG.
        """
        if checkpoint_id is not None and checkpoint_id not in self._nodes:
            raise CheckpointNotFound(f"cannot set head to unknown checkpoint {checkpoint_id!r}")
        self._head = checkpoint_id

    # ----------------------------------------------------------------- lookup

    def get(self, ref: str) -> Checkpoint:
        """Resolve ``ref`` to a checkpoint by exact id or unique prefix.

        Mirrors git's behaviour: an exact id wins; otherwise a prefix that
        matches exactly one node resolves; an ambiguous or absent prefix raises.

        Args:
            ref: A full id or an id prefix (>= 1 char).

        Returns:
            The matching :class:`Checkpoint`.

        Raises:
            CheckpointNotFound: If ``ref`` is empty, matches nothing, or is an
                ambiguous prefix.
        """
        if not ref:
            raise CheckpointNotFound("empty checkpoint reference")
        node = self._nodes.get(ref)
        if node is not None:
            return node
        matches = [cid for cid in self._order if cid.startswith(ref)]
        if not matches:
            raise CheckpointNotFound(f"no checkpoint matches {ref!r}")
        if len(matches) > 1:
            preview = ", ".join(matches[:5])
            raise CheckpointNotFound(
                f"ambiguous checkpoint prefix {ref!r} matches {len(matches)}: {preview}"
            )
        return self._nodes[matches[0]]

    def children(self, checkpoint_id: str) -> list[Checkpoint]:
        """Return the direct children of ``checkpoint_id`` in insertion order."""
        return [
            self._nodes[cid] for cid in self._order if self._nodes[cid].parent_id == checkpoint_id
        ]

    def parent(self, checkpoint_id: str) -> Checkpoint | None:
        """Return the parent of ``checkpoint_id``, or ``None`` if it is a root.

        Raises:
            CheckpointNotFound: If ``checkpoint_id`` is not in the DAG.
        """
        node = self._nodes.get(checkpoint_id)
        if node is None:
            raise CheckpointNotFound(f"no checkpoint {checkpoint_id!r}")
        if node.parent_id is None:
            return None
        return self._nodes.get(node.parent_id)

    def roots(self) -> list[Checkpoint]:
        """Return all roots (nodes whose parent is absent from the DAG)."""
        return [
            self._nodes[cid]
            for cid in self._order
            if self._nodes[cid].parent_id is None or self._nodes[cid].parent_id not in self._nodes
        ]

    def leaves(self) -> list[Checkpoint]:
        """Return all leaves (nodes with no children)."""
        has_child = {self._nodes[cid].parent_id for cid in self._order}
        return [self._nodes[cid] for cid in self._order if cid not in has_child]

    def ancestry(self, checkpoint_id: str) -> list[Checkpoint]:
        """Return ``checkpoint_id`` and its ancestors, node-first (head-first).

        Stops at a root or a dangling ``parent_id``. Cycle-safe (a self/loop
        reference terminates the walk rather than looping forever).

        Raises:
            CheckpointNotFound: If ``checkpoint_id`` is not in the DAG.
        """
        if checkpoint_id not in self._nodes:
            raise CheckpointNotFound(f"no checkpoint {checkpoint_id!r}")
        chain: list[Checkpoint] = []
        seen: set[str] = set()
        cur: str | None = checkpoint_id
        while cur is not None and cur in self._nodes and cur not in seen:
            seen.add(cur)
            node = self._nodes[cur]
            chain.append(node)
            cur = node.parent_id
        return chain

    # -------------------------------------------------------------- iteration

    def walk(self, *, from_id: str | None = None) -> Iterator[Checkpoint]:
        """Iterate checkpoints newest-first.

        Without ``from_id``: walks every reachable node, depth-ordered so that a
        child always precedes its parent (newest-first), with the HEAD lineage
        favoured among roots. With ``from_id``: yields just that node's ancestry
        (the line back to its root), newest-first.

        Args:
            from_id: Restrict the walk to this node's ancestry subtree.

        Yields:
            Checkpoints in newest-first order.

        Raises:
            CheckpointNotFound: If ``from_id`` is given but unknown.
        """
        if from_id is not None:
            yield from self.ancestry(from_id)
            return
        # Order by descending depth (children before parents), then by reverse
        # insertion order so the most recently added line shows first.
        depth = self._depths()
        ordered = sorted(
            self._order,
            key=lambda cid: (depth[cid], self._order.index(cid)),
            reverse=True,
        )
        for cid in ordered:
            yield self._nodes[cid]

    def _depths(self) -> dict[str, int]:
        """Compute each node's distance from its root (root == 0)."""
        depth: dict[str, int] = {}

        def resolve(cid: str, seen: frozenset[str]) -> int:
            if cid in depth:
                return depth[cid]
            node = self._nodes[cid]
            pid = node.parent_id
            if pid is None or pid not in self._nodes or pid in seen:
                depth[cid] = 0
            else:
                depth[cid] = resolve(pid, seen | {cid}) + 1
            return depth[cid]

        for cid in self._order:
            resolve(cid, frozenset())
        return depth

    def __iter__(self) -> Iterator[Checkpoint]:
        return self.walk()

    def __len__(self) -> int:
        return len(self._nodes)

    def __contains__(self, ref: object) -> bool:
        if not isinstance(ref, str):
            return False
        if ref in self._nodes:
            return True
        try:
            self.get(ref)
            return True
        except CheckpointNotFound:
            return False

    # ------------------------------------------------------------- properties

    @property
    def head(self) -> Checkpoint | None:
        """The HEAD checkpoint, or ``None`` if HEAD is unset/unknown."""
        if self._head is None:
            return None
        return self._nodes.get(self._head)

    @property
    def head_id(self) -> str | None:
        """The raw HEAD id (may be ``None``)."""
        return self._head

    # --------------------------------------------------------------- rendering

    def render_log(self, *, max_count: int | None = None, color: bool = False) -> str:
        """Render a ``git log``-style view of the DAG.

        The HEAD lineage is listed first (newest-first); side branches are shown
        indented under their branch point. The HEAD node is annotated
        ``(HEAD)``; any node with more than one child is annotated ``(branch)``.

        Args:
            max_count: If set, limit output to the most recent ``max_count``
                nodes along the HEAD lineage (side branches still annotate but
                are not separately listed beyond the limit).
            color: When ``True``, wrap ids/markers in ANSI codes. The CLI passes
                this through from :mod:`branchpoint.cli.render`; the library
                default is plain text.

        Returns:
            A multi-line string. Empty timeline -> ``"(no checkpoints)"``.
        """
        if not self._nodes:
            return "(no checkpoints)"

        def paint(text: str, code: str) -> str:
            return f"\x1b[{code}m{text}\x1b[0m" if color else text

        # Primary line = HEAD ancestry if HEAD set, else the deepest leaf's line.
        if self._head is not None and self._head in self._nodes:
            primary = self.ancestry(self._head)
        else:
            leaves = self.leaves()
            primary = self.ancestry(leaves[0].id) if leaves else list(self.walk())

        if max_count is not None:
            primary = primary[:max_count]

        primary_ids = {cp.id for cp in primary}
        lines: list[str] = []

        for cp in primary:
            lines.append(self._format_node(cp, indent=0, color=color, paint=paint))
            # Surface side branches: children of this node not on the primary line.
            for child in self.children(cp.id):
                if child.id not in primary_ids:
                    lines.append(self._format_node(child, indent=1, color=color, paint=paint))
        return "\n".join(lines)

    def _format_node(
        self,
        cp: Checkpoint,
        *,
        indent: int,
        color: bool,
        paint,  # type: ignore[no-untyped-def]
    ) -> str:
        """Format a single DAG node as one log line."""
        prefix = "| " * indent
        markers: list[str] = []
        if cp.id == self._head:
            markers.append("HEAD")
        if len(self.children(cp.id)) > 1:
            markers.append("branch")
        marker_str = f" ({paint(', '.join(markers), '33')})" if markers else ""
        cid = paint(cp.id, "33")
        step = f"  step={cp.step}" if cp.step is not None else ""
        return f"{prefix}* {cid}{marker_str} {cp.label:<28}  {cp.created_at}{step}".rstrip()
