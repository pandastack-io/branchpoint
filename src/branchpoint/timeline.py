"""The :class:`Timeline` -- git-like version control over a *running* sandbox.

This is the headline object users hold. A ``Timeline`` wraps **one currently
live PandaStack sandbox** (the "HEAD working tree") plus a
:class:`~branchpoint.store.CheckpointStore` recording the history over it.

The two PandaStack primitives back two distinct concepts, and conflating them is
the #1 source of bugs:

* ``sb.snapshot() -> str`` produces a **durable, content-addressed checkpoint**
  that survives the sandbox dying. This is what :meth:`Timeline.checkpoint`
  records, and what :meth:`rewind`/:meth:`diff` restore from
  (``Sandbox.create(from_snapshot=...)``).
* ``sb.fork()`` / ``sb.fork_tree(n)`` produce a **live, same-host CoW copy**
  (~400ms) of the running VM. This is what :meth:`branch` uses for instant
  divergence.

Checkpoints are durable and serializable; sandboxes are live and disposable.
``rewind`` and ``branch`` always return *new* live sandboxes -- we never mutate a
sandbox in place (git semantics: you check out into a new working tree).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from . import _introspect
from ._pandastack import configure_client, sdk, translate_errors
from .checkpoint import Checkpoint
from .dag import CheckpointDAG
from .diff import Diff, build_diff
from .errors import BranchError, CheckpointNotFound, RewindError
from .store import CheckpointStore, JSONStore, default_store_path
from .types import DEFAULT_DIFF_PATHS, FORK_TREE_MAX, Metadata

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandastack

__all__ = ["Timeline"]

logger = logging.getLogger("branchpoint.timeline")


class Timeline:
    """A git-like version-control timeline over a running PandaStack sandbox.

    Checkpoints snapshot the live VM -- memory + disk + kernel. Rewind and branch
    restore/fork that running state, so your in-RAM objects and running processes
    come back, not just text.

    Attributes:
        sandbox: The current live HEAD sandbox.
        store: The backing checkpoint store.
        head: The most recent checkpoint on the current line, or ``None``.
        name: The timeline name (namespaces the store; default ``"main"``).
    """

    sandbox: pandastack.Sandbox
    store: CheckpointStore
    head: Checkpoint | None
    name: str

    def __init__(
        self,
        sandbox: pandastack.Sandbox,
        store: CheckpointStore | None = None,
        *,
        name: str = "main",
    ) -> None:
        """Wrap an existing live sandbox in a timeline.

        Loads any existing DAG for ``name`` from the store and sets
        :attr:`head` to the stored HEAD for ``name`` (else ``None``).

        Args:
            sandbox: A live PandaStack ``Sandbox`` (or a test fake exposing the
                same surface).
            store: Checkpoint store. Defaults to ``JSONStore(default_store_path())``.
            name: Timeline namespace within the store.
        """
        self.sandbox = sandbox
        self.store = store if store is not None else JSONStore(default_store_path())
        self.name = name
        self._closed = False
        head_id = self.store.head(self.name)
        self.head = self.store.get(self.name, head_id) if head_id else None

    # ----------------------------------------------------------- construction

    @classmethod
    def create(
        cls,
        template: str = "code-interpreter",
        *,
        store: CheckpointStore | None = None,
        name: str = "main",
        cpu: int | None = None,
        memory_mb: int | None = None,
        metadata: dict[str, str] | None = None,
        client: pandastack.Client | None = None,
    ) -> Timeline:
        """Create a fresh sandbox and wrap it in a timeline.

        Args:
            template: PandaStack template for the new sandbox.
            store: Checkpoint store (default ``JSONStore``).
            name: Timeline namespace.
            cpu: Optional vCPU override.
            memory_mb: Optional memory override.
            metadata: Optional sandbox metadata.
            client: If given, installed as the default client (via
                ``set_default_client``) before creating the sandbox.

        Returns:
            A new :class:`Timeline` over the created sandbox.

        Raises:
            SandboxLost / SDKError: Translated from SDK failures.
        """
        if client is not None:
            sdk().set_default_client(client)
        else:
            configure_client()
        sandbox = cls._sdk_create(
            template=template, cpu=cpu, memory_mb=memory_mb, metadata=metadata
        )
        return cls(sandbox, store=store, name=name)

    @classmethod
    def attach(
        cls,
        sandbox_id: str,
        *,
        store: CheckpointStore | None = None,
        name: str = "main",
    ) -> Timeline:
        """Attach a timeline to an already-running sandbox by id.

        Args:
            sandbox_id: Id of an existing running sandbox.
            store: Checkpoint store (default ``JSONStore``).
            name: Timeline namespace.

        Returns:
            A :class:`Timeline` over the fetched sandbox.

        Raises:
            SandboxLost: If the sandbox does not exist (translated from SDK).
        """
        configure_client()
        sandbox = cls._sdk_get(sandbox_id)
        return cls(sandbox, store=store, name=name)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Checkpoint,
        *,
        store: CheckpointStore | None = None,
        name: str = "main",
    ) -> Timeline:
        """Restore a live sandbox from a checkpoint and wrap it in a timeline.

        Used by the CLI when no live sandbox is cached but the timeline has
        history: it restores ``checkpoint`` into a fresh live working tree so
        restore-style verbs (``checkout``/``rewind``/``branch``/``diff``) have a
        sandbox to operate from.

        Args:
            checkpoint: The checkpoint whose durable snapshot to restore.
            store: Checkpoint store (default ``JSONStore``).
            name: Timeline namespace.

        Returns:
            A :class:`Timeline` whose :attr:`sandbox` is the restored VM.

        Raises:
            RewindError: If the snapshot restore fails.
            SandboxLost / SDKError: Translated from SDK failures.
        """
        configure_client()
        try:
            sandbox = cls._sdk_restore_from(checkpoint.snapshot_id, checkpoint.template)
        except Exception as exc:
            raise RewindError(
                f"failed to restore checkpoint {checkpoint.id} "
                f"(snapshot {checkpoint.snapshot_id}): {exc}"
            ) from exc
        return cls(sandbox, store=store, name=name)

    # ----------------------------------------------------- SDK call wrappers

    @staticmethod
    @translate_errors
    def _sdk_create(**kwargs: Any) -> pandastack.Sandbox:
        """Call ``Sandbox.create`` with SDK error translation."""
        clean = {k: v for k, v in kwargs.items() if v is not None}
        return sdk().Sandbox.create(**clean)

    @staticmethod
    @translate_errors
    def _sdk_get(sandbox_id: str) -> pandastack.Sandbox:
        """Call ``Sandbox.get`` with SDK error translation."""
        return sdk().Sandbox.get(sandbox_id)

    @staticmethod
    @translate_errors
    def _sdk_snapshot(sandbox: pandastack.Sandbox) -> str:
        """Call ``sb.snapshot()`` with SDK error translation."""
        return sandbox.snapshot()

    @staticmethod
    @translate_errors
    def _sdk_restore_from(snapshot_id: str, template: str) -> pandastack.Sandbox:
        """Restore a new live sandbox from a durable snapshot id."""
        return sdk().Sandbox.create(from_snapshot=snapshot_id, template=template)

    def _sdk_restore(self, checkpoint: Checkpoint) -> pandastack.Sandbox:
        """Restore a new live sandbox from a checkpoint's durable snapshot."""
        return self._sdk_restore_from(checkpoint.snapshot_id, checkpoint.template)

    @staticmethod
    @translate_errors
    def _sdk_fork(sandbox: pandastack.Sandbox, metadata: Metadata) -> pandastack.Sandbox:
        """Call ``sb.fork()`` with SDK error translation."""
        return sandbox.fork(metadata=metadata)

    @staticmethod
    @translate_errors
    def _sdk_fork_tree(
        sandbox: pandastack.Sandbox, count: int, metadata: Metadata
    ) -> list[pandastack.Sandbox]:
        """Call ``sb.fork_tree(count)`` with SDK error translation."""
        return list(sandbox.fork_tree(count, metadata=metadata))

    # ------------------------------------------------------------- core verbs

    def checkpoint(
        self,
        label: str = "",
        *,
        step: int | None = None,
        metadata: dict[str, str] | None = None,
    ) -> Checkpoint:
        """Snapshot the live HEAD sandbox and record it as a new checkpoint.

        This is the **only** verb that calls ``sb.snapshot()``. The new
        checkpoint chains from the current :attr:`head` (or is a root if none),
        is persisted, and becomes the new HEAD.

        Args:
            label: Human label. Empty -> auto-labeled from ``step``.
            step: Optional agent-loop step index.
            metadata: Optional string metadata stored on the checkpoint.

        Returns:
            The newly recorded :class:`Checkpoint`.

        Raises:
            SandboxLost / SDKError: Translated from a failed snapshot.
        """
        self._ensure_open()
        snapshot_id = self._sdk_snapshot(self.sandbox)
        cp = Checkpoint.new(
            snapshot_id=snapshot_id,
            template=getattr(self.sandbox, "template", "code-interpreter"),
            parent_id=self.head.id if self.head else None,
            label=label,
            step=step,
            metadata=metadata,
            source_sandbox_id=getattr(self.sandbox, "id", None),
        )
        # Relengthen on the (astronomically rare) in-DAG short-id collision.
        dag = self._dag()
        cp = dag.add(cp)
        self.store.add(self.name, cp)
        self.store.set_head(self.name, cp.id)
        self.head = cp
        logger.debug("checkpoint %s (%s) on timeline %s", cp.id, cp.label, self.name)
        return cp

    def rewind(
        self,
        checkpoint: Checkpoint | str | None = None,
        *,
        kill_current: bool = False,
        metadata: dict[str, str] | None = None,
    ) -> pandastack.Sandbox:
        """Restore a **new** live sandbox to ``checkpoint`` and move HEAD there.

        Always restores from the durable snapshot
        (``Sandbox.create(from_snapshot=...)``) rather than forking, so rewind
        works even after the producing sandbox died -- which is the entire point
        (you ran ``rm -rf`` and may have crashed the box). For instant in-session
        divergence while the producer is still alive, use :meth:`branch`.

        Rewind moves HEAD but does **not** delete history: it is like a
        non-destructive ``git reset --hard``. Subsequent checkpoints chain from
        ``checkpoint``.

        Args:
            checkpoint: A :class:`Checkpoint`, an id/prefix string, or ``None``
                for the current HEAD.
            kill_current: If ``True``, best-effort-kill the *old* HEAD sandbox
                first (failures are logged, not raised).
            metadata: Reserved for forward-compatibility; currently unused
                beyond being accepted so callers can pass it uniformly.

        Returns:
            The new live :class:`~pandastack.Sandbox`, now installed as
            :attr:`sandbox`.

        Raises:
            CheckpointNotFound: If ``checkpoint`` cannot be resolved, or is
                ``None`` with no HEAD set.
            RewindError: If the snapshot restore fails.
        """
        self._ensure_open()
        del metadata  # accepted for signature symmetry; no current use
        target = self._resolve_target(checkpoint)
        old = self.sandbox
        try:
            restored = self._sdk_restore(target)
        except CheckpointNotFound:  # pragma: no cover - defensive
            raise
        except Exception as exc:
            raise RewindError(
                f"failed to restore checkpoint {target.id} (snapshot {target.snapshot_id}): {exc}"
            ) from exc

        if kill_current and old is not None and old is not restored:
            self._safe_kill(old)

        self.sandbox = restored
        self.head = target
        self.store.set_head(self.name, target.id)
        logger.debug("rewound timeline %s to %s", self.name, target.id)
        return restored

    def branch(
        self,
        checkpoint: Checkpoint | str | None = None,
        n: int = 1,
        *,
        metadata: dict[str, str] | None = None,
    ) -> list[pandastack.Sandbox]:
        """Diverge ``n`` live forks from a checkpoint **without moving HEAD**.

        Fast path: when ``checkpoint`` is the current HEAD (or ``None``) **and**
        the live :attr:`sandbox` is the one that produced HEAD, the running VM is
        forked directly (~400ms) -- the 2GB DataFrame / running server survive in
        each fork. General path: restore one sandbox from the snapshot, then fork
        it ``n`` times.

        Fan-out: PandaStack caps ``fork_tree`` at :data:`FORK_TREE_MAX` (16), so
        for ``n > 16`` this loops in batches of <=16. The SDK is never called
        with a count above the cap.

        Args:
            checkpoint: A :class:`Checkpoint`, an id/prefix string, or ``None``
                for HEAD.
            n: Number of forks to produce. Must be ``>= 1``.
            metadata: Extra metadata merged into each fork's metadata (alongside
                ``{"branchpoint.parent": <cp.id>}``).

        Returns:
            A list of exactly ``n`` live sandboxes. :attr:`sandbox`/:attr:`head`
            are **not** mutated.

        Raises:
            BranchError: If ``n < 1`` or a fork fails.
            CheckpointNotFound: If ``checkpoint`` cannot be resolved.
        """
        self._ensure_open()
        if n < 1:
            raise BranchError(f"branch count must be >= 1, got {n}")

        target = self._resolve_target(checkpoint)
        fork_meta: Metadata = {"branchpoint.parent": target.id}
        if metadata:
            fork_meta.update(metadata)

        on_head = self.head is not None and target.id == self.head.id
        producing_sandbox_live = (
            on_head
            and self.sandbox is not None
            and self._is_alive(self.sandbox)
            and getattr(self.sandbox, "id", None) == target.source_sandbox_id
        )

        try:
            # When the producing sandbox is still alive we fan out from it
            # directly; otherwise restore an ephemeral source from the snapshot.
            source = self.sandbox if producing_sandbox_live else self._sdk_restore(target)
            return self._fan_out(source, n, fork_meta)
        except BranchError:
            raise
        except Exception as exc:
            raise BranchError(f"failed to branch from {target.id}: {exc}") from exc

    def _fan_out(
        self, source: pandastack.Sandbox, n: int, metadata: Metadata
    ) -> list[pandastack.Sandbox]:
        """Produce ``n`` forks of ``source``, batching to respect the cap.

        Uses ``fork()`` for a single fork and ``fork_tree(<=16)`` for batches,
        looping until ``n`` forks exist. Never passes a count above
        :data:`FORK_TREE_MAX` to the SDK.
        """
        forks: list[pandastack.Sandbox] = []
        remaining = n
        while remaining > 0:
            if remaining == 1:
                forks.append(self._sdk_fork(source, metadata))
                remaining -= 1
            else:
                batch = min(remaining, FORK_TREE_MAX)
                forks.extend(self._sdk_fork_tree(source, batch, metadata))
                remaining -= batch
        return forks[:n]

    def log(self, *, max_count: int | None = None) -> CheckpointDAG:
        """Return the checkpoint DAG for this timeline.

        Args:
            max_count: If set, truncate to the most recent ``max_count`` nodes
                along the HEAD lineage. Side branches still annotate but the
                primary list is capped.

        Returns:
            A freshly-projected :class:`CheckpointDAG` (the store is the source
            of truth; the DAG is a read-only view).
        """
        self._ensure_open()
        dag = self._dag()
        if max_count is None:
            return dag
        # Keep only the most recent max_count of the HEAD lineage plus their
        # immediate side-branch children (so render_log still annotates).
        head_id = dag.head_id
        if head_id is None:
            keep = list(dag.walk())[:max_count]
        else:
            keep = dag.ancestry(head_id)[:max_count]
        keep_ids = {cp.id for cp in keep}
        extra: list[Checkpoint] = []
        for cp in keep:
            for child in dag.children(cp.id):
                if child.id not in keep_ids:
                    extra.append(child)
        return CheckpointDAG([*keep, *extra], head=head_id)

    def diff(
        self,
        a: Checkpoint | str,
        b: Checkpoint | str,
        *,
        paths: Sequence[str] = DEFAULT_DIFF_PATHS,
        include_processes: bool = True,
    ) -> Diff:
        """Compute filesystem + process divergence between two checkpoints.

        Restores an **ephemeral** sandbox for each of ``a`` and ``b``, probes
        each via :mod:`branchpoint._introspect`, builds a structured
        :class:`~branchpoint.diff.Diff`, then best-effort-kills both ephemeral
        sandboxes (kill failures are logged, never raised -- the diff result
        still returns). This is a heavy op: two snapshot restores.

        Args:
            a: The "before" checkpoint (instance or id/prefix).
            b: The "after" checkpoint (instance or id/prefix).
            paths: Absolute guest roots to scan for the filesystem probe.
            include_processes: When ``False``, skip the process probe.

        Returns:
            The computed :class:`~branchpoint.diff.Diff`.

        Raises:
            CheckpointNotFound: If either ref cannot be resolved.
            RewindError: If restoring either ephemeral sandbox fails.
        """
        self._ensure_open()
        cp_a = self.get(a)
        cp_b = self.get(b)

        sa: pandastack.Sandbox | None = None
        sb: pandastack.Sandbox | None = None
        try:
            sa = self._restore_ephemeral(cp_a)
            sb = self._restore_ephemeral(cp_b)
            probe_a = _introspect.probe(sa, paths, include_processes=include_processes)
            probe_b = _introspect.probe(sb, paths, include_processes=include_processes)
            return build_diff(cp_a, cp_b, probe_a, probe_b)
        finally:
            for s in (sa, sb):
                if s is not None:
                    self._safe_kill(s)

    @translate_errors
    def _restore_ephemeral(self, cp: Checkpoint) -> pandastack.Sandbox:
        """Restore a short-lived sandbox tagged as a diff scratch VM."""
        try:
            return sdk().Sandbox.create(
                from_snapshot=cp.snapshot_id,
                template=cp.template,
                metadata={"branchpoint.diff": "ephemeral"},
            )
        except Exception as exc:
            raise RewindError(
                f"failed to restore ephemeral sandbox for diff at {cp.id}: {exc}"
            ) from exc

    # --------------------------------------------------------------- utility

    def get(self, ref: Checkpoint | str) -> Checkpoint:
        """Resolve a ref to a :class:`Checkpoint`.

        Accepts a ``Checkpoint`` (passed through after confirming it is known),
        a full id, or a unique id prefix. Symbolic refs (``HEAD``, ``HEAD~k``)
        are resolved by the CLI layer, not here.

        Args:
            ref: A checkpoint instance or id/prefix string.

        Returns:
            The resolved :class:`Checkpoint`.

        Raises:
            CheckpointNotFound: If the ref matches nothing or is ambiguous.
        """
        self._ensure_open()
        if isinstance(ref, Checkpoint):
            # Confirm it belongs to this timeline (by id) so callers can't smuggle
            # a foreign checkpoint into rewind/diff.
            return self.store.get(self.name, ref.id)
        return self._dag().get(ref)

    def checkout(self, checkpoint: Checkpoint | str) -> pandastack.Sandbox:
        """Restore a live sandbox at ``checkpoint`` (CLI ``checkout`` semantics).

        Behaves like :meth:`rewind` with ``kill_current=False``; phrased as
        "give me a live sandbox at this point". Like rewind, it moves HEAD and
        installs the restored sandbox as :attr:`sandbox`.

        Args:
            checkpoint: A checkpoint instance or id/prefix string (required --
                there is no default-to-HEAD here).

        Returns:
            The restored live sandbox.
        """
        return self.rewind(checkpoint, kill_current=False)

    def close(self, *, kill: bool = False) -> None:
        """Flush the store and optionally kill the HEAD sandbox. Idempotent.

        Args:
            kill: If ``True``, best-effort-kill :attr:`sandbox`.
        """
        if self._closed:
            return
        try:
            self.store.flush()
        finally:
            if kill and self.sandbox is not None:
                self._safe_kill(self.sandbox)
            self._closed = True

    def __enter__(self) -> Timeline:
        return self

    def __exit__(self, *exc: object) -> None:
        # Never kills the sandbox on context exit -- callers may want to keep the
        # live VM around after the `with` block. Use close(kill=True) explicitly.
        self.close(kill=False)

    def __repr__(self) -> str:
        head = self.head.id if self.head else None
        sid = getattr(self.sandbox, "id", None)
        return f"Timeline(name={self.name!r}, sandbox={sid!r}, head={head!r})"

    # ------------------------------------------------------------- internals

    def _dag(self) -> CheckpointDAG:
        """Project a fresh DAG from the store for this timeline."""
        return CheckpointDAG(self.store.all(self.name), head=self.store.head(self.name))

    def _resolve_target(self, checkpoint: Checkpoint | str | None) -> Checkpoint:
        """Resolve a rewind/branch target, defaulting to HEAD when ``None``."""
        if checkpoint is None:
            if self.head is None:
                raise CheckpointNotFound(
                    f"no HEAD on timeline {self.name!r}; nothing to rewind/branch to"
                )
            return self.head
        return self.get(checkpoint)

    def _ensure_open(self) -> None:
        """Guard against use after :meth:`close`."""
        if self._closed:
            raise RuntimeError("Timeline is closed")

    @staticmethod
    def _is_alive(sandbox: pandastack.Sandbox) -> bool:
        """Heuristic liveness check tolerant of fakes lacking ``status``."""
        status = getattr(sandbox, "status", None)
        if status is None:
            return True
        return str(status).lower() not in {"dead", "killed", "stopped", "terminated"}

    @staticmethod
    def _safe_kill(sandbox: pandastack.Sandbox) -> None:
        """Kill a sandbox, swallowing and logging any error.

        Used for old-HEAD teardown and ephemeral diff sandboxes, where a failure
        to clean up should never mask the primary result.
        """
        try:
            sandbox.kill()
        except Exception as exc:  # noqa: BLE001 - best-effort cleanup
            logger.warning(
                "best-effort kill of sandbox %s failed: %s",
                getattr(sandbox, "id", "?"),
                exc,
            )
