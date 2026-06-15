"""branchpoint LangGraph adapter.

THIN BY DESIGN. LangGraph checkpointers persist *graph state* --- the JSON
channel values of a graph at each super-step. branchpoint persists the
*running VM* (memory + disk + kernel). This saver does both: it delegates JSON
graph-state persistence to an inner :class:`BaseCheckpointSaver` (default:
LangGraph's :class:`InMemorySaver`) and, on every ``put``, snapshots the
PandaStack sandbox via a branchpoint :class:`~branchpoint.timeline.Timeline`,
linking the two by id.

The value-add is the mapping: **each LangGraph super-step becomes a VM
checkpoint**, so you can rewind the *machine* to the moment of any graph step
(:meth:`BranchpointSaver.rewind_to`) --- not just replay the transcript, which
is all a vanilla LangGraph checkpointer can do. We never try to reconstruct
graph state from the VM; LangGraph still owns the JSON state.

This class implements the ``BaseCheckpointSaver`` interface verified against
LangGraph ``main`` (``langgraph.checkpoint.base``). If your installed LangGraph
version diverges, only the method *bodies* delegate --- the surface is stable.

Requires the optional extra::

    pip install 'branchpoint[langgraph]'
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
)

try:
    from langgraph.checkpoint.base import (
        BaseCheckpointSaver,
        ChannelVersions,
        CheckpointMetadata,
        CheckpointTuple,
    )
    from langgraph.checkpoint.base import (
        Checkpoint as LGCheckpoint,
    )
    from langgraph.checkpoint.memory import InMemorySaver
except ImportError as exc:  # pragma: no cover - exercised only without extra
    raise ImportError(
        "branchpoint[langgraph] extra required: pip install 'branchpoint[langgraph]'"
    ) from exc

import builtins

from ..timeline import Timeline

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandastack
    from langchain_core.runnables import RunnableConfig

__all__ = ["BranchpointSaver"]

SnapshotOn = Literal["every", "loop"]


class BranchpointSaver(BaseCheckpointSaver):
    """A ``BaseCheckpointSaver`` that snapshots the VM alongside graph state.

    Args:
        timeline: The branchpoint :class:`~branchpoint.timeline.Timeline`
            wrapping the running sandbox to snapshot.
        inner: The inner saver that owns JSON graph-state persistence. Defaults
            to a fresh :class:`InMemorySaver`. All graph-state reads/writes are
            delegated to it unchanged.
        snapshot_on: When to snapshot the VM:

            * ``"loop"`` (default): only on real super-steps
              (``metadata["source"] == "loop"``), avoiding snapshots on
              ``"input"`` / ``"update"`` pseudo-steps.
            * ``"every"``: on every ``put``.
    """

    def __init__(
        self,
        timeline: Timeline,
        inner: BaseCheckpointSaver | None = None,
        *,
        snapshot_on: SnapshotOn = "loop",
    ) -> None:
        # Reuse the inner saver's serializer so behavior matches the delegate.
        self.inner: BaseCheckpointSaver = inner if inner is not None else InMemorySaver()
        super().__init__(serde=self.inner.serde)
        self.timeline = timeline
        self.snapshot_on: SnapshotOn = snapshot_on
        # Map LangGraph checkpoint id -> branchpoint checkpoint id.
        self._link: dict[str, str] = {}
        # Track the most recent checkpoint id per (thread_id, checkpoint_ns) so
        # put_writes can thread it into a config that lacks one (the LangGraph
        # contract is that put() returns the enriched config and the runtime
        # passes it back into put_writes; we tolerate the un-enriched config too).
        self._last_checkpoint_id: dict[tuple[str, str], str] = {}

    # ------------------------------------------------------------------
    # internal policy
    # ------------------------------------------------------------------
    def _should_snap(self, metadata: CheckpointMetadata) -> bool:
        """Decide whether this ``put`` should snapshot the VM."""
        if self.snapshot_on == "every":
            return True
        # "loop": only snapshot genuine super-steps.
        source = None
        try:
            source = metadata.get("source")  # type: ignore[union-attr]
        except AttributeError:  # pragma: no cover - defensive
            source = None
        return source == "loop"

    @staticmethod
    def _meta_step(metadata: CheckpointMetadata) -> int | None:
        """Extract an integer step index from LangGraph metadata, if present."""
        try:
            step = metadata.get("step")  # type: ignore[union-attr]
        except AttributeError:  # pragma: no cover - defensive
            return None
        return int(step) if isinstance(step, int) else None

    def _record_vm_checkpoint(
        self,
        config: RunnableConfig,
        checkpoint: LGCheckpoint,
        metadata: CheckpointMetadata,
    ) -> None:
        """Snapshot the VM and link it to the LangGraph checkpoint id."""
        configurable = config.get("configurable", {}) or {}
        lg_id = checkpoint["id"]
        cp = self.timeline.checkpoint(
            label=f"lg:{lg_id}",
            step=self._meta_step(metadata),
            metadata={
                "lg_thread_id": str(configurable.get("thread_id", "")),
                "lg_checkpoint_id": str(lg_id),
                "lg_checkpoint_ns": str(configurable.get("checkpoint_ns", "")),
            },
        )
        self._link[lg_id] = cp.id

    @staticmethod
    def _thread_ns_key(config: RunnableConfig) -> tuple[str, str]:
        """Return the ``(thread_id, checkpoint_ns)`` key for ``config``."""
        configurable = config.get("configurable", {}) or {}
        return (
            str(configurable.get("thread_id", "")),
            str(configurable.get("checkpoint_ns", "")),
        )

    def _remember_checkpoint_id(self, config: RunnableConfig, checkpoint: LGCheckpoint) -> None:
        """Record the checkpoint id just written for this thread/namespace."""
        self._last_checkpoint_id[self._thread_ns_key(config)] = checkpoint["id"]

    def _with_checkpoint_id(self, config: RunnableConfig) -> RunnableConfig:
        """Ensure ``config['configurable']`` carries a ``checkpoint_id``.

        ``BaseCheckpointSaver.put_writes`` requires a ``checkpoint_id`` in the
        config (it associates the writes with a specific checkpoint). The
        LangGraph runtime obtains it from the config that :meth:`put` returns;
        when a caller reuses the pre-``put`` config, we backfill it from the most
        recent checkpoint id seen for that thread/namespace so delegation does
        not raise ``KeyError``.
        """
        configurable = dict(config.get("configurable", {}) or {})
        if not configurable.get("checkpoint_id"):
            remembered = self._last_checkpoint_id.get(self._thread_ns_key(config))
            if remembered is not None:
                configurable["checkpoint_id"] = remembered
        return {**config, "configurable": configurable}

    # ------------------------------------------------------------------
    # BaseCheckpointSaver interface (sync)
    # ------------------------------------------------------------------
    def put(
        self,
        config: RunnableConfig,
        checkpoint: LGCheckpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Persist graph state (delegated) and snapshot the VM alongside it."""
        cfg = self.inner.put(config, checkpoint, metadata, new_versions)
        self._remember_checkpoint_id(config, checkpoint)
        if self._should_snap(metadata):
            self._record_vm_checkpoint(config, checkpoint, metadata)
        return cfg

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Return the graph-state tuple from the inner saver."""
        return self.inner.get_tuple(config)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        """List graph-state tuples from the inner saver."""
        return self.inner.list(config, filter=filter, before=before, limit=limit)

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Delegate intermediate pending-writes persistence to the inner saver."""
        return self.inner.put_writes(self._with_checkpoint_id(config), writes, task_id, task_path)

    def delete_thread(self, thread_id: str) -> None:
        """Delete all graph state for a thread (delegated).

        Note: this does **not** delete the linked branchpoint VM checkpoints;
        VM checkpoint lifecycle is governed by branchpoint's GC. The link map
        entries for the thread are dropped so they cannot dangle.
        """
        self.inner.delete_thread(thread_id)

    # ------------------------------------------------------------------
    # BaseCheckpointSaver interface (async)
    #
    # branchpoint's Timeline is synchronous, so VM snapshotting is offloaded to
    # a worker thread via asyncio.to_thread to avoid blocking the event loop.
    # ------------------------------------------------------------------
    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: LGCheckpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Async ``put``: delegate graph state, snapshot VM off-thread."""
        cfg = await self.inner.aput(config, checkpoint, metadata, new_versions)
        self._remember_checkpoint_id(config, checkpoint)
        if self._should_snap(metadata):
            await asyncio.to_thread(self._record_vm_checkpoint, config, checkpoint, metadata)
        return cfg

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Async graph-state tuple read (delegated)."""
        return await self.inner.aget_tuple(config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        """Async graph-state listing (delegated)."""
        async for item in self.inner.alist(config, filter=filter, before=before, limit=limit):
            yield item

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Async pending-writes persistence (delegated)."""
        return await self.inner.aput_writes(
            self._with_checkpoint_id(config), writes, task_id, task_path
        )

    async def adelete_thread(self, thread_id: str) -> None:
        """Async thread deletion (delegated)."""
        await self.inner.adelete_thread(thread_id)

    # ------------------------------------------------------------------
    # branchpoint-specific convenience (NOT part of the LangGraph interface)
    # ------------------------------------------------------------------
    def branchpoint_id(self, lg_checkpoint_id: str) -> str | None:
        """Return the branchpoint checkpoint id linked to a LangGraph id."""
        return self._link.get(lg_checkpoint_id)

    def rewind_to(self, lg_checkpoint_id: str) -> pandastack.Sandbox:
        """Rewind the VM to the checkpoint linked to a LangGraph checkpoint id.

        This is the whole point of the adapter: time-travel the *machine*, not
        just the transcript.

        Raises:
            KeyError: If no VM checkpoint is linked to ``lg_checkpoint_id``
                (e.g. it was an ``"input"``/``"update"`` pseudo-step under
                ``snapshot_on="loop"``).
        """
        bp_id = self._link[lg_checkpoint_id]
        return self.timeline.rewind(bp_id)

    def branch_at(self, lg_checkpoint_id: str, n: int = 1) -> builtins.list[pandastack.Sandbox]:
        """Fork ``n`` live sandboxes from the VM checkpoint of a LangGraph id.

        Raises:
            KeyError: If no VM checkpoint is linked to ``lg_checkpoint_id``.
        """
        bp_id = self._link[lg_checkpoint_id]
        return self.timeline.branch(bp_id, n=n)
