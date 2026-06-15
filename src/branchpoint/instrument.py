"""Instrumentation helpers for auto-checkpointing an agent loop.

These are *pure wrappers* over :meth:`branchpoint.timeline.Timeline.checkpoint`.
They own only two things: the monotonically increasing step counter and the
labeling policy. They make **no** PandaStack SDK calls of their own --- every
VM snapshot goes through the timeline's public ``checkpoint`` verb.

Two forms are provided:

* :func:`autocheckpoint` --- a decorator that wraps a single agent-step
  function so the timeline is checkpointed *after* each invocation (so you can
  always rewind to the state immediately *after* step ``k``).
* :func:`checkpoint_each` --- a context manager that yields a
  :class:`StepRecorder` for manual loops where you want to checkpoint at
  explicit points.

Example::

    from branchpoint import Timeline, autocheckpoint

    tl = Timeline.create("code-interpreter")

    @autocheckpoint(tl, label=lambda task: f"ran {task!r}", every=1)
    def step(task):
        tl.sandbox.exec(f"python run.py {task}")

    for t in tasks:
        step(t)

or with the context manager::

    from branchpoint import checkpoint_each

    with checkpoint_each(tl) as rec:
        for i, task in enumerate(tasks):
            run(task)
            rec.checkpoint(label=f"task {i}")
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    TypeVar,
    cast,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .checkpoint import Checkpoint
    from .timeline import Timeline

__all__ = ["autocheckpoint", "checkpoint_each", "StepRecorder"]

F = TypeVar("F", bound=Callable[..., Any])

# Label may be a literal format string or a callable receiving the step's args.
LabelSpec = str | Callable[..., str]
OnError = Literal["checkpoint", "skip", "raise"]


def _resolve_label(
    label: LabelSpec,
    step: int,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> str:
    """Resolve a :data:`LabelSpec` into a concrete string.

    A callable receives the *same* positional/keyword args as the wrapped step
    function. A string is used verbatim (it is **not** ``str.format``-expanded
    against the args --- callers wanting interpolation should pass a callable,
    which keeps the behavior unambiguous and avoids accidental ``KeyError`` on
    a brace in a user label).
    """
    if callable(label):
        try:
            return str(label(*args, **kwargs))
        except Exception:  # noqa: BLE001 - never let labeling break the step
            return f"step {step}"
    return label


def autocheckpoint(
    timeline: Timeline,
    *,
    label: LabelSpec = "step",
    every: int = 1,
    on_error: OnError = "checkpoint",
) -> Callable[[F], F]:
    """Decorator: auto-checkpoint ``timeline`` after each wrapped call.

    The wrapped function is treated as *one agent step*. After it returns, the
    timeline's live sandbox is checkpointed so you can rewind to the state
    *after* that step. A monotonically increasing ``step`` index (starting at
    ``0``) is recorded on every :class:`~branchpoint.checkpoint.Checkpoint`.

    Args:
        timeline: The :class:`~branchpoint.timeline.Timeline` to checkpoint.
        label: A label for each checkpoint. May be a literal string or a
            callable receiving the same arguments as the wrapped function and
            returning the label string.
        every: Checkpoint only on every ``every``-th invocation (the step
            counter still increments every call; checkpoints are taken when
            ``step % every == 0``, i.e. on calls 0, ``every``, ``2*every`` ...).
            Must be ``>= 1``.
        on_error: Behavior when the wrapped step raises:

            * ``"checkpoint"`` (default): snapshot the pre-explosion state
              (so you can rewind to just-after the failing step's side
              effects), then re-raise the original exception.
            * ``"skip"``: do not checkpoint; re-raise.
            * ``"raise"``: do not checkpoint; re-raise (alias of ``skip`` kept
              for explicitness of intent in user code).

    Returns:
        A decorator preserving the wrapped function's signature.

    Raises:
        ValueError: If ``every < 1`` or ``on_error`` is not a known value.
    """
    if every < 1:
        raise ValueError(f"every must be >= 1, got {every}")
    if on_error not in ("checkpoint", "skip", "raise"):
        raise ValueError(f"on_error must be 'checkpoint', 'skip', or 'raise', got {on_error!r}")

    def decorator(fn: F) -> F:
        # Per-decorated-function step counter (closure state).
        counter = {"step": 0}

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            step = counter["step"]
            counter["step"] = step + 1
            should_checkpoint = (step % every) == 0
            try:
                result = fn(*args, **kwargs)
            except Exception:
                if on_error == "checkpoint":
                    lbl = _resolve_label(label, step, args, kwargs)
                    # Best-effort: never let a checkpoint failure mask the
                    # original error that the user actually cares about.
                    with suppress(Exception):
                        timeline.checkpoint(
                            label=f"{lbl} (errored)",
                            step=step,
                            metadata={"branchpoint.on_error": "true"},
                        )
                raise
            if should_checkpoint:
                lbl = _resolve_label(label, step, args, kwargs)
                timeline.checkpoint(label=lbl, step=step)
            return result

        return cast(F, wrapper)

    return decorator


class StepRecorder:
    """Yielded by :func:`checkpoint_each`; records checkpoints in a loop.

    The recorder owns an auto-incrementing step index. Each call to
    :meth:`checkpoint` snapshots the timeline's sandbox with the next step
    index and returns the created :class:`~branchpoint.checkpoint.Checkpoint`.
    """

    __slots__ = ("_timeline", "_default_label", "_step")

    def __init__(self, timeline: Timeline, default_label: str) -> None:
        self._timeline = timeline
        self._default_label = default_label
        self._step = 0

    @property
    def step(self) -> int:
        """The index that the *next* :meth:`checkpoint` call will record."""
        return self._step

    def checkpoint(
        self,
        *,
        label: str | None = None,
        metadata: dict[str, str] | None = None,
    ) -> Checkpoint:
        """Checkpoint the timeline at the current step, then advance the index.

        Args:
            label: Optional override of the default label. When omitted, the
                default label passed to :func:`checkpoint_each` is used,
                suffixed with the step index.
            metadata: Optional extra metadata to attach to the checkpoint.

        Returns:
            The created :class:`~branchpoint.checkpoint.Checkpoint`.
        """
        step = self._step
        lbl = label if label is not None else f"{self._default_label} {step}"
        cp = self._timeline.checkpoint(label=lbl, step=step, metadata=metadata)
        self._step = step + 1
        return cp


@contextmanager
def checkpoint_each(
    timeline: Timeline,
    *,
    label: str = "step",
) -> Iterator[StepRecorder]:
    """Context manager form of auto-checkpointing for manual loops.

    Yields a :class:`StepRecorder` whose :meth:`~StepRecorder.checkpoint`
    method snapshots the timeline's sandbox with a monotonically increasing
    step index.

    Example::

        with checkpoint_each(tl, label="task") as rec:
            for task in tasks:
                run(task)
                rec.checkpoint()   # labels: "task 0", "task 1", ...

    Args:
        timeline: The timeline to checkpoint.
        label: Default label prefix; each checkpoint is labeled
            ``"{label} {step}"`` unless a per-call label is given.

    Yields:
        A :class:`StepRecorder`.
    """
    recorder = StepRecorder(timeline, label)
    yield recorder
