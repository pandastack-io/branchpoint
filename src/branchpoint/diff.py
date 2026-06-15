"""Structured filesystem + process divergence between two checkpoints.

The diff *value types* (:class:`FileChange`, :class:`ProcessChange`,
:class:`FilesystemDiff`, :class:`ProcessDiff`, :class:`Diff`) and the pure
diffing functions live here; they operate on the structured probe output from
:mod:`branchpoint._introspect`. The actual sandbox restore/probe/kill
orchestration lives in :meth:`Timeline.diff` -- this module is the unit-tested,
side-effect-free core.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ._introspect import FileEntry, Probe, ProcessEntry
from .checkpoint import Checkpoint
from .types import ChangeKind, ProcessKind

__all__ = [
    "FileChange",
    "ProcessChange",
    "FilesystemDiff",
    "ProcessDiff",
    "Diff",
    "diff_filesystems",
    "diff_processes",
    "build_diff",
]


@dataclass(frozen=True, slots=True)
class FileChange:
    """One file-level difference between checkpoints A and B.

    Attributes:
        path: Absolute path of the entry.
        kind: ``"added"`` (in B not A), ``"removed"`` (in A not B), or
            ``"modified"`` (size or mtime differ).
        size_a: Bytes in A, or ``None`` if absent in A.
        size_b: Bytes in B, or ``None`` if absent in B.
        mtime_a: ISO-8601 mtime in A, or ``None``.
        mtime_b: ISO-8601 mtime in B, or ``None``.
    """

    path: str
    kind: ChangeKind
    size_a: int | None
    size_b: int | None
    mtime_a: str | None
    mtime_b: str | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dict (used by ``--json`` CLI output)."""
        return {
            "path": self.path,
            "kind": self.kind,
            "size_a": self.size_a,
            "size_b": self.size_b,
            "mtime_a": self.mtime_a,
            "mtime_b": self.mtime_b,
        }


@dataclass(frozen=True, slots=True)
class ProcessChange:
    """One process-level difference between checkpoints A and B.

    Attributes:
        kind: ``"started"`` (running in B not A) or ``"stopped"`` (in A not B).
        pid: Representative PID (renumbered across restores; informational).
        command: Full command line of the process.
    """

    kind: ProcessKind
    pid: int
    command: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dict."""
        return {"kind": self.kind, "pid": self.pid, "command": self.command}


@dataclass(frozen=True, slots=True)
class FilesystemDiff:
    """All filesystem changes between two checkpoints.

    Attributes:
        paths_scanned: The roots scanned in both checkpoints.
        changes: All file changes, sorted by path.
    """

    paths_scanned: tuple[str, ...]
    changes: tuple[FileChange, ...]

    @property
    def added(self) -> list[FileChange]:
        """Files present only in B."""
        return [c for c in self.changes if c.kind == "added"]

    @property
    def removed(self) -> list[FileChange]:
        """Files present only in A."""
        return [c for c in self.changes if c.kind == "removed"]

    @property
    def modified(self) -> list[FileChange]:
        """Files present in both but differing in size or mtime."""
        return [c for c in self.changes if c.kind == "modified"]

    def is_empty(self) -> bool:
        """``True`` if there are no filesystem changes."""
        return not self.changes


@dataclass(frozen=True, slots=True)
class ProcessDiff:
    """All process changes between two checkpoints.

    Attributes:
        changes: All process changes, sorted by command.
    """

    changes: tuple[ProcessChange, ...]

    @property
    def started(self) -> list[ProcessChange]:
        """Processes running in B but not A."""
        return [c for c in self.changes if c.kind == "started"]

    @property
    def stopped(self) -> list[ProcessChange]:
        """Processes running in A but not B."""
        return [c for c in self.changes if c.kind == "stopped"]

    def is_empty(self) -> bool:
        """``True`` if there are no process changes."""
        return not self.changes


@dataclass(frozen=True, slots=True)
class Diff:
    """The full divergence between two checkpoints.

    Attributes:
        a: The "before" checkpoint.
        b: The "after" checkpoint.
        filesystem: Filesystem-level changes.
        process: Process-level changes.
    """

    a: Checkpoint
    b: Checkpoint
    filesystem: FilesystemDiff
    process: ProcessDiff

    def is_empty(self) -> bool:
        """``True`` if neither the filesystem nor processes diverged."""
        return self.filesystem.is_empty() and self.process.is_empty()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the whole diff to a JSON-safe dict (``--json`` output)."""
        return {
            "a": self.a.id,
            "b": self.b.id,
            "filesystem": {
                "paths_scanned": list(self.filesystem.paths_scanned),
                "changes": [c.to_dict() for c in self.filesystem.changes],
            },
            "process": {"changes": [c.to_dict() for c in self.process.changes]},
        }

    def render(self, *, color: bool = False) -> str:
        """Render a ``git diff``-ish text block.

        Args:
            color: When ``True``, colourise added/removed/modified markers with
                ANSI codes (green/red/yellow). The CLI wires this from the TTY /
                ``NO_COLOR`` state; the library default is plain text.

        Returns:
            A multi-line summary. When nothing diverged, a single
            ``"no differences"`` line.
        """
        if self.is_empty():
            return f"diff {self.a.short}..{self.b.short}: no differences"

        def paint(text: str, code: str) -> str:
            return f"\x1b[{code}m{text}\x1b[0m" if color else text

        lines: list[str] = [f"diff {self.a.short}..{self.b.short}"]

        fs = self.filesystem
        if not fs.is_empty():
            lines.append(
                f"--- filesystem ({len(fs.added)} added, "
                f"{len(fs.removed)} removed, {len(fs.modified)} modified)"
            )
            for c in fs.added:
                size = f" ({c.size_b}B)" if c.size_b is not None else ""
                lines.append(paint(f"  + {c.path}{size}", "32"))
            for c in fs.removed:
                size = f" ({c.size_a}B)" if c.size_a is not None else ""
                lines.append(paint(f"  - {c.path}{size}", "31"))
            for c in fs.modified:
                lines.append(
                    paint(
                        f"  ~ {c.path} ({c.size_a}B -> {c.size_b}B)",
                        "33",
                    )
                )

        proc = self.process
        if not proc.is_empty():
            lines.append(
                f"--- processes ({len(proc.started)} started, {len(proc.stopped)} stopped)"
            )
            for p in proc.started:
                lines.append(paint(f"  + [{p.pid}] {p.command}", "32"))
            for p in proc.stopped:
                lines.append(paint(f"  - [{p.pid}] {p.command}", "31"))

        return "\n".join(lines)


# --------------------------------------------------------------------- differs


def diff_filesystems(
    a: dict[str, FileEntry],
    b: dict[str, FileEntry],
    *,
    paths_scanned: tuple[str, ...],
) -> FilesystemDiff:
    """Compute the filesystem diff between two path -> :class:`FileEntry` maps.

    Classification:

    * in ``b`` not ``a`` -> ``added``
    * in ``a`` not ``b`` -> ``removed``
    * in both but differing size **or** mtime -> ``modified``
    * identical size and mtime -> not reported

    Args:
        a: Filesystem entries of checkpoint A.
        b: Filesystem entries of checkpoint B.
        paths_scanned: The roots that were probed (for provenance).

    Returns:
        A :class:`FilesystemDiff` with changes sorted by path.
    """
    changes: list[FileChange] = []
    all_paths = set(a) | set(b)
    for path in sorted(all_paths):
        ea = a.get(path)
        eb = b.get(path)
        if ea is None and eb is not None:
            changes.append(
                FileChange(
                    path=path,
                    kind="added",
                    size_a=None,
                    size_b=eb.size,
                    mtime_a=None,
                    mtime_b=eb.mtime_iso,
                )
            )
        elif ea is not None and eb is None:
            changes.append(
                FileChange(
                    path=path,
                    kind="removed",
                    size_a=ea.size,
                    size_b=None,
                    mtime_a=ea.mtime_iso,
                    mtime_b=None,
                )
            )
        elif ea is not None and eb is not None and (ea.size != eb.size or ea.mtime != eb.mtime):
            changes.append(
                FileChange(
                    path=path,
                    kind="modified",
                    size_a=ea.size,
                    size_b=eb.size,
                    mtime_a=ea.mtime_iso,
                    mtime_b=eb.mtime_iso,
                )
            )
    return FilesystemDiff(paths_scanned=paths_scanned, changes=tuple(changes))


def diff_processes(
    a: dict[str, ProcessEntry],
    b: dict[str, ProcessEntry],
) -> ProcessDiff:
    """Compute the process diff between two signature -> :class:`ProcessEntry` maps.

    Diffing is by process *signature* (command + normalized args), not PID, so a
    restored VM's renumbered PIDs don't show as churn. A signature in ``b`` but
    not ``a`` is ``started``; in ``a`` but not ``b`` is ``stopped``.

    Args:
        a: Process entries of checkpoint A, keyed by signature.
        b: Process entries of checkpoint B, keyed by signature.

    Returns:
        A :class:`ProcessDiff` with changes sorted by command then PID.
    """
    changes: list[ProcessChange] = []
    for sig in b.keys() - a.keys():
        p = b[sig]
        changes.append(ProcessChange(kind="started", pid=p.pid, command=p.args))
    for sig in a.keys() - b.keys():
        p = a[sig]
        changes.append(ProcessChange(kind="stopped", pid=p.pid, command=p.args))
    changes.sort(key=lambda c: (c.command, c.pid))
    return ProcessDiff(changes=tuple(changes))


def build_diff(a: Checkpoint, b: Checkpoint, probe_a: Probe, probe_b: Probe) -> Diff:
    """Assemble a :class:`Diff` from two checkpoints and their probes.

    The union of both probes' scanned paths is recorded so the diff is honest
    about coverage even if the two probes scanned slightly different roots.

    Args:
        a: The "before" checkpoint.
        b: The "after" checkpoint.
        probe_a: Structured probe of A.
        probe_b: Structured probe of B.

    Returns:
        The combined filesystem + process :class:`Diff`.
    """
    paths = tuple(dict.fromkeys((*probe_a.paths_scanned, *probe_b.paths_scanned)))
    fs = diff_filesystems(probe_a.files, probe_b.files, paths_scanned=paths)
    proc = diff_processes(probe_a.processes, probe_b.processes)
    return Diff(a=a, b=b, filesystem=fs, process=proc)
