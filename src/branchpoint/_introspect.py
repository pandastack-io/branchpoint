"""Guest-side introspection probes built on ``sb.exec``.

The PandaStack SDK has no native diff, so branchpoint builds filesystem and
process snapshots by running deterministic, machine-parseable commands inside a
sandbox and parsing their stdout into structured Python.

Two stable probes are used (never human-formatted ``ls -l`` columns):

* **Filesystem**: ``find <path> -xdev -printf '%y\\t%s\\t%T@\\t%p\\n'`` -- one
  line per entry: type, size, mtime epoch, path. ``-xdev`` avoids descending
  into pseudo-filesystems; ``-printf`` is scriptable and recursive in one shot.
* **Processes**: ``ps -eo pid=,comm=,args=`` -- pid, short command, full args.

All probes tolerate non-zero exits (``check=False``) so a partially-readable
filesystem still yields a usable result.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ._pandastack import translate_errors

__all__ = [
    "FileEntry",
    "ProcessEntry",
    "Probe",
    "fs_probe_command",
    "ps_probe_command",
    "parse_find_output",
    "parse_ps_output",
    "probe",
]


@dataclass(frozen=True, slots=True)
class FileEntry:
    """A single filesystem entry observed by the ``find`` probe.

    Attributes:
        path: Absolute path of the entry.
        ftype: ``find``'s one-letter type (``f`` file, ``d`` dir, ``l`` symlink,
            etc.).
        size: Size in bytes.
        mtime: Modification time as a whole-second epoch integer.
    """

    path: str
    ftype: str
    size: int
    mtime: int

    @property
    def mtime_iso(self) -> str:
        """The mtime rendered as an ISO-8601 UTC string."""
        from datetime import datetime, timezone

        return (
            datetime.fromtimestamp(self.mtime, tz=timezone.utc)
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z")
        )


@dataclass(frozen=True, slots=True)
class ProcessEntry:
    """A single process observed by the ``ps`` probe.

    Attributes:
        pid: Process id (representative; PIDs are renumbered across restores).
        comm: Short command name (``comm``).
        args: Full command line (``args``).
    """

    pid: int
    comm: str
    args: str

    @property
    def signature(self) -> str:
        """A restore-stable identity for the process.

        Diffing on ``(comm, normalized-args)`` rather than PID prevents a
        restored VM's renumbered PIDs from appearing as wholesale churn. Args
        are whitespace-normalised so cosmetic spacing differences don't matter.
        """
        norm_args = " ".join(self.args.split())
        return f"{self.comm}\x00{norm_args}"


@dataclass(frozen=True, slots=True)
class Probe:
    """Structured result of probing one sandbox.

    Attributes:
        files: Mapping of absolute path -> :class:`FileEntry`.
        processes: Mapping of process :attr:`~ProcessEntry.signature` ->
            :class:`ProcessEntry` (one representative per signature).
        paths_scanned: The filesystem roots that were scanned.
    """

    files: dict[str, FileEntry] = field(default_factory=dict)
    processes: dict[str, ProcessEntry] = field(default_factory=dict)
    paths_scanned: tuple[str, ...] = ()


def fs_probe_command(path: str) -> str:
    """Return the ``find`` command line that probes a single ``path``.

    Args:
        path: Absolute guest path to scan.

    Returns:
        A shell command emitting ``type\\tsize\\tmtime\\tpath`` lines, with
        errors suppressed so unreadable subtrees don't fail the whole probe.
    """
    # %T@ yields a float epoch; we floor it on parse. Quote the path defensively.
    quoted = _shell_quote(path)
    return f"find {quoted} -xdev -printf '%y\\t%s\\t%T@\\t%p\\n' 2>/dev/null"


def ps_probe_command() -> str:
    """Return the ``ps`` command line for the process probe.

    Returns:
        ``ps -eo pid=,comm=,args=`` with errors suppressed. The trailing ``=``
        on each field strips the header, giving clean, parseable rows.
    """
    return "ps -eo pid=,comm=,args= 2>/dev/null"


def _shell_quote(value: str) -> str:
    """Single-quote a value for safe embedding in a ``sh -c`` command."""
    return "'" + value.replace("'", "'\\''") + "'"


def parse_find_output(stdout: str) -> dict[str, FileEntry]:
    """Parse ``find -printf`` output into a path -> :class:`FileEntry` map.

    Malformed or short lines are skipped defensively (a partial filesystem read
    should never crash the differ). The float mtime is floored to whole seconds.

    Args:
        stdout: Raw stdout of :func:`fs_probe_command`.

    Returns:
        Mapping keyed by absolute path. Later duplicate paths overwrite earlier.
    """
    out: dict[str, FileEntry] = {}
    for line in stdout.splitlines():
        if not line:
            continue
        parts = line.split("\t", 3)
        if len(parts) != 4:
            continue
        ftype, size_s, mtime_s, path = parts
        if not path:
            continue
        try:
            size = int(size_s)
        except ValueError:
            size = 0
        try:
            mtime = int(float(mtime_s))
        except ValueError:
            mtime = 0
        out[path] = FileEntry(path=path, ftype=ftype, size=size, mtime=mtime)
    return out


def parse_ps_output(stdout: str) -> dict[str, ProcessEntry]:
    """Parse ``ps -eo pid=,comm=,args=`` output into a signature -> entry map.

    Keyed by :attr:`ProcessEntry.signature` so renumbered PIDs across a restore
    collapse to one representative entry per command signature.

    Args:
        stdout: Raw stdout of :func:`ps_probe_command`.

    Returns:
        Mapping keyed by process signature.
    """
    out: dict[str, ProcessEntry] = {}
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        # Format: "<pid> <comm> <args...>" with the pid first, then comm, then
        # the rest as args. Split off pid, then comm, keeping args intact.
        head, _, rest = line.partition(" ")
        try:
            pid = int(head)
        except ValueError:
            continue
        rest = rest.strip()
        if not rest:
            comm, args = "", ""
        else:
            comm, _, tail = rest.partition(" ")
            args = tail.strip() or comm
        entry = ProcessEntry(pid=pid, comm=comm, args=args)
        out.setdefault(entry.signature, entry)
    return out


@translate_errors
def probe(
    sandbox: Any,
    paths: Sequence[str],
    *,
    include_processes: bool = True,
    timeout_seconds: float | None = 30.0,
) -> Probe:
    """Run the filesystem (and optionally process) probes inside ``sandbox``.

    Each filesystem root is probed independently and merged, so one unreadable
    root doesn't lose the others. All commands run with ``check=False`` and
    tolerate non-zero exits.

    Args:
        sandbox: A PandaStack ``Sandbox`` (or test fake) exposing
            ``exec(cmd, timeout_seconds=..., check=...) -> ExecResult`` where
            ``ExecResult`` has a ``.stdout`` attribute.
        paths: Absolute guest paths to scan for the filesystem probe.
        include_processes: When ``False``, skip the ``ps`` probe.
        timeout_seconds: Per-command timeout passed to ``exec``.

    Returns:
        A populated :class:`Probe`.

    Raises:
        SandboxLost / SDKError: Translated from SDK exceptions by
            :func:`~branchpoint._pandastack.translate_errors`.
    """
    files: dict[str, FileEntry] = {}
    for path in paths:
        result = sandbox.exec(fs_probe_command(path), timeout_seconds=timeout_seconds, check=False)
        files.update(parse_find_output(_stdout(result)))

    processes: dict[str, ProcessEntry] = {}
    if include_processes:
        result = sandbox.exec(ps_probe_command(), timeout_seconds=timeout_seconds, check=False)
        processes = parse_ps_output(_stdout(result))

    return Probe(files=files, processes=processes, paths_scanned=tuple(paths))


def _stdout(result: Any) -> str:
    """Extract stdout from an ``ExecResult``-shaped object, tolerating ``None``."""
    value = getattr(result, "stdout", "") or ""
    return value if isinstance(value, str) else str(value)
