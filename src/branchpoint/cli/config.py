"""CLI configuration resolution.

Resolves, from argparse namespace + environment, the things every command
needs:

* the store path (``--store`` > ``$BRANCHPOINT_HOME/store.json`` default),
* the timeline name (``--timeline`` > ``$BRANCHPOINT_TIMELINE`` > ``"main"``),
* whether color should be emitted (``--no-color`` / ``$NO_COLOR`` / TTY check),
* the "active sandbox id" cache (so successive CLI invocations know which live
  sandbox HEAD currently points at), and
* ref resolution including the git-style ``HEAD`` and ``HEAD~k`` syntax.

No PandaStack calls happen here --- this module is pure local config + DAG
resolution and is fully unit-testable offline.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ..checkpoint import Checkpoint
from ..dag import CheckpointDAG
from ..errors import CheckpointNotFound
from ..store import JSONStore, default_store_path

__all__ = [
    "CLIConfig",
    "resolve_config",
    "resolve_ref",
    "branchpoint_home",
    "active_sandbox_path",
    "read_active_sandbox",
    "write_active_sandbox",
]

_HEAD_RE = re.compile(r"^HEAD(?:~(\d+))?$")
_DURATION_RE = re.compile(r"(\d+)\s*([smhdw])", re.IGNORECASE)
_DURATION_UNITS = {
    "s": 1,
    "m": 60,
    "h": 3600,
    "d": 86400,
    "w": 604800,
}


def branchpoint_home() -> Path:
    """Return the branchpoint home directory.

    Honors ``$BRANCHPOINT_HOME``; defaults to ``~/.branchpoint``.
    """
    env = os.environ.get("BRANCHPOINT_HOME")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".branchpoint"


def active_sandbox_path() -> Path:
    """Path to the JSON file caching the active sandbox id per timeline."""
    return branchpoint_home() / "active.json"


def read_active_sandbox(timeline: str, *, path: Path | None = None) -> str | None:
    """Return the cached active sandbox id for ``timeline``, or ``None``.

    The cache is a best-effort convenience; any read error yields ``None``
    rather than raising (the CLI degrades to creating fresh sandboxes).
    """
    p = path or active_sandbox_path()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    val = data.get(timeline)
    return val if isinstance(val, str) else None


def write_active_sandbox(
    timeline: str,
    sandbox_id: str | None,
    *,
    path: Path | None = None,
) -> None:
    """Persist the active sandbox id for ``timeline`` (atomic write).

    Passing ``sandbox_id=None`` clears the entry for that timeline. Failures
    are swallowed --- the cache is advisory.
    """
    p = path or active_sandbox_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        data: dict[str, str] = {}
        if p.exists():
            try:
                loaded = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = {k: v for k, v in loaded.items() if isinstance(v, str)}
            except ValueError:
                data = {}
        if sandbox_id is None:
            data.pop(timeline, None)
        else:
            data[timeline] = sandbox_id
        fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=".active-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            os.replace(tmp, p)
        finally:
            if os.path.exists(tmp):
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
    except OSError:
        pass


def should_use_color(args: argparse.Namespace) -> bool:
    """Decide whether to emit ANSI color for this invocation.

    Disabled when ``--no-color`` is set, when ``$NO_COLOR`` is present (per the
    NO_COLOR convention), or when stdout is not a TTY.
    """
    if getattr(args, "no_color", False):
        return False
    if os.environ.get("NO_COLOR") is not None:
        return False
    try:
        return bool(sys.stdout.isatty())
    except (AttributeError, ValueError):
        return False


@dataclass(frozen=True)
class CLIConfig:
    """Resolved CLI configuration for a single invocation."""

    store_path: Path
    timeline: str
    color: bool
    json: bool
    verbose: int

    def make_store(self) -> JSONStore:
        """Construct the :class:`~branchpoint.store.JSONStore` for this config."""
        return JSONStore(self.store_path)


def resolve_config(args: argparse.Namespace) -> CLIConfig:
    """Build a :class:`CLIConfig` from a parsed argparse namespace + env."""
    store = getattr(args, "store", None)
    store_path = Path(store).expanduser() if store else default_store_path()

    timeline = getattr(args, "timeline", None) or os.environ.get("BRANCHPOINT_TIMELINE") or "main"

    return CLIConfig(
        store_path=store_path,
        timeline=timeline,
        color=should_use_color(args),
        json=bool(getattr(args, "json", False)),
        verbose=int(getattr(args, "verbose", 0) or 0),
    )


def parse_duration(text: str) -> int:
    """Parse a human duration string like ``'7d'`` / ``'1d12h'`` into seconds.

    Supported unit suffixes: ``s`` (seconds), ``m`` (minutes), ``h`` (hours),
    ``d`` (days), ``w`` (weeks). Multiple terms may be concatenated
    (``'1d12h30m'``).

    Raises:
        ValueError: If the string contains no recognizable duration term.
    """
    total = 0
    matched = False
    for m in _DURATION_RE.finditer(text):
        matched = True
        total += int(m.group(1)) * _DURATION_UNITS[m.group(2).lower()]
    if not matched:
        raise ValueError(f"could not parse duration: {text!r}")
    return total


def resolve_ref(dag: CheckpointDAG, ref: str) -> Checkpoint:
    """Resolve a CLI ref string against a DAG to a concrete checkpoint.

    Supports:

    * ``HEAD`` --- the DAG head.
    * ``HEAD~k`` --- the k-th ancestor of HEAD (``HEAD~0`` == ``HEAD``).
    * a full checkpoint id or any unique prefix.

    Args:
        dag: The checkpoint DAG to resolve against.
        ref: The ref string.

    Returns:
        The resolved :class:`~branchpoint.checkpoint.Checkpoint`.

    Raises:
        CheckpointNotFound: If the ref cannot be resolved (no HEAD, ancestor
            out of range, or unknown/ambiguous id prefix).
    """
    head_match = _HEAD_RE.match(ref)
    if head_match is not None:
        head = dag.head
        if head is None:
            raise CheckpointNotFound("no HEAD set on this timeline")
        k = int(head_match.group(1) or 0)
        ancestry = dag.ancestry(head.id)  # head-first, node -> root
        if k >= len(ancestry):
            raise CheckpointNotFound(f"HEAD~{k} is out of range (lineage depth is {len(ancestry)})")
        return ancestry[k]
    # Fall through to id / prefix resolution handled by the DAG.
    return dag.get(ref)
