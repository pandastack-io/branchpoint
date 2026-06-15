"""Terminal rendering helpers for the CLI.

Keeps all presentation concerns (git-log-style coloring, diff coloring, JSON
serialization shaping) out of the command handlers. No hard dependency on any
color library --- ANSI escapes are emitted directly and only when color is
requested by :mod:`branchpoint.cli.config`.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from ..checkpoint import Checkpoint
from ..dag import CheckpointDAG
from ..diff import Diff
from ..gc import GCResult

__all__ = [
    "colorize",
    "render_log",
    "render_diff",
    "render_gc",
    "log_json",
    "diff_json",
    "gc_json",
    "branch_json",
]

# Minimal ANSI palette (only used when color is enabled).
_RESET = "\x1b[0m"
_COLORS = {
    "yellow": "\x1b[33m",
    "green": "\x1b[32m",
    "red": "\x1b[31m",
    "cyan": "\x1b[36m",
    "bold": "\x1b[1m",
    "dim": "\x1b[2m",
}


def colorize(text: str, color: str, *, enabled: bool) -> str:
    """Wrap ``text`` in an ANSI color when ``enabled``, else return it as-is."""
    if not enabled:
        return text
    code = _COLORS.get(color)
    if code is None:
        return text
    return f"{code}{text}{_RESET}"


def render_log(dag: CheckpointDAG, *, max_count: int | None, color: bool) -> str:
    """Render a DAG as a git-log-style text block.

    Delegates the structural rendering to :meth:`CheckpointDAG.render_log`,
    which already understands HEAD markers and branch indentation.
    """
    return dag.render_log(max_count=max_count, color=color)


def render_diff(diff: Diff, *, color: bool) -> str:
    """Render a :class:`~branchpoint.diff.Diff` for terminal display."""
    return diff.render(color=color)


def render_gc(result: GCResult, *, dry_run: bool, color: bool) -> str:
    """Render a :class:`~branchpoint.gc.GCResult` summary."""
    lines: list[str] = []
    verb = "would remove" if dry_run else "removed"
    n_removed = len(result.removed)
    head = colorize(
        f"{verb} {n_removed} checkpoint(s); kept {result.kept}",
        "bold",
        enabled=color,
    )
    lines.append(head)
    for cid in result.removed:
        lines.append("  " + colorize(f"- {cid}", "red", enabled=color))
    if result.orphaned_snapshots:
        lines.append(
            colorize(
                f"orphaned snapshot ids ({len(result.orphaned_snapshots)}) "
                "— not deleted from PandaStack in v0.1:",
                "dim",
                enabled=color,
            )
        )
        for snap in result.orphaned_snapshots:
            lines.append("  " + colorize(snap, "dim", enabled=color))
    return "\n".join(lines)


def _checkpoint_to_json(cp: Checkpoint) -> dict[str, Any]:
    """Serialize one checkpoint for ``--json`` output."""
    return cp.to_dict()


def log_json(dag: CheckpointDAG, *, max_count: int | None) -> str:
    """Serialize a DAG walk as a JSON node list (newest-first).

    Emits a top-level JSON array of checkpoint objects (each carrying ``id`` /
    ``label`` / ... via :meth:`Checkpoint.to_dict`), in DAG-walk (newest-first)
    order. HEAD is conveyed per-node by the existing checkpoint serialization,
    so the document stays a flat, scriptable list.
    """
    nodes = list(dag.walk())
    if max_count is not None:
        nodes = nodes[:max_count]
    payload = [_checkpoint_to_json(cp) for cp in nodes]
    return json.dumps(payload, indent=2, sort_keys=True)


def diff_json(diff: Diff) -> str:
    """Serialize a :class:`~branchpoint.diff.Diff` as JSON."""
    return json.dumps(diff.to_dict(), indent=2, sort_keys=True)


def gc_json(result: GCResult, *, dry_run: bool) -> str:
    """Serialize a :class:`~branchpoint.gc.GCResult` as JSON."""
    payload = {
        "dry_run": dry_run,
        "removed": list(result.removed),
        "orphaned_snapshots": list(result.orphaned_snapshots),
        "kept": result.kept,
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def branch_json(sandbox_ids: Sequence[str], *, parent_ref: str) -> str:
    """Serialize branch results (a list of sandbox ids) as JSON.

    Emits a top-level JSON array of the created sandbox ids so the output is
    directly scriptable (``jq '.[]'``). ``parent_ref`` is accepted for call-site
    symmetry but is not part of the emitted document.
    """
    del parent_ref  # not part of the list-shaped payload; kept for call symmetry
    payload = list(sandbox_ids)
    return json.dumps(payload, indent=2, sort_keys=True)
