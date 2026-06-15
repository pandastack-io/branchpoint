"""argparse root for the ``branchpoint`` command.

Usage::

    branchpoint [global-opts] <command> [command-opts]

Commands: ``log``, ``checkout``, ``rewind``, ``branch``, ``diff``, ``gc``,
``demo``.

Exit codes:

* ``0`` --- success
* ``1`` --- user error (bad ref, invalid argument value, etc.)
* ``2`` --- argparse usage error (handled by argparse itself)
* ``3`` --- SDK / sandbox failure (PandaStack unreachable, sandbox lost, ...)

This module is responsible only for argument parsing and dispatch. The actual
handlers live in :mod:`branchpoint.cli.commands`.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from .. import __version__
from ..errors import (
    BranchError,
    BranchpointError,
    CheckpointNotFound,
    RewindError,
    SandboxLost,
    SDKError,
    StoreError,
)
from . import commands

__all__ = ["main", "build_parser"]

# Exit-code constants (documented in the module docstring).
EXIT_OK = 0
EXIT_USER_ERROR = 1
EXIT_USAGE = 2
EXIT_SDK_ERROR = 3

# Errors that are the *user's* fault (bad ref / invalid input) -> exit 1.
_USER_ERRORS = (CheckpointNotFound, BranchError, StoreError)
# Errors that mean the backend/SDK failed -> exit 3.
_SDK_ERRORS = (SandboxLost, RewindError, SDKError)


def _add_global_options(parser: argparse.ArgumentParser, *, root: bool = False) -> None:
    """Attach options shared by every subcommand.

    They are added to *each* subparser (rather than only the root) so they can
    appear after the command name, which is the ergonomic git-like behavior
    (``branchpoint log --json`` as well as ``branchpoint --json log``).

    Only the *root* parser supplies concrete defaults. On subparsers every
    global option defaults to :data:`argparse.SUPPRESS` so that omitting it on
    the subcommand does **not** write back over a value the root parser already
    captured (e.g. ``branchpoint --store X log`` must keep ``store=X`` rather
    than have the ``log`` subparser clobber it back to its own default).
    """
    store_default = None if root else argparse.SUPPRESS
    timeline_default = None if root else argparse.SUPPRESS
    flag_default = False if root else argparse.SUPPRESS
    verbose_default = 0 if root else argparse.SUPPRESS

    parser.add_argument(
        "--store",
        metavar="PATH",
        default=store_default,
        help="Override the checkpoint store file (default: ~/.branchpoint/store.json).",
    )
    parser.add_argument(
        "--timeline",
        metavar="NAME",
        default=timeline_default,
        help="Timeline namespace (default: 'main' or $BRANCHPOINT_TIMELINE).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=flag_default,
        help="Emit machine-readable JSON where applicable.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        default=flag_default,
        help="Disable ANSI color output (also honored via $NO_COLOR / non-TTY).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=verbose_default,
        help="Increase verbosity (repeatable).",
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the fully-wired argparse parser.

    Exposed separately from :func:`main` so tests can introspect the parser and
    so other tools can embed it.
    """
    parser = argparse.ArgumentParser(
        prog="branchpoint",
        description="git for your agent's entire OS — checkpoint / rewind / "
        "branch / diff a running PandaStack sandbox.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"branchpoint {__version__}",
    )
    # Root also accepts the global options so they may precede the command.
    # The root carries the concrete defaults; subparsers suppress theirs so they
    # never clobber a value the root already captured (see _add_global_options).
    _add_global_options(parser, root=True)

    sub = parser.add_subparsers(dest="command", metavar="<command>")

    # --- log -------------------------------------------------------------
    p_log = sub.add_parser(
        "log",
        help="Show the checkpoint DAG (git-log style).",
        description="Render the checkpoint DAG for a timeline.",
    )
    _add_global_options(p_log)
    p_log.add_argument(
        "--max",
        type=int,
        default=None,
        metavar="N",
        help="Limit to the N most recent checkpoints along the head lineage.",
    )
    p_log.add_argument(
        "--graph",
        action="store_true",
        help="Render branch points with graph indentation (default on).",
    )
    p_log.set_defaults(func=commands.cmd_log)

    # --- checkout --------------------------------------------------------
    p_checkout = sub.add_parser(
        "checkout",
        help="Restore a NEW live sandbox at a checkpoint (does not move HEAD).",
        description="Check out a live sandbox at the given ref.",
    )
    _add_global_options(p_checkout)
    p_checkout.add_argument("ref", help="Checkpoint ref (id, unique prefix, HEAD, HEAD~k).")
    p_checkout.set_defaults(func=commands.cmd_checkout)

    # --- rewind ----------------------------------------------------------
    p_rewind = sub.add_parser(
        "rewind",
        help="Restore a NEW live sandbox and repoint HEAD to that checkpoint.",
        description="Rewind HEAD to a checkpoint, returning a fresh live sandbox.",
    )
    _add_global_options(p_rewind)
    p_rewind.add_argument(
        "ref",
        nargs="?",
        default=None,
        help="Checkpoint ref (default: HEAD).",
    )
    p_rewind.add_argument(
        "--kill-current",
        action="store_true",
        help="Best-effort kill the current HEAD sandbox before restoring.",
    )
    p_rewind.set_defaults(func=commands.cmd_rewind)

    # --- branch ----------------------------------------------------------
    p_branch = sub.add_parser(
        "branch",
        help="Diverge N live forks from a checkpoint (does not move HEAD).",
        description="Create N live forks branching from a checkpoint.",
    )
    _add_global_options(p_branch)
    p_branch.add_argument(
        "ref",
        nargs="?",
        default=None,
        help="Checkpoint ref to branch from (default: HEAD).",
    )
    p_branch.add_argument(
        "-n",
        type=int,
        default=1,
        metavar="N",
        help="Number of forks to create (>= 1). Fanned out in batches of 16.",
    )
    p_branch.set_defaults(func=commands.cmd_branch)

    # --- diff ------------------------------------------------------------
    p_diff = sub.add_parser(
        "diff",
        help="Filesystem + process divergence between two checkpoints.",
        description="Diff two checkpoints (restores each ephemerally to probe).",
    )
    _add_global_options(p_diff)
    p_diff.add_argument("a", help="First checkpoint ref.")
    p_diff.add_argument("b", help="Second checkpoint ref.")
    p_diff.add_argument(
        "--paths",
        default=None,
        metavar="P1,P2,...",
        help="Comma-separated paths to scan (default: /root,/home,/app,/tmp).",
    )
    p_diff.add_argument(
        "--no-processes",
        action="store_true",
        help="Skip the process diff (filesystem only).",
    )
    p_diff.set_defaults(func=commands.cmd_diff)

    # --- gc --------------------------------------------------------------
    p_gc = sub.add_parser(
        "gc",
        help="Prune old checkpoints under a retention policy.",
        description="Garbage-collect the local checkpoint DAG (does not delete "
        "PandaStack snapshot bytes; reports orphaned snapshot ids).",
    )
    _add_global_options(p_gc)
    p_gc.add_argument(
        "--keep-last",
        type=int,
        default=None,
        metavar="N",
        help="Keep the N most recent checkpoints along the head lineage.",
    )
    p_gc.add_argument(
        "--keep-within",
        default=None,
        metavar="DUR",
        help="Keep anything newer than DUR (e.g. '7d', '12h', '30m', '1d12h').",
    )
    p_gc.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be removed without mutating the store.",
    )
    p_gc.add_argument(
        "--yes",
        action="store_true",
        help="Skip the interactive confirmation and actually remove.",
    )
    p_gc.set_defaults(func=commands.cmd_gc)

    # --- demo ------------------------------------------------------------
    p_demo = sub.add_parser(
        "demo",
        help="Run the rm -rf -> rewind story end-to-end (needs a real account).",
        description="Live demonstration: create a sandbox, build state, run a "
        "destructive command, then rewind and prove the state survived.",
    )
    _add_global_options(p_demo)
    p_demo.add_argument(
        "--template",
        default="code-interpreter",
        help="Template to spin up for the demo (default: code-interpreter).",
    )
    p_demo.add_argument(
        "--keep",
        action="store_true",
        help="Do not kill the sandboxes when the demo finishes.",
    )
    p_demo.set_defaults(func=commands.cmd_demo)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Argument vector (excluding ``argv[0]``). Defaults to
            ``sys.argv[1:]``.

    Returns:
        A process exit code (see module docstring).
    """
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if getattr(args, "command", None) is None:
        parser.print_help(sys.stderr)
        return EXIT_USAGE

    try:
        return int(args.func(args))
    except _USER_ERRORS as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USER_ERROR
    except _SDK_ERRORS as exc:
        print(f"sdk error: {exc}", file=sys.stderr)
        return EXIT_SDK_ERROR
    except BranchpointError as exc:
        # Any other branchpoint error is treated as a user-facing error.
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USER_ERROR
    except KeyboardInterrupt:  # pragma: no cover - interactive only
        print("interrupted", file=sys.stderr)
        return EXIT_USER_ERROR


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
