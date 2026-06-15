"""CLI command handlers.

Each handler receives a parsed argparse :class:`argparse.Namespace`, builds the
relevant library object (a :class:`~branchpoint.timeline.Timeline` or a
:class:`~branchpoint.gc.GarbageCollector`), calls its public verb, renders the
result, and returns a process exit code.

There is intentionally **no business logic** here --- this layer is a
presentation shell over the library, which keeps it testable by invoking the
handlers directly with fakes.
"""

from __future__ import annotations

import argparse
import contextlib
import sys

from ..checkpoint import Checkpoint
from ..dag import CheckpointDAG
from ..errors import BranchError, CheckpointNotFound
from ..gc import GarbageCollector, RetentionPolicy
from ..store import CheckpointStore
from ..timeline import Timeline
from . import config as cfg
from . import render

__all__ = [
    "cmd_log",
    "cmd_checkout",
    "cmd_rewind",
    "cmd_branch",
    "cmd_diff",
    "cmd_gc",
    "cmd_demo",
]

EXIT_OK = 0
EXIT_USER_ERROR = 1


def _load_dag(conf: cfg.CLIConfig) -> CheckpointDAG:
    """Load the checkpoint DAG for ``conf.timeline`` directly from the store.

    Read-only commands (``log``, ``diff`` ref resolution, ``gc`` planning) do
    not need a live sandbox, so we project the DAG straight from the store.
    """
    store = conf.make_store()
    checkpoints = store.all(conf.timeline)
    head = store.head(conf.timeline)
    return CheckpointDAG(checkpoints, head=head)


def _timeline_for_restore(conf: cfg.CLIConfig, store: CheckpointStore) -> Timeline:
    """Build a Timeline suitable for restore-style verbs (checkout/rewind/branch/diff).

    These verbs always create *new* live sandboxes from durable snapshots, so
    they do not need a *pre-existing* live HEAD sandbox. Construction strategy:

    1. If the active-sandbox cache points at a still-reachable live sandbox,
       attach to it (so ``branch`` from HEAD can take the live-fork fast path).
    2. Otherwise, restore HEAD's durable snapshot into a fresh live sandbox and
       wrap that as the timeline's working tree. ``rewind``/``checkout`` will
       replace this sandbox with their own restore; ``branch`` leaves it in
       place but does not move HEAD.

    Raises:
        CheckpointNotFound: If there is no active sandbox and no HEAD to restore
            from (an empty timeline has nothing to operate on).
    """
    active = cfg.read_active_sandbox(conf.timeline)
    if active is not None:
        try:
            return Timeline.attach(active, store=store, name=conf.timeline)
        except Exception:  # noqa: BLE001 - stale cache; fall through to restore
            pass

    # No reachable live sandbox: seed the timeline by restoring HEAD.
    head_id = store.head(conf.timeline)
    if head_id is None:
        raise CheckpointNotFound(
            f"no checkpoints in timeline {conf.timeline!r}; nothing to restore from"
        )
    head_cp = store.get(conf.timeline, head_id)
    return Timeline.from_checkpoint(head_cp, store=store, name=conf.timeline)


# --------------------------------------------------------------------------
# log
# --------------------------------------------------------------------------
def cmd_log(args: argparse.Namespace) -> int:
    """``branchpoint log`` --- render the checkpoint DAG."""
    conf = cfg.resolve_config(args)
    dag = _load_dag(conf)
    max_count: int | None = getattr(args, "max", None)
    if conf.json:
        print(render.log_json(dag, max_count=max_count))
        return EXIT_OK
    if len(dag) == 0:
        print("no checkpoints yet", file=sys.stderr)
        return EXIT_OK
    print(render.render_log(dag, max_count=max_count, color=conf.color))
    return EXIT_OK


# --------------------------------------------------------------------------
# checkout
# --------------------------------------------------------------------------
def cmd_checkout(args: argparse.Namespace) -> int:
    """``branchpoint checkout <ref>`` --- restore a NEW live sandbox at a ref.

    Does not move HEAD beyond what :meth:`Timeline.checkout` does. Updates the
    active-sandbox cache so subsequent CLI calls operate against the freshly
    checked-out sandbox.
    """
    conf = cfg.resolve_config(args)
    store = conf.make_store()
    dag = _load_dag(conf)
    cp = cfg.resolve_ref(dag, args.ref)

    tl = _timeline_for_restore(conf, store)
    sandbox = tl.checkout(cp)
    cfg.write_active_sandbox(conf.timeline, sandbox.id)

    if conf.json:
        import json as _json

        print(
            _json.dumps(
                {"sandbox": sandbox.id, "ref": cp.id, "label": cp.label},
                indent=2,
                sort_keys=True,
            )
        )
        return EXIT_OK
    label = f" ({cp.label})" if cp.label else ""
    print(f"checked out {sandbox.id} at {cp.id}{label}")
    return EXIT_OK


# --------------------------------------------------------------------------
# rewind
# --------------------------------------------------------------------------
def cmd_rewind(args: argparse.Namespace) -> int:
    """``branchpoint rewind [<ref>]`` --- rewind HEAD and return a new sandbox."""
    conf = cfg.resolve_config(args)
    store = conf.make_store()
    dag = _load_dag(conf)

    if args.ref is None:
        if dag.head is None:
            raise CheckpointNotFound("no HEAD to rewind to; checkpoint first")
        cp: Checkpoint = dag.head
    else:
        cp = cfg.resolve_ref(dag, args.ref)

    tl = _timeline_for_restore(conf, store)
    sandbox = tl.rewind(cp, kill_current=bool(getattr(args, "kill_current", False)))
    cfg.write_active_sandbox(conf.timeline, sandbox.id)

    if conf.json:
        import json as _json

        print(
            _json.dumps(
                {"sandbox": sandbox.id, "head": cp.id, "label": cp.label},
                indent=2,
                sort_keys=True,
            )
        )
        return EXIT_OK
    print(f"rewound to {sandbox.id}")
    print(f"HEAD now at {cp.id}" + (f" ({cp.label})" if cp.label else ""))
    return EXIT_OK


# --------------------------------------------------------------------------
# branch
# --------------------------------------------------------------------------
def cmd_branch(args: argparse.Namespace) -> int:
    """``branchpoint branch [<ref>] [-n N]`` --- diverge N live forks."""
    conf = cfg.resolve_config(args)
    store = conf.make_store()
    dag = _load_dag(conf)

    n = int(getattr(args, "n", 1))
    if n < 1:
        raise BranchError(f"-n must be >= 1, got {n}")

    if args.ref is None:
        if dag.head is None:
            raise CheckpointNotFound("no HEAD to branch from; checkpoint first")
        cp: Checkpoint = dag.head
    else:
        cp = cfg.resolve_ref(dag, args.ref)

    tl = _timeline_for_restore(conf, store)
    sandboxes = tl.branch(cp, n=n)
    ids = [s.id for s in sandboxes]

    if conf.json:
        print(render.branch_json(ids, parent_ref=cp.id))
        return EXIT_OK
    for sid in ids:
        print(sid)
    return EXIT_OK


# --------------------------------------------------------------------------
# diff
# --------------------------------------------------------------------------
def cmd_diff(args: argparse.Namespace) -> int:
    """``branchpoint diff <a> <b>`` --- filesystem + process divergence."""
    conf = cfg.resolve_config(args)
    store = conf.make_store()
    dag = _load_dag(conf)

    a = cfg.resolve_ref(dag, args.a)
    b = cfg.resolve_ref(dag, args.b)

    paths_arg = getattr(args, "paths", None)
    include_processes = not bool(getattr(args, "no_processes", False))

    tl = _timeline_for_restore(conf, store)
    if paths_arg:
        paths = tuple(p for p in (s.strip() for s in paths_arg.split(",")) if p)
        diff = tl.diff(a, b, paths=paths, include_processes=include_processes)
    else:
        diff = tl.diff(a, b, include_processes=include_processes)

    if conf.json:
        print(render.diff_json(diff))
        return EXIT_OK
    if diff.is_empty():
        print("no differences")
        return EXIT_OK
    print(render.render_diff(diff, color=conf.color))
    return EXIT_OK


# --------------------------------------------------------------------------
# gc
# --------------------------------------------------------------------------
def cmd_gc(args: argparse.Namespace) -> int:
    """``branchpoint gc`` --- prune old checkpoints under a retention policy.

    Without ``--yes`` (and without ``--dry-run``) this runs as a dry-run plan
    and, on an interactive TTY, asks for confirmation before committing.
    """
    from datetime import timedelta

    conf = cfg.resolve_config(args)
    store = conf.make_store()

    policy_kwargs: dict = {}
    keep_last = getattr(args, "keep_last", None)
    if keep_last is not None:
        policy_kwargs["keep_last"] = int(keep_last)
    keep_within = getattr(args, "keep_within", None)
    if keep_within:
        policy_kwargs["keep_within"] = timedelta(seconds=cfg.parse_duration(keep_within))
    policy = RetentionPolicy(**policy_kwargs)

    collector = GarbageCollector(store, policy)

    dry_run = bool(getattr(args, "dry_run", False))
    confirmed = bool(getattr(args, "yes", False))

    # Always compute the plan first so the user sees the impact.
    plan = collector.plan(conf.timeline)

    if dry_run or not confirmed:
        if conf.json:
            print(render.gc_json(plan, dry_run=True))
        else:
            print(render.render_gc(plan, dry_run=True, color=conf.color))
        if dry_run:
            return EXIT_OK
        # Not a dry run, not pre-confirmed: ask on a TTY, else require --yes.
        if not _confirm("Proceed with removal?"):
            print("aborted (re-run with --yes to skip this prompt)", file=sys.stderr)
            return EXIT_OK

    result = collector.run(conf.timeline, dry_run=False)
    if conf.json:
        print(render.gc_json(result, dry_run=False))
    else:
        print(render.render_gc(result, dry_run=False, color=conf.color))
    return EXIT_OK


def _confirm(prompt: str) -> bool:
    """Prompt for yes/no confirmation on a TTY; default no on non-interactive."""
    try:
        if not sys.stdin.isatty():
            return False
    except (AttributeError, ValueError):
        return False
    try:
        answer = input(f"{prompt} [y/N] ").strip().lower()
    except EOFError:  # pragma: no cover
        return False
    return answer in ("y", "yes")


# --------------------------------------------------------------------------
# demo
# --------------------------------------------------------------------------
def cmd_demo(args: argparse.Namespace) -> int:
    """``branchpoint demo`` --- run the rm -rf -> rewind story end-to-end.

    This is the headline demonstration. It is the **only** CLI command that
    deliberately spins up live PandaStack resources, so it is kept here as a
    self-contained narrative rather than mixed into the library:

    1. Create a fresh sandbox + timeline.
    2. Build durable state: write a marker file.
    3. ``checkpoint("before danger")``.
    4. Run a destructive ``rm -rf`` that wipes the marker.
    5. ``rewind()`` --- restore a fresh live sandbox at the checkpoint.
    6. Prove the marker file is back.

    Requires a configured PandaStack account (``PANDASTACK_API_KEY``).
    """
    conf = cfg.resolve_config(args)
    store = conf.make_store()
    template = getattr(args, "template", "code-interpreter")
    keep = bool(getattr(args, "keep", False))

    marker = "/root/branchpoint_demo/important.txt"
    marker_dir = "/root/branchpoint_demo"
    contents = "the agent worked hard to produce this"

    print("== branchpoint demo: rm -rf -> rewind ==")
    print(f"creating sandbox (template={template}) ...")
    tl = Timeline.create(template, store=store, name=conf.timeline)
    cfg.write_active_sandbox(conf.timeline, tl.sandbox.id)
    print(f"  sandbox {tl.sandbox.id} is live")

    try:
        print("building state: marker file ...")
        tl.sandbox.exec(f"mkdir -p {marker_dir}")
        tl.sandbox.exec(f"printf %s {contents!r} > {marker}")
        before = tl.sandbox.exec(f"cat {marker}")
        print(f"  marker contents: {before.stdout.strip()!r}")

        print("checkpoint('before danger') ...")
        cp = tl.checkpoint("before danger")
        print(f"  checkpoint {cp.id} (snapshot {cp.snapshot_id})")

        print("running the destructive command: rm -rf the work ...")
        tl.sandbox.exec(f"rm -rf {marker_dir}")
        gone = tl.sandbox.exec(f"test -f {marker} && echo present || echo GONE")
        print(f"  marker is now: {gone.stdout.strip()}")

        print("rewind() to the checkpoint ...")
        restored = tl.rewind(cp, kill_current=not keep)
        cfg.write_active_sandbox(conf.timeline, restored.id)
        print(f"  restored into a fresh live sandbox {restored.id}")

        recovered = restored.exec(f"cat {marker}")
        ok = recovered.stdout.strip() == contents
        print(f"  marker contents after rewind: {recovered.stdout.strip()!r}")
        if ok:
            print("SUCCESS: the work survived the rm -rf. This is git for your agent's entire OS.")
        else:
            print("WARNING: marker did not match — inspect the sandbox.")
            return EXIT_USER_ERROR
        return EXIT_OK
    finally:
        if not keep:
            print("cleaning up sandboxes ...")
            with contextlib.suppress(Exception):
                tl.close(kill=True)
        else:
            print("--keep set: leaving sandboxes running")
