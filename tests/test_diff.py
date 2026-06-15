"""Tests for the diff machinery: probe parsing, classification, render, to_dict.

Covers both the pure differ (constructed FileEntry/ProcessEntry maps ->
structured Diff) and the end-to-end ``Timeline.diff`` over the fakes (ephemeral
restore + probe + kill in ``finally``).
"""

from __future__ import annotations

import pytest

from branchpoint._introspect import (
    FileEntry,
    Probe,
    ProcessEntry,
    parse_find_output,
    parse_ps_output,
)
from branchpoint.checkpoint import Checkpoint
from branchpoint.diff import (
    Diff,
    FileChange,
    FilesystemDiff,
    ProcessChange,
    ProcessDiff,
    build_diff,
    diff_filesystems,
    diff_processes,
)
from branchpoint.timeline import Timeline
from tests.fakes import FakeFile, FakeProcess


# ---------------------------------------------------------------------------
# Probe parsing — the exact find/ps output formats.
# ---------------------------------------------------------------------------
def test_parse_find_basic():
    out = "f\t1024\t1000.0000000\t/root/a.txt\nd\t4096\t1000.0000000\t/root\n"
    parsed = parse_find_output(out)
    assert parsed["/root/a.txt"].size == 1024
    assert parsed["/root/a.txt"].ftype == "f"
    assert parsed["/root/a.txt"].mtime == 1000  # float floored to int
    assert parsed["/root"].ftype == "d"


def test_parse_find_ignores_blank_and_malformed_lines():
    out = "f\t1024\t1000.0\t/root/a.txt\n\ngarbage-without-tabs\n"
    parsed = parse_find_output(out)
    assert "/root/a.txt" in parsed
    assert len(parsed) == 1


def test_parse_ps_basic():
    out = "1 init /sbin/init\n42 python3 python3 -m server --port 8000\n"
    parsed = parse_ps_output(out)
    # keyed by signature; assert by looking up entries
    entries = {e.pid: e for e in parsed.values()}
    assert entries[1].comm == "init"
    assert entries[42].args == "python3 -m server --port 8000"


def test_parse_ps_skips_blank_lines():
    out = "\n1 init /sbin/init\n\n"
    parsed = parse_ps_output(out)
    assert len(parsed) == 1


# ---------------------------------------------------------------------------
# Filesystem diff classification (pure, on FileEntry maps).
# ---------------------------------------------------------------------------
def fe(path: str, size: int, mtime: int = 100) -> FileEntry:
    return FileEntry(path=path, ftype="f", size=size, mtime=mtime)


def test_fs_added_removed_modified():
    a = {
        "/root/keep.txt": fe("/root/keep.txt", 10),
        "/root/gone.txt": fe("/root/gone.txt", 20),
        "/root/changed.txt": fe("/root/changed.txt", 30),
    }
    b = {
        "/root/keep.txt": fe("/root/keep.txt", 10),
        "/root/new.txt": fe("/root/new.txt", 5, 200),
        "/root/changed.txt": fe("/root/changed.txt", 99),  # size changed
    }
    fsdiff = diff_filesystems(a, b, paths_scanned=("/root",))
    kinds = {c.path: c.kind for c in fsdiff.changes}
    assert kinds["/root/new.txt"] == "added"
    assert kinds["/root/gone.txt"] == "removed"
    assert kinds["/root/changed.txt"] == "modified"
    assert "/root/keep.txt" not in kinds  # unchanged not reported


def test_fs_mtime_change_counts_as_modified():
    a = {"/root/f": fe("/root/f", 10, mtime=100)}
    b = {"/root/f": fe("/root/f", 10, mtime=200)}  # only mtime differs
    fsdiff = diff_filesystems(a, b, paths_scanned=("/root",))
    assert [c.kind for c in fsdiff.changes] == ["modified"]


def test_fs_diff_partition_properties():
    a = {"/root/x": fe("/root/x", 1), "/root/y": fe("/root/y", 1)}
    b = {"/root/y": fe("/root/y", 2), "/root/z": fe("/root/z", 1)}
    fsdiff = diff_filesystems(a, b, paths_scanned=("/root",))
    assert [c.path for c in fsdiff.added] == ["/root/z"]
    assert [c.path for c in fsdiff.removed] == ["/root/x"]
    assert [c.path for c in fsdiff.modified] == ["/root/y"]


def test_filechange_records_sizes():
    a = {"/root/f": fe("/root/f", 10)}
    b = {"/root/f": fe("/root/f", 20)}
    fsdiff = diff_filesystems(a, b, paths_scanned=("/root",))
    fc = fsdiff.changes[0]
    assert fc.size_a == 10
    assert fc.size_b == 20


# ---------------------------------------------------------------------------
# Process diff with PID renumbering (keyed by signature).
# ---------------------------------------------------------------------------
def pe(pid: int, comm: str, args: str) -> ProcessEntry:
    return ProcessEntry(pid=pid, comm=comm, args=args)


def sigmap(*entries: ProcessEntry) -> dict:
    return {e.signature: e for e in entries}


def test_process_diff_dedups_renumbered_pids():
    # Same command, different PID across a restore -> NOT churn.
    a = sigmap(pe(42, "python3", "python3 -m server --port 8000"))
    b = sigmap(pe(777, "python3", "python3 -m server --port 8000"))
    pdiff = diff_processes(a, b)
    assert pdiff.changes == ()  # no started/stopped


def test_process_started_and_stopped():
    a = sigmap(pe(1, "init", "/sbin/init"), pe(42, "python3", "old.py"))
    b = sigmap(pe(1, "init", "/sbin/init"), pe(99, "node", "node server.js"))
    pdiff = diff_processes(a, b)
    started = {c.command for c in pdiff.started}
    stopped = {c.command for c in pdiff.stopped}
    assert "node server.js" in started
    assert "old.py" in stopped


def test_process_diff_partition_properties():
    a = sigmap(pe(1, "init", "/sbin/init"))
    b = sigmap(pe(2, "nginx", "nginx -g daemon off"))
    pdiff = diff_processes(a, b)
    assert len(pdiff.started) == 1
    assert len(pdiff.stopped) == 1


# ---------------------------------------------------------------------------
# build_diff + render + to_dict.
# ---------------------------------------------------------------------------
def _checkpoints():
    a = Checkpoint("aaaaaaaa", "snap_a", None, "a", "code-interpreter", "2026-06-15T10:00:00Z")
    b = Checkpoint(
        "bbbbbbbb", "snap_b", "aaaaaaaa", "b", "code-interpreter", "2026-06-15T10:01:00Z"
    )
    return a, b


def test_build_diff_unions_paths_scanned():
    a, b = _checkpoints()
    pa = Probe(files={"/root/x": fe("/root/x", 1)}, processes={}, paths_scanned=("/root",))
    pb = Probe(files={"/home/y": fe("/home/y", 1)}, processes={}, paths_scanned=("/home",))
    d = build_diff(a, b, pa, pb)
    assert set(d.filesystem.paths_scanned) == {"/root", "/home"}


def _diff_obj() -> Diff:
    a, b = _checkpoints()
    fsdiff = FilesystemDiff(
        paths_scanned=("/root",),
        changes=(
            FileChange("/root/new.txt", "added", None, 5, None, "2026-06-15T10:01:00Z"),
            FileChange("/root/gone.txt", "removed", 20, None, "2026-06-15T10:00:00Z", None),
        ),
    )
    pdiff = ProcessDiff(changes=(ProcessChange("started", 99, "node server.js"),))
    return Diff(a=a, b=b, filesystem=fsdiff, process=pdiff)


def test_diff_render_is_text_with_changes():
    out = _diff_obj().render()
    assert "/root/new.txt" in out
    assert "/root/gone.txt" in out
    assert "node server.js" in out


def test_diff_render_color_uses_ansi():
    out = _diff_obj().render(color=True)
    assert "\x1b[" in out


def test_diff_render_no_color_is_plain():
    out = _diff_obj().render(color=False)
    assert "\x1b[" not in out


def test_diff_to_dict_shape():
    d = _diff_obj().to_dict()
    assert d["a"] == "aaaaaaaa"
    assert d["b"] == "bbbbbbbb"
    assert any(c["kind"] == "added" for c in d["filesystem"]["changes"])
    assert any(c["kind"] == "started" for c in d["process"]["changes"])


def test_empty_diff_is_empty():
    a, b = _checkpoints()
    d = Diff(
        a=a,
        b=b,
        filesystem=FilesystemDiff(paths_scanned=("/root",), changes=()),
        process=ProcessDiff(changes=()),
    )
    assert d.is_empty() is True
    assert "no differences" in d.render()


def test_nonempty_diff_not_empty():
    assert _diff_obj().is_empty() is False


# ---------------------------------------------------------------------------
# End-to-end Timeline.diff over the fakes.
# ---------------------------------------------------------------------------
@pytest.fixture
def tl(fake_sandbox, json_store, fake_module):
    return Timeline(fake_sandbox, store=json_store, name="main")


def test_timeline_diff_detects_added_file(tl, fake_sandbox):
    a = tl.checkpoint("before")
    fake_sandbox.state.files["/root/secret.txt"] = FakeFile("/root/secret.txt", "f", 42, 300.0)
    b = tl.checkpoint("after")
    d = tl.diff(a, b, paths=("/root",))
    added = {c.path for c in d.filesystem.added}
    assert "/root/secret.txt" in added


def test_timeline_diff_detects_removed_file(tl, fake_sandbox):
    a = tl.checkpoint("before")
    del fake_sandbox.state.files["/root/data.csv"]
    b = tl.checkpoint("after rm")
    d = tl.diff(a, b, paths=("/root",))
    removed = {c.path for c in d.filesystem.removed}
    assert "/root/data.csv" in removed


def test_timeline_diff_kills_ephemeral_sandboxes(tl, fake_module):
    a = tl.checkpoint("a")
    b = tl.checkpoint("b")
    creates_before = set(fake_module.Sandbox._by_id.keys())
    tl.diff(a, b, paths=("/root",))
    new_ids = [sid for sid in fake_module.Sandbox._by_id if sid not in creates_before]
    assert new_ids, "diff should have created ephemeral sandboxes"
    assert all(fake_module.Sandbox._by_id[sid].killed for sid in new_ids)


def test_timeline_diff_include_processes_false_skips_ps(tl, fake_sandbox):
    a = tl.checkpoint("a")
    fake_sandbox.state.processes.append(FakeProcess(500, "nginx", "nginx -g daemon off"))
    b = tl.checkpoint("b")
    d = tl.diff(a, b, paths=("/root",), include_processes=False)
    assert d.process.changes == ()


def test_timeline_diff_detects_started_process(tl, fake_sandbox):
    a = tl.checkpoint("a")
    fake_sandbox.state.processes.append(FakeProcess(500, "nginx", "nginx -g daemon off"))
    b = tl.checkpoint("b")
    d = tl.diff(a, b, paths=("/root",), include_processes=True)
    started = {c.command for c in d.process.started}
    assert "nginx -g daemon off" in started
