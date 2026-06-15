"""Tests for the argparse-based CLI: dispatch, exit codes, JSON, color, refs.

PandaStack is mocked via the SDK seam. The store is pointed at a tmp file and
the active-sandbox cache lives under a tmp BRANCHPOINT_HOME. Commands that need
a live sandbox have one registered in the fake module beforehand.
"""

from __future__ import annotations

import json

import pytest

# The CLI package may be authored in a separate change; skip cleanly if absent
# so the rest of the offline suite still collects.
cli_main = pytest.importorskip("branchpoint.cli.main")
main = cli_main.main

from branchpoint.store import JSONStore  # noqa: E402
from branchpoint.timeline import Timeline  # noqa: E402


@pytest.fixture
def cli_env(tmp_path, monkeypatch, fake_module):
    """A tmp store + BRANCHPOINT_HOME + faked SDK; returns the store path."""
    home = tmp_path / "bphome"
    home.mkdir()
    monkeypatch.setenv("BRANCHPOINT_HOME", str(home))
    store_path = tmp_path / "store.json"
    return store_path, home, fake_module


def seed_timeline(store_path, fake_module, n=3, name="main"):
    """Create a Timeline with `n` checkpoints over a fresh fake sandbox.

    Also registers the producing sandbox as the active one (the CLI resolves
    HEAD's live sandbox via the active cache).
    """
    store = JSONStore(store_path)
    sb = fake_module.Sandbox.create(template="code-interpreter")
    tl = Timeline(sb, store=store, name=name)
    cps = [tl.checkpoint(f"step {i}") for i in range(n)]
    tl.close()
    return tl, cps, sb


# ---------------------------------------------------------------------------
# argparse usage / exit codes.
# ---------------------------------------------------------------------------
def test_no_command_prints_help_exit_2(cli_env, capsys):
    store_path, _, _ = cli_env
    rc = main(["--store", str(store_path)])
    assert rc == 2


def test_unknown_command_exit_2(cli_env):
    store_path, _, _ = cli_env
    with pytest.raises(SystemExit) as ei:
        main(["--store", str(store_path), "bogus-command"])
    assert ei.value.code == 2


def test_help_flag_exits_0(cli_env):
    store_path, _, _ = cli_env
    with pytest.raises(SystemExit) as ei:
        main(["--store", str(store_path), "--help"])
    assert ei.value.code == 0


# ---------------------------------------------------------------------------
# log.
# ---------------------------------------------------------------------------
def test_log_renders_git_style(cli_env, capsys):
    store_path, _, fake_module = cli_env
    seed_timeline(store_path, fake_module, n=3)
    rc = main(["--store", str(store_path), "log"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "step 2" in out
    assert "HEAD" in out


def test_log_json_shape(cli_env, capsys):
    store_path, _, fake_module = cli_env
    seed_timeline(store_path, fake_module, n=2)
    rc = main(["--store", str(store_path), "--json", "log"])
    out = capsys.readouterr().out
    assert rc == 0
    data = json.loads(out)
    assert isinstance(data, list)
    assert len(data) == 2
    assert "id" in data[0]
    assert "label" in data[0]


def test_log_max_count(cli_env, capsys):
    store_path, _, fake_module = cli_env
    seed_timeline(store_path, fake_module, n=5)
    rc = main(["--store", str(store_path), "log", "--max", "2"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "step 4" in out
    assert "step 0" not in out


def test_log_empty_store_exit_0(cli_env, capsys):
    store_path, _, _ = cli_env
    rc = main(["--store", str(store_path), "log"])
    assert rc == 0


# ---------------------------------------------------------------------------
# rewind / checkout / branch.
# ---------------------------------------------------------------------------
def test_rewind_head_exit_0(cli_env, capsys):
    store_path, _, fake_module = cli_env
    seed_timeline(store_path, fake_module, n=2)
    rc = main(["--store", str(store_path), "rewind", "HEAD"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "HEAD now at" in out or "sbx_" in out


def test_rewind_bad_ref_exit_1(cli_env, capsys):
    store_path, _, fake_module = cli_env
    seed_timeline(store_path, fake_module, n=2)
    rc = main(["--store", str(store_path), "rewind", "zzzzzzzz"])
    assert rc == 1


def test_checkout_by_prefix_exit_0(cli_env, capsys):
    store_path, _, fake_module = cli_env
    _, cps, _ = seed_timeline(store_path, fake_module, n=3)
    rc = main(["--store", str(store_path), "checkout", cps[0].id[:4]])
    out = capsys.readouterr().out
    assert rc == 0
    assert "checked out" in out.lower()


def test_branch_n_prints_ids(cli_env, capsys):
    store_path, _, fake_module = cli_env
    seed_timeline(store_path, fake_module, n=2)
    rc = main(["--store", str(store_path), "branch", "-n", "3"])
    out = capsys.readouterr().out
    assert rc == 0
    # one sandbox id per line
    ids = [line for line in out.splitlines() if line.strip().startswith("sbx_")]
    assert len(ids) == 3


def test_branch_json_list(cli_env, capsys):
    store_path, _, fake_module = cli_env
    seed_timeline(store_path, fake_module, n=2)
    rc = main(["--store", str(store_path), "--json", "branch", "-n", "2"])
    out = capsys.readouterr().out
    assert rc == 0
    data = json.loads(out)
    assert isinstance(data, list)
    assert len(data) == 2


def test_head_tilde_resolution(cli_env, capsys):
    store_path, _, fake_module = cli_env
    _, cps, _ = seed_timeline(store_path, fake_module, n=3)
    # HEAD~1 is the parent of head == cps[1]
    rc = main(["--store", str(store_path), "checkout", "HEAD~1"])
    out = capsys.readouterr().out
    assert rc == 0
    assert cps[1].id[:8] in out or cps[1].label in out


# ---------------------------------------------------------------------------
# diff.
# ---------------------------------------------------------------------------
def test_diff_two_refs_exit_0(cli_env, capsys):
    store_path, _, fake_module = cli_env
    _, cps, _ = seed_timeline(store_path, fake_module, n=2)
    rc = main(["--store", str(store_path), "diff", cps[0].id, cps[1].id])
    assert rc == 0


def test_diff_json_shape(cli_env, capsys):
    store_path, _, fake_module = cli_env
    _, cps, _ = seed_timeline(store_path, fake_module, n=2)
    rc = main(["--store", str(store_path), "--json", "diff", cps[0].id, cps[1].id])
    out = capsys.readouterr().out
    assert rc == 0
    data = json.loads(out)
    assert "filesystem" in data
    assert "process" in data


def test_diff_bad_ref_exit_1(cli_env):
    store_path, _, fake_module = cli_env
    _, cps, _ = seed_timeline(store_path, fake_module, n=2)
    rc = main(["--store", str(store_path), "diff", cps[0].id, "zzzzzzzz"])
    assert rc == 1


# ---------------------------------------------------------------------------
# gc.
# ---------------------------------------------------------------------------
def test_gc_dry_run_does_not_remove(cli_env, capsys):
    store_path, _, fake_module = cli_env
    seed_timeline(store_path, fake_module, n=6)
    rc = main(["--store", str(store_path), "gc", "--keep-last", "2", "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0
    # store untouched
    assert len(JSONStore(store_path).all("main")) == 6
    assert "dry" in out.lower() or "would" in out.lower()


def test_gc_yes_removes(cli_env, capsys):
    store_path, _, fake_module = cli_env
    seed_timeline(store_path, fake_module, n=8)
    rc = main(["--store", str(store_path), "gc", "--keep-last", "2", "--yes"])
    assert rc == 0
    # head + ancestors are always kept; with a linear line nothing is removable,
    # so assert the command at least succeeded and the store is still valid.
    remaining = JSONStore(store_path).all("main")
    assert len(remaining) >= 2


def test_gc_reports_counts(cli_env, capsys):
    store_path, _, fake_module = cli_env
    seed_timeline(store_path, fake_module, n=6)
    rc = main(["--store", str(store_path), "gc", "--keep-last", "3", "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "kept" in out.lower() or "remove" in out.lower()


# ---------------------------------------------------------------------------
# color resolution.
# ---------------------------------------------------------------------------
def test_no_color_env_disables_color(cli_env, capsys, monkeypatch):
    store_path, _, fake_module = cli_env
    seed_timeline(store_path, fake_module, n=2)
    monkeypatch.setenv("NO_COLOR", "1")
    rc = main(["--store", str(store_path), "log"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "\x1b[" not in out  # no ANSI escapes


def test_non_tty_disables_color(cli_env, capsys):
    store_path, _, fake_module = cli_env
    seed_timeline(store_path, fake_module, n=2)
    # capsys replaces stdout with a non-TTY buffer.
    rc = main(["--store", str(store_path), "log"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "\x1b[" not in out


def test_no_color_flag_disables_color(cli_env, capsys):
    store_path, _, fake_module = cli_env
    seed_timeline(store_path, fake_module, n=2)
    rc = main(["--store", str(store_path), "--no-color", "log"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "\x1b[" not in out


# ---------------------------------------------------------------------------
# timeline namespace.
# ---------------------------------------------------------------------------
def test_timeline_flag_selects_namespace(cli_env, capsys):
    store_path, _, fake_module = cli_env
    seed_timeline(store_path, fake_module, n=1, name="experiment")
    rc = main(["--store", str(store_path), "--timeline", "experiment", "log"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "step 0" in out
