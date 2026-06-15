# Live integration tests

These tests hit a **real** PandaStack account. They are marked `live` and are
**skipped by default** — they never run in CI and never run during a normal
`pytest` invocation.

## Running them

```bash
export PANDASTACK_API_KEY=pds_...        # a real key
export BRANCHPOINT_LIVE=1                # opt in explicitly
pytest -m live tests/integration
```

Without **both** `BRANCHPOINT_LIVE=1` and `PANDASTACK_API_KEY`, every test in
this directory is skipped.

## What they cover

- `test_live_smoke.py`
  - **create → checkpoint → mutate → rewind**: write a file, checkpoint, delete
    it, `rewind()`, and assert the rewound microVM has the file back (memory +
    disk restored, not just text).
  - **branch**: fork a checkpoint into N live sandboxes and confirm each child
    sees the CoW-shared state of the parent.

## Cost & cleanup

These tests create and destroy real microVMs. They always `kill()` the sandboxes
they create in a `finally` block, but a crashed run can leave sandboxes alive —
check `pandastack sandboxes list` (or the dashboard) and clean up if needed.

The rest of the suite (`tests/test_*.py`) mocks the PandaStack SDK entirely and
requires no account, no network, and no credentials.
