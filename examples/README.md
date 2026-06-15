# branchpoint examples

Runnable scripts that show branchpoint against a real PandaStack microVM. Each
needs a PandaStack account:

```bash
pip install branchpoint
export PANDASTACK_API_KEY=pds_...
python examples/01_killer_demo.py
```

| File | What it shows |
|------|---------------|
| `01_killer_demo.py` | **The killer demo.** Build a 40-cell kernel + a large in-RAM DataFrame + a dev server on `:8000`, `checkpoint("before danger")`, run `rm -rf`, then `rewind()` — the DataFrame in RAM and the running server both survive. Docker/CRIU cold-restore and LangGraph JSON time-travel cannot do this. |
| `02_branch_explore.py` | Fan out 8 live forks from one checkpoint, run a variant in each, pick a winner, and promote it. Demonstrates the `fork_tree`-backed `branch()` fast path and the 16-cap fan-out. |
| `03_autocheckpoint_loop.py` | Wrap a toy agent step with `@autocheckpoint` so every iteration auto-snapshots the VM; then rewind to any step. |
| `04_diff_two_points.py` | Take two checkpoints and `diff()` them — filesystem changes (added/removed/modified) and process changes (started/stopped) between the two running states. |
| `05_langgraph_agent.py` | A LangGraph agent wired to `BranchpointSaver`: every super-step maps to a VM checkpoint, so you can rewind the *machine* to any graph step. Needs `pip install 'branchpoint[langgraph]'`. |

> These scripts create and destroy real microVMs and always clean up in a
> `finally` block. If a run crashes, check `pandastack sandboxes list` and kill
> any strays.

The killer demo is also the README's lead. Start there.
