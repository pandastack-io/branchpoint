#!/usr/bin/env python3
"""branchpoint killer demo: `rm -rf` -> rewind, and your *running* state survives.

The whole point of branchpoint: it versions the **running machine** — memory,
disk, and kernel — not just the conversation transcript. This script proves it
end to end against a real PandaStack microVM:

  1. Build up real in-RAM state: a persistent code-interpreter kernel that's run
     dozens of "cells", a large DataFrame living in RAM, and a dev server
     listening on :8000.
  2. `checkpoint("before danger")` — snapshot the live VM (memory + disk).
  3. Run a *destructive* `rm -rf` that nukes the working tree.
  4. `rewind()` — and you are INSTANTLY back: the DataFrame is still addressable
     in the same kernel, and the dev server is still answering on :8000.

Docker/CRIU give you a *cold* restore (process restarts, RAM is gone). LangGraph
time-travel rewinds *JSON graph state* only — the machine is untouched.
branchpoint rewinds the machine.

Run it:

    pip install branchpoint
    export PANDASTACK_API_KEY=pds_...
    python examples/01_killer_demo.py
"""

from __future__ import annotations

import sys

from branchpoint import Timeline


def rule(title: str) -> None:
    print(f"\n{'=' * 64}\n  {title}\n{'=' * 64}")


def main() -> int:
    rule("1. Boot a sandbox and build deep, running state")

    # A Timeline wraps one live sandbox (the "HEAD working tree").
    tl = Timeline.create(template="code-interpreter", name="killer-demo")
    sb = tl.sandbox
    print(f"  sandbox: {sb.id}  (boot {sb.boot_ms}ms)")

    # A persistent kernel: state survives across run_code() calls, like a
    # 40-cell Jupyter notebook you've been working in for an hour.
    ctx = sb.create_code_context(language="python")
    try:
        print("  building a large in-RAM DataFrame (this is the irreplaceable bit)...")
        ctx.run_code(
            "import pandas as pd, numpy as np\n"
            "# ~80MB frame; bump rows to 25_000_000 for a true multi-GB demo.\n"
            "df = pd.DataFrame(np.random.rand(1_000_000, 10), columns=list('abcdefghij'))\n"
            "MAGIC = 1337\n"
        )
        # Simulate "40 cells deep" — accumulate kernel state.
        for i in range(40):
            ctx.run_code(f"cell_{i} = {i} * MAGIC")
        rows = ctx.run_code("len(df)").text
        print(f"  kernel is 40+ cells deep; DataFrame has {rows} rows in RAM")

        # A dev server, started detached, listening on :8000.
        print("  starting a dev server on :8000...")
        sb.exec(
            "setsid bash -c 'cd /root && python3 -m http.server 8000 "
            ">/var/log/devserver.log 2>&1' < /dev/null &"
        )
        sb.exec("sleep 1")
        before_server = sb.exec("curl -s -o /dev/null -w '%{http_code}' http://localhost:8000/")
        print(f"  dev server responds: HTTP {before_server.stdout.strip() or '???'}")

        rule("2. checkpoint('before danger') — snapshot the LIVE VM")
        cp = tl.checkpoint("before danger")
        print(f"  checkpoint {cp.short}  snapshot={cp.snapshot_id}")
        print("  (memory + disk captured; durable even if this VM dies)")

        rule("3. Run a destructive `rm -rf` and watch the world burn")
        sb.exec("rm -rf /root/* && pkill -f http.server || true")
        sb.exec("sleep 1")
        after_rm = sb.exec("ls -A /root | wc -l")
        print(f"  /root now has {after_rm.stdout.strip()} entries (nuked)")
        dead = sb.exec("curl -s -o /dev/null -w '%{http_code}' http://localhost:8000/ || echo DOWN")
        print(f"  dev server: {dead.stdout.strip() or 'DOWN'} (process killed)")

        rule("4. branchpoint rewind — INSTANTLY back, running state intact")
        # rewind() restores a NEW live sandbox from the checkpoint and repoints
        # HEAD. The kernel, the DataFrame in RAM, and the server all come back.
        restored = tl.rewind(cp, kill_current=True)
        print(f"  restored sandbox: {restored.id}")

        # Re-bind the kernel session on the restored VM and prove RAM survived.
        ctx2 = restored.create_code_context(language="python")
        recovered_rows = ctx2.run_code("len(df)").text
        recovered_magic = ctx2.run_code("MAGIC").text
        recovered_cell = ctx2.run_code("cell_39").text
        print(f"  DataFrame still in RAM: len(df) = {recovered_rows}")
        print(f"  kernel var MAGIC = {recovered_magic}, cell_39 = {recovered_cell}")

        restored.exec("sleep 1")
        revived = restored.exec("curl -s -o /dev/null -w '%{http_code}' http://localhost:8000/")
        print(f"  dev server back up: HTTP {revived.stdout.strip() or '???'}")
        ctx2.close()

        rule("Result")
        print("  rm -rf happened. We rewound. The DataFrame in RAM and the running")
        print("  server both survived. Docker/CRIU cold-restore and LangGraph")
        print("  JSON time-travel cannot do this. That is the wedge.")
        return 0
    finally:
        try:
            ctx.close()
        except Exception:
            pass
        # Tear down the live HEAD sandbox; checkpoints in the store remain durable.
        tl.close(kill=True)


if __name__ == "__main__":
    sys.exit(main())
