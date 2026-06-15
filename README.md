# branchpoint

**git for your agent's entire OS.**

Checkpoint, rewind, branch, and diff an AI agent's **running** state — memory +
disk + kernel — not just its conversation. Built on [PandaStack](https://pandastack.ai).
MIT licensed.

[![CI](https://github.com/pandastack-io/branchpoint/actions/workflows/ci.yml/badge.svg)](https://github.com/pandastack-io/branchpoint/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/branchpoint.svg)](https://pypi.org/project/branchpoint/)
[![Python](https://img.shields.io/pypi/pyversions/branchpoint.svg)](https://pypi.org/project/branchpoint/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)

---

## The killer demo: `rm -rf` → rewind, and your RAM survives

Your agent is 40 cells deep in a Jupyter kernel. There's a **2 GB DataFrame in
RAM** and a dev server answering on `:8000`. Then the agent runs a destructive
`rm -rf`.

With branchpoint, you rewind — and you are **instantly back**: the DataFrame is
still addressable *in the same kernel*, and the server is still running.

<!-- asciinema: replace with the recorded cast once published -->
<!-- [![asciicast](https://asciinema.org/a/REPLACE_ME.svg)](https://asciinema.org/a/REPLACE_ME) -->

> 🎬 **Demo recording:** _asciinema cast coming soon — `examples/01_killer_demo.py`
> is the script it records._

```python
from branchpoint import Timeline

tl = Timeline.create(template="code-interpreter")
sb = tl.sandbox

# Build deep, *running* state: a persistent kernel + a big in-RAM DataFrame.
ctx = sb.create_code_context()
ctx.run_code("import pandas as pd, numpy as np")
ctx.run_code("df = pd.DataFrame(np.random.rand(25_000_000, 10))")   # ~2 GB in RAM
for i in range(40):
    ctx.run_code(f"cell_{i} = {i}")                                  # 40 cells deep

# Start a dev server on :8000 (a real running process).
sb.exec("setsid python3 -m http.server 8000 >/var/log/dev.log 2>&1 &")

# Snapshot the LIVE VM — memory + disk + kernel.
cp = tl.checkpoint("before danger")

# ☠️  The agent does something catastrophic.
sb.exec("rm -rf /root/* && pkill -f http.server")

# git for your OS: check out the moment before the blast.
restored = tl.rewind(cp)

# The DataFrame is still in RAM. The server is still up.
ctx2 = restored.create_code_context()
print(ctx2.run_code("len(df)").text)        # -> 25000000   (RAM survived)
print(restored.exec("curl -s -o /dev/null -w '%{http_code}' localhost:8000").stdout)  # -> 200
```

**Why nothing else does this:**

| Tool | Rewinds… | Your 2 GB DataFrame in RAM | Your running server |
|------|----------|----------------------------|---------------------|
| Docker / CRIU | a *cold* container restore | ❌ process restarts, RAM gone | ❌ |
| LangGraph time-travel | JSON graph state only | ❌ never touches the machine | ❌ |
| **branchpoint** | the **running machine** | ✅ same kernel, RAM intact | ✅ still answering |

The irreplaceable primitive is PandaStack's live CoW fork/snapshot of a running
Firecracker microVM. branchpoint puts a git-shaped API on top of it.

---

## Install

```bash
pip install branchpoint
export PANDASTACK_API_KEY=pds_...        # get one at https://pandastack.ai
# optional: a custom API base
# export PANDASTACK_API=https://api.pandastack.ai
```

LangGraph adapter (optional):

```bash
pip install 'branchpoint[langgraph]'
```

Requires Python 3.10+. branchpoint is a thin, fully-typed layer over the
PandaStack Python SDK — it needs a PandaStack account (it is **not** a local-only
CRIU wrapper).

---

## How it works

branchpoint maps two PandaStack primitives onto two git concepts. Getting these
two straight is the whole mental model:

```
  Timeline  ── holds one LIVE sandbox (the "HEAD working tree")
     │
     │  checkpoint(label)
     │      └─ sb.snapshot() -> durable, content-addressed snapshot id
     ▼
  Checkpoint  ── a DAG node: { id, snapshot_id, parent_id, label, step, ... }
     │            (serializable; survives the sandbox dying)
     ▼
  CheckpointStore (JSON, atomic + locked, ~/.branchpoint/store.json)
     │
     ▼
  CheckpointDAG  ── parent_id edges -> git-log-style history
```

- **`checkpoint()`** calls `sb.snapshot()` — a **durable** memory+disk snapshot.
  This is the thing that survives a crash. It's what you can come back to days
  later, even on another host.
- **`rewind()`** restores a **new live sandbox** from a checkpoint's snapshot
  (`Sandbox.create(from_snapshot=...)`). It never mutates a sandbox in place —
  git semantics: you check out into a new working tree. It repoints HEAD but
  keeps history (non-destructive, unlike `git reset --hard`).
- **`branch()`** diverges **N live forks** from a checkpoint via PandaStack's
  same-host CoW `fork()` / `fork_tree()` (~400 ms), *without* moving HEAD.
- **`diff()`** restores two checkpoints ephemerally, probes each VM with
  scriptable `find`/`ps` commands, structurally diffs filesystem + processes,
  then tears the ephemeral sandboxes down.

```
 checkpoint  →  durable snapshot      (sb.snapshot)        survives the VM dying
 branch      →  live same-host fork   (sb.fork/fork_tree)  ~400ms, ephemeral
 rewind      →  restore from snapshot  (create(from_snapshot=…))  durable, correct
```

### Why `rewind` restores from a snapshot instead of forking

`rewind` has to work **after** the producing sandbox died — that's the entire
point (you ran `rm -rf` and may have crashed the box). So it restores from the
durable snapshot, which is correct even cross-host. If you want the instant
~400 ms path and the producing sandbox is still alive, use `branch(head)` to get
a live fork. (A `prefer_fork=True` fast path on `rewind` is on the roadmap.)

---

## API

### `Timeline` — the object you hold

```python
from branchpoint import Timeline

tl = Timeline.create(template="code-interpreter", name="main")   # new live sandbox
tl = Timeline.attach("sbx_123", name="main")                     # wrap an existing one
tl = Timeline(my_sandbox, name="main")                           # wrap a Sandbox you hold

cp   = tl.checkpoint("before danger", step=40, metadata={"k": "v"})  # -> Checkpoint
sbx  = tl.rewind(cp)              # -> new live Sandbox, HEAD repointed (default: HEAD)
forks = tl.branch(cp, n=8)        # -> 8 live Sandboxes diverging from cp (HEAD unchanged)
dag  = tl.log()                   # -> CheckpointDAG (git-log style)
d    = tl.diff(a, b)              # -> Diff (filesystem + process divergence)
sbx  = tl.checkout("a1b2c3d4")    # -> live Sandbox at a ref (full id / prefix / HEAD)
tl.close(kill=True)               # flush store; optionally kill the live sandbox
```

`branch(n)` fans out beyond PandaStack's `fork_tree` cap of **16** by looping in
batches — you can ask for `n=50` and branchpoint never passes `n > 16` to the
SDK.

### Auto-checkpoint an agent loop

```python
from branchpoint import autocheckpoint, checkpoint_each

@autocheckpoint(tl, every=1, on_error="checkpoint")
def agent_step(observation):
    ...   # the VM is snapshotted after each call — even if it raises

# or, for manual loops:
with checkpoint_each(tl) as rec:
    for i, task in enumerate(tasks):
        run(task)
        rec.checkpoint(label=f"task {i}")     # auto-incrementing step index
```

### Garbage collection

```python
from branchpoint import GarbageCollector, RetentionPolicy

gc = GarbageCollector(tl.store, RetentionPolicy(keep_last=20, keep_labeled=True))
result = gc.run("main", dry_run=True)
print(result.removed, result.orphaned_snapshots, result.kept)
```

### CLI

```bash
branchpoint log                       # git-log-style DAG (--json, --max N)
branchpoint checkout a1b2c3d4         # live sandbox at a ref (prefix / HEAD / HEAD~k)
branchpoint rewind HEAD~1             # restore + repoint HEAD (--kill-current)
branchpoint branch a1b2c3d4 -n 8      # N live forks (--json)
branchpoint diff a1b2 c3d4            # fs + process diff (--paths, --no-processes, --json)
branchpoint gc --keep-last 20 --dry-run
```

Global flags: `--store PATH`, `--timeline NAME` (or `$BRANCHPOINT_TIMELINE`),
`--json`, `--no-color`, `-v`. Color auto-disables when not a TTY or when
`NO_COLOR` is set. Exit codes: `0` ok, `1` user error, `2` usage, `3` SDK/sandbox
failure.

### LangGraph adapter

LangGraph checkpointers persist *graph state* (JSON). branchpoint persists the
*running VM*. The adapter does both — it delegates JSON persistence to an inner
saver and snapshots the VM alongside each super-step, so you can rewind the
**machine** to any graph step:

```python
from branchpoint import Timeline
from branchpoint.integrations.langgraph import BranchpointSaver

saver = BranchpointSaver(Timeline.create())
graph = builder.compile(checkpointer=saver)
graph.invoke({"input": "..."}, {"configurable": {"thread_id": "t1"}})

# Time-travel the OS to the moment of a specific graph step:
saver.rewind_to("<langgraph-checkpoint-id>")
```

---

## When **not** to use branchpoint (read this)

branchpoint is interactive branch / rewind / diff that you `pip install`. It is
**not** a 1000-node, millisecond-per-node search engine. Be honest with yourself:

- **Not for massive-scale tree search.** Same-host fork is ~400 ms and
  `fork_tree` caps at 16. This is built for *interactive* branch/rewind/diff with
  tens of branches, not thousands. If you need a millisecond-per-node MCTS over
  1000 nodes, this is the wrong tool.
- **Not a conversation-history database.** Versioning the transcript / agent
  memory is what LangGraph checkpointers and vector memory are for. branchpoint
  versions the *machine* — use it **alongside** them (see the adapter).
- **Cross-host rewind is slower.** Restoring from a snapshot can pull bytes from
  GCS. For instant divergence, keep the producing sandbox alive and use
  `branch()` (same-host live fork) instead of `rewind()`.
- **It needs a PandaStack account** (`PANDASTACK_API_KEY`). It is not a
  local-only CRIU wrapper — the live CoW fork/snapshot of a running Firecracker
  microVM is the irreplaceable primitive, and that lives in PandaStack.
- **v0.1 does not delete PandaStack snapshot bytes during GC.** There's no SDK
  method for it yet. `gc` prunes the local DAG and **reports** orphaned snapshot
  ids; reclaiming the underlying bytes is a PandaStack-side / future-SDK concern.

---

## Development

```bash
git clone https://github.com/pandastack-io/branchpoint
cd branchpoint
pip install -e ".[dev]"

ruff check . && ruff format --check .
mypy src
pytest                       # fully mocked — no PandaStack account needed
pytest -m live tests/integration   # opt-in, needs BRANCHPOINT_LIVE=1 + a key
```

The whole test suite mocks the PandaStack SDK — CI runs offline with no secrets.
See [`tests/integration/README.md`](tests/integration/README.md) for the opt-in
live smoke tests.

---

## License

MIT © 2026 PandaStack contributors. See [LICENSE](./LICENSE).
