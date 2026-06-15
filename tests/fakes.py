"""In-memory PandaStack test double.

This is the linchpin of the branchpoint test suite: a faithful, offline double
of the *verified* PandaStack SDK surface that branchpoint depends on. No HTTP,
no real VMs, no credentials. It models the semantics that matter:

* ``snapshot()`` returns a fresh snapshot id and **deep-copies** the current
  fake VM state (files + processes) into a module-level snapshot registry, so a
  later ``Sandbox.create(from_snapshot=id)`` reconstructs *that* state. This is
  how the diff/rewind tests get real structured data without a VM.
* ``fork()`` / ``fork_tree(n)`` deep-copy live state into new sandbox(es) and
  enforce the real ``n <= 16`` hard cap (raising otherwise) so the fan-out
  logic in ``Timeline.branch`` is genuinely tested.
* ``exec(cmd)`` is a tiny dispatcher that recognizes the exact probe commands
  branchpoint emits (``find ... -printf ...`` and ``ps -eo ...``) and renders
  matching stdout from the fake VM state; unknown commands return a configurable
  canned :class:`ExecResult`.
* ``create(from_snapshot=...)`` rebuilds a sandbox from the snapshot registry.
* ``kill()`` marks the sandbox dead so ``SandboxLost`` paths can be exercised.
* Failure injection (``fake.fail_next("snapshot", err)``) drives the
  error-translation tests in :mod:`tests.test_errors`.

The fakes are wired into the package two ways (see ``conftest.py``):
  (a) passed directly as a ``Sandbox``-shaped object into ``Timeline(...)``;
  (b) by monkeypatching ``branchpoint._pandastack.sdk()`` to return a fake module
      exposing ``Sandbox``, ``Client``, ``set_default_client`` and ``exceptions``.
"""

from __future__ import annotations

import copy
import itertools
import shlex
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Exception family — mirrors pandastack.exceptions so error translation works.
# ---------------------------------------------------------------------------
class PandastackError(Exception):
    """Base, mirrors pandastack.exceptions.PandastackError."""


class AuthError(PandastackError):
    pass


class NotFoundError(PandastackError):
    pass


class BadRequestError(PandastackError):
    pass


class ServerError(PandastackError):
    pass


class ConnectionError(PandastackError):  # noqa: A001 - matches SDK name
    pass


class SandboxTimeout(PandastackError):
    pass


class CommandFailed(PandastackError):
    def __init__(self, message: str, *, exit_code: int, stdout: str = "", stderr: str = "") -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr


class _ExceptionsModule:
    """A stand-in for ``pandastack.exceptions`` (an object with the classes)."""

    PandastackError = PandastackError
    AuthError = AuthError
    NotFoundError = NotFoundError
    BadRequestError = BadRequestError
    ServerError = ServerError
    ConnectionError = ConnectionError
    SandboxTimeout = SandboxTimeout
    CommandFailed = CommandFailed


# ---------------------------------------------------------------------------
# ExecResult — same shape as pandastack.ExecResult.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExecResult:
    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    duration_ms: int = 0


# ---------------------------------------------------------------------------
# Fake VM state: files + processes. Deep-copied on snapshot/fork.
# ---------------------------------------------------------------------------
@dataclass
class FakeFile:
    """A file or directory in the fake VM, parsed by the ``find`` probe."""

    path: str
    ftype: str = "f"  # 'f' file, 'd' directory, 'l' symlink (matches find %y)
    size: int = 0
    mtime: float = 1000.0  # epoch seconds; find %T@ is a float


@dataclass
class FakeProcess:
    """A process in the fake VM, parsed by the ``ps`` probe."""

    pid: int
    comm: str
    args: str


@dataclass
class VMState:
    """The mutable, deep-copyable state of a fake VM."""

    files: dict[str, FakeFile] = field(default_factory=dict)
    processes: list[FakeProcess] = field(default_factory=list)

    def clone(self) -> VMState:
        return copy.deepcopy(self)


def default_vm_state() -> VMState:
    """A small but realistic starting state used by most fixtures."""
    return VMState(
        files={
            "/root": FakeFile("/root", "d", 4096, 1000.0),
            "/root/notebook.ipynb": FakeFile("/root/notebook.ipynb", "f", 2048, 1000.0),
            "/root/data.csv": FakeFile("/root/data.csv", "f", 1_000_000, 1000.0),
            "/tmp": FakeFile("/tmp", "d", 4096, 1000.0),
        },
        processes=[
            FakeProcess(1, "init", "/sbin/init"),
            FakeProcess(42, "python3", "python3 -m server --port 8000"),
        ],
    )


# ---------------------------------------------------------------------------
# Snapshot registry — shared across all fakes in a test (reset per test).
# ---------------------------------------------------------------------------
class SnapshotRegistry:
    """Maps snapshot id -> (template, VMState). Reset between tests."""

    def __init__(self) -> None:
        self._snaps: dict[str, tuple[str, VMState]] = {}
        self._counter = itertools.count(1)

    def put(self, template: str, state: VMState) -> str:
        snap_id = f"snap_{next(self._counter):04d}"
        self._snaps[snap_id] = (template, state.clone())
        return snap_id

    def get(self, snap_id: str) -> tuple[str, VMState]:
        if snap_id not in self._snaps:
            raise NotFoundError(f"snapshot not found: {snap_id}")
        template, state = self._snaps[snap_id]
        return template, state.clone()

    def __contains__(self, snap_id: str) -> bool:
        return snap_id in self._snaps


# ---------------------------------------------------------------------------
# FakeSandbox — the @dataclass-shaped Sandbox double.
# ---------------------------------------------------------------------------
_sandbox_counter = itertools.count(1)


class FakeSandbox:
    """A double for ``pandastack.Sandbox`` modelling the methods branchpoint uses.

    Carries a :class:`VMState` so that snapshot/fork/exec behave coherently:
    a forked or restored sandbox sees the same files/processes the parent had at
    the moment of the fork/snapshot.
    """

    default_template = "code-interpreter"

    def __init__(
        self,
        *,
        registry: SnapshotRegistry,
        template: str = "code-interpreter",
        state: VMState | None = None,
        sandbox_id: str | None = None,
        cpu: int = 2,
        memory_mb: int = 2048,
        from_snapshot: str | None = None,
        metadata: dict[str, str] | None = None,
    ) -> None:
        self._registry = registry
        self.id = sandbox_id or f"sbx_{next(_sandbox_counter):04d}"
        self.template = template
        self.cpu = cpu
        self.memory_mb = memory_mb
        self.status = "running"
        self.guest_ip = "10.200.0.2"
        self.created_at = "2026-06-15T00:00:00Z"
        self.metadata = dict(metadata or {})
        self.from_snapshot = from_snapshot
        self.boot_ms = 179
        self.boot_mode = "snapshot"
        self.persistent = False

        self.state: VMState = state if state is not None else default_vm_state()
        self.alive = True

        # --- test bookkeeping / inspection hooks ---
        self.snapshot_calls = 0
        self.fork_calls: list[int] = []  # records the `count` arg of each fork_tree call
        self.exec_log: list[str] = []
        self.killed = False
        self.promoted = False

        # --- failure injection: op name -> queue of exceptions to raise ---
        self._failures: dict[str, list[Exception]] = {}
        # --- canned response for unrecognized exec commands ---
        self.canned_exec = ExecResult(stdout="", stderr="", exit_code=0)

    # -- failure injection -------------------------------------------------
    def fail_next(self, op: str, exc: Exception) -> None:
        """Make the next call to ``op`` (e.g. "snapshot", "fork", "exec") raise."""
        self._failures.setdefault(op, []).append(exc)

    def _maybe_fail(self, op: str) -> None:
        queue = self._failures.get(op)
        if queue:
            raise queue.pop(0)

    def _check_alive(self) -> None:
        if not self.alive:
            raise NotFoundError(f"sandbox not found: {self.id}")

    # -- the verified SDK surface branchpoint depends on -------------------
    def snapshot(self) -> str:
        self._maybe_fail("snapshot")
        self._check_alive()
        self.snapshot_calls += 1
        return self._registry.put(self.template, self.state)

    def fork(self, metadata: dict[str, str] | None = None) -> FakeSandbox:
        self._maybe_fail("fork")
        self._check_alive()
        self.fork_calls.append(1)
        return FakeSandbox(
            registry=self._registry,
            template=self.template,
            state=self.state.clone(),
            cpu=self.cpu,
            memory_mb=self.memory_mb,
            metadata=metadata,
        )

    def fork_tree(self, count: int, metadata: dict[str, str] | None = None) -> list[FakeSandbox]:
        self._maybe_fail("fork_tree")
        self._check_alive()
        # Enforce the real hard cap so the fan-out logic is genuinely tested.
        if count > 16:
            raise BadRequestError(f"fork_tree count must be <= 16, got {count}")
        if count < 1:
            raise BadRequestError(f"fork_tree count must be >= 1, got {count}")
        self.fork_calls.append(count)
        return [
            FakeSandbox(
                registry=self._registry,
                template=self.template,
                state=self.state.clone(),
                cpu=self.cpu,
                memory_mb=self.memory_mb,
                metadata=metadata,
            )
            for _ in range(count)
        ]

    def exec(self, cmd: str, timeout_seconds: int | None = None, check: bool = False) -> ExecResult:
        self._maybe_fail("exec")
        self._check_alive()
        self.exec_log.append(cmd)
        result = self._dispatch_exec(cmd)
        if check and result.exit_code != 0:
            raise CommandFailed(
                f"command exited with code {result.exit_code}: {cmd}",
                exit_code=result.exit_code,
                stdout=result.stdout,
                stderr=result.stderr,
            )
        return result

    def kill(self) -> None:
        self._maybe_fail("kill")
        self.alive = False
        self.killed = True
        self.status = "killed"

    def promote(self) -> None:
        self.promoted = True

    def set_ttl(self, seconds: int) -> dict[str, Any]:
        return {"ttl_seconds": seconds}

    def set_persistent(self, persistent: bool) -> dict[str, Any]:
        self.persistent = persistent
        return {"persistent": persistent}

    def refresh(self) -> FakeSandbox:
        return self

    # -- exec dispatcher ---------------------------------------------------
    def _dispatch_exec(self, cmd: str) -> ExecResult:
        # Filesystem probe: find <path> -xdev -printf '%y\t%s\t%T@\t%p\n'
        if cmd.startswith("find ") and "-printf" in cmd:
            return ExecResult(stdout=self._render_find(cmd), exit_code=0)
        # Process probe: ps -eo pid=,comm=,args=
        if cmd.startswith("ps ") and "-eo" in cmd:
            return ExecResult(stdout=self._render_ps(), exit_code=0)
        return self.canned_exec

    def _render_find(self, cmd: str) -> str:
        """Emit `%y\\t%s\\t%T@\\t%p` lines for files under the probed path(s)."""
        # Extract the path argument(s): everything between "find" and the first flag.
        try:
            tokens = shlex.split(cmd)
        except ValueError:
            tokens = cmd.split()
        paths: list[str] = []
        for tok in tokens[1:]:
            if tok.startswith("-"):
                break
            paths.append(tok)
        if not paths:
            paths = ["/"]
        lines: list[str] = []
        for root in paths:
            for path, ff in sorted(self.state.files.items()):
                if path == root or path.startswith(root.rstrip("/") + "/"):
                    # find prints mtime as a float epoch (%T@); match that format.
                    lines.append(f"{ff.ftype}\t{ff.size}\t{ff.mtime:.7f}\t{path}")
        return "\n".join(lines) + ("\n" if lines else "")

    def _render_ps(self) -> str:
        """Emit `pid comm args` lines (whitespace-separated, like ps -o =)."""
        lines = [f"{p.pid} {p.comm} {p.args}" for p in self.state.processes]
        return "\n".join(lines) + ("\n" if lines else "")


# ---------------------------------------------------------------------------
# FakeClient — a double for pandastack.Client.
# ---------------------------------------------------------------------------
class FakeClient:
    def __init__(
        self,
        api_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.api_url = api_url or "https://api.pandastack.ai"
        self.api_key = api_key
        self.timeout = timeout


# ---------------------------------------------------------------------------
# FakeSandboxFactory — provides the classmethods branchpoint calls on Sandbox.
#
# Used as the `Sandbox` attribute of the fake module so that
# ``Sandbox.create(...)`` / ``Sandbox.get(...)`` route through a registry.
# ---------------------------------------------------------------------------
class FakeSandboxFactory:
    """Stand-in for the ``Sandbox`` class exposing the classmethods we use.

    Instances of created sandboxes are :class:`FakeSandbox`. ``create`` honors
    ``from_snapshot`` by rebuilding state from the shared registry; otherwise it
    hands back a fresh default-state sandbox.
    """

    default_template = "code-interpreter"

    def __init__(self, registry: SnapshotRegistry) -> None:
        self._registry = registry
        self._by_id: dict[str, FakeSandbox] = {}
        # Hook for create-failure injection (op name "create").
        self._failures: list[Exception] = []
        # Records the kwargs of every create() call for assertions.
        self.create_calls: list[dict[str, Any]] = []

    def fail_create_next(self, exc: Exception) -> None:
        self._failures.append(exc)

    def register(self, sb: FakeSandbox) -> FakeSandbox:
        self._by_id[sb.id] = sb
        return sb

    def create(
        self,
        template: str = "code-interpreter",
        cpu: int | None = None,
        memory_mb: int | None = None,
        metadata: dict[str, str] | None = None,
        ttl_seconds: int | None = None,
        persistent: bool = False,
        from_snapshot: str | None = None,
        volumes: list[dict[str, Any]] | None = None,
    ) -> FakeSandbox:
        self.create_calls.append(
            {
                "template": template,
                "cpu": cpu,
                "memory_mb": memory_mb,
                "metadata": dict(metadata or {}),
                "ttl_seconds": ttl_seconds,
                "persistent": persistent,
                "from_snapshot": from_snapshot,
                "volumes": volumes,
            }
        )
        if self._failures:
            raise self._failures.pop(0)
        if from_snapshot is not None:
            snap_template, state = self._registry.get(from_snapshot)
            sb = FakeSandbox(
                registry=self._registry,
                template=template or snap_template,
                state=state,
                cpu=cpu or 2,
                memory_mb=memory_mb or 2048,
                from_snapshot=from_snapshot,
                metadata=metadata,
            )
        else:
            sb = FakeSandbox(
                registry=self._registry,
                template=template,
                cpu=cpu or 2,
                memory_mb=memory_mb or 2048,
                metadata=metadata,
            )
        return self.register(sb)

    def get(self, sandbox_id: str) -> FakeSandbox:
        sb = self._by_id.get(sandbox_id)
        if sb is None or not sb.alive:
            raise NotFoundError(f"sandbox not found: {sandbox_id}")
        return sb

    def list(self) -> list[FakeSandbox]:
        return [sb for sb in self._by_id.values() if sb.alive]


# ---------------------------------------------------------------------------
# FakeModule — a stand-in for the `pandastack` module returned by sdk().
# ---------------------------------------------------------------------------
class FakeModule:
    """A minimal stand-in for the ``pandastack`` module, returned by ``sdk()``.

    Exposes the attributes branchpoint reaches for: ``Sandbox`` (the factory),
    ``Client``, ``set_default_client`` and ``exceptions``.
    """

    def __init__(self, registry: SnapshotRegistry | None = None) -> None:
        self.registry = registry or SnapshotRegistry()
        self.Sandbox = FakeSandboxFactory(self.registry)
        self.Client = FakeClient
        self.exceptions = _ExceptionsModule()
        self._default_client: FakeClient | None = None
        self.set_default_client_calls: list[Any] = []

    def set_default_client(self, client: Any) -> None:
        self.set_default_client_calls.append(client)
        self._default_client = client

    def get_default_client(self) -> FakeClient | None:
        return self._default_client


# ---------------------------------------------------------------------------
# Helpers used by tests.
# ---------------------------------------------------------------------------
def make_failure(kind: str, message: str = "boom") -> Exception:
    """Build a fake pandastack exception of the named kind."""
    mapping: dict[str, Callable[[str], Exception]] = {
        "not_found": NotFoundError,
        "server": ServerError,
        "auth": AuthError,
        "bad_request": BadRequestError,
        "base": PandastackError,
    }
    return mapping[kind](message)
