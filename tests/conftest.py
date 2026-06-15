"""Shared pytest fixtures.

PandaStack is fully mocked here — there are no live calls anywhere in the suite.
Two wiring strategies are provided:

1. ``fake_module`` monkeypatches ``branchpoint._pandastack.sdk`` (the single SDK
   seam) to return a :class:`tests.fakes.FakeModule`. Everything in branchpoint
   that reaches the SDK (``Sandbox.create``, error translation, ``diff``'s
   ephemeral restores) goes through this, so the whole library runs offline.

2. ``fake_sandbox`` returns a bare :class:`tests.fakes.FakeSandbox` that can be
   passed straight into ``Timeline(sandbox=...)`` — the primary, most direct
   test path.

Both share one :class:`tests.fakes.SnapshotRegistry` per test so snapshot/restore
round-trips are coherent.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.fakes import FakeModule, FakeSandbox, SnapshotRegistry


@pytest.fixture(autouse=True)
def _no_real_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guard: never let a stray real credential leak into a test process."""
    monkeypatch.delenv("PANDASTACK_API_KEY", raising=False)
    monkeypatch.delenv("PANDASTACK_API", raising=False)
    monkeypatch.delenv("BRANCHPOINT_LIVE", raising=False)
    monkeypatch.delenv("BRANCHPOINT_TIMELINE", raising=False)


@pytest.fixture
def registry() -> SnapshotRegistry:
    return SnapshotRegistry()


@pytest.fixture
def fake_module(monkeypatch: pytest.MonkeyPatch, registry: SnapshotRegistry) -> FakeModule:
    """Patch the SDK seam so ``branchpoint._pandastack.sdk()`` returns a fake.

    Also patches ``translate_errors`` to translate the *fake* exception family
    (which mirrors ``pandastack.exceptions``) rather than the real one.
    """
    mod = FakeModule(registry)
    _patch_sdk(monkeypatch, mod)
    return mod


def _patch_sdk(monkeypatch: pytest.MonkeyPatch, mod: FakeModule) -> None:
    """Patch ``sdk()`` at the seam AND at every module that imported it by name.

    ``branchpoint.timeline`` does ``from ._pandastack import sdk``, binding its
    own name, so patching only the seam would miss it. We patch the seam (so
    error translation sees the fake exception family) and every by-name import.
    """
    import branchpoint._pandastack as seam

    monkeypatch.setattr(seam, "sdk", lambda: mod, raising=True)
    if hasattr(seam, "_SDK"):
        monkeypatch.setattr(seam, "_SDK", None, raising=False)

    # Patch by-name imports in any module that did `from ._pandastack import sdk`.
    import importlib

    for mod_name in ("branchpoint.timeline", "branchpoint._introspect"):
        try:
            target = importlib.import_module(mod_name)
        except ImportError:  # pragma: no cover - module may not exist yet
            continue
        if hasattr(target, "sdk"):
            monkeypatch.setattr(target, "sdk", lambda: mod, raising=True)


@pytest.fixture
def fake_sandbox(registry: SnapshotRegistry) -> FakeSandbox:
    """A standalone FakeSandbox to hand directly to ``Timeline(sandbox=...)``."""
    return FakeSandbox(registry=registry, template="code-interpreter")


@pytest.fixture
def store_path(tmp_path: Path) -> Path:
    """A throwaway JSON store path under the test's tmp dir."""
    return tmp_path / "store.json"


@pytest.fixture
def json_store(store_path: Path):
    """A fresh JSONStore rooted at a tmp path."""
    from branchpoint.store import JSONStore

    return JSONStore(store_path)


@pytest.fixture
def branchpoint_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point ``$BRANCHPOINT_HOME`` at a tmp dir so default store paths are isolated."""
    home = tmp_path / "bphome"
    home.mkdir()
    monkeypatch.setenv("BRANCHPOINT_HOME", str(home))
    return home


@pytest.fixture
def timeline(fake_sandbox: FakeSandbox, json_store):
    """A Timeline over a fake sandbox + tmp JSON store (the common harness)."""
    from branchpoint.timeline import Timeline

    return Timeline(fake_sandbox, store=json_store, name="main")


def pytest_configure(config: pytest.Config) -> None:
    # Mirror the pyproject marker so `-m live` works even if config is overridden.
    config.addinivalue_line("markers", "live: tests that hit a real PandaStack account")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip `live` tests unless BRANCHPOINT_LIVE=1 is explicitly set."""
    if os.environ.get("BRANCHPOINT_LIVE") == "1":
        return
    skip_live = pytest.mark.skip(reason="live tests require BRANCHPOINT_LIVE=1")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)
