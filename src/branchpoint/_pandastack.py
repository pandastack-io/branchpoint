"""The single seam between branchpoint and the PandaStack SDK.

Everything that touches ``pandastack`` goes through here. This gives us exactly
one place to:

* lazily import the SDK (so the package imports fine without it installed, and
  so tests can monkeypatch the module),
* translate ``pandastack.exceptions.*`` into the branchpoint error family
  (``NotFoundError`` -> :class:`~branchpoint.errors.SandboxLost`, everything else
  -> :class:`~branchpoint.errors.SDKError`), and
* configure a default client from explicit args or environment.

Tests override :func:`sdk` (or pass a ``Sandbox``-shaped fake straight into
``Timeline(...)``, which is the primary path) so CI never makes a live call.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, TypeVar, cast

from .errors import SandboxLost, SDKError

__all__ = ["sdk", "configure_client", "translate_errors"]

F = TypeVar("F", bound=Callable[..., Any])

_INSTALL_HINT = "The 'pandastack' package is required. Install it with: pip install pandastack"


def sdk() -> Any:
    """Return the lazily-imported ``pandastack`` module.

    Importing is deferred to call time so that simply importing branchpoint does
    not require the SDK, and so the test suite can monkeypatch this function to
    return an in-memory fake module.

    Returns:
        The imported ``pandastack`` module.

    Raises:
        SDKError: If ``pandastack`` is not installed, with an install hint.
    """
    try:
        import pandastack  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - exercised via monkeypatch in tests
        raise SDKError(_INSTALL_HINT) from exc
    return pandastack


def _exceptions() -> Any:
    """Return the SDK's ``exceptions`` submodule (via :func:`sdk`)."""
    module = sdk()
    exc_mod = getattr(module, "exceptions", None)
    if exc_mod is None:  # pragma: no cover - defensive; real SDK always has it
        import pandastack.exceptions as exc_mod  # type: ignore[import-not-found,no-redef]
    return exc_mod


def configure_client(
    api_url: str | None = None,
    api_key: str | None = None,
) -> None:
    """Build and install a default PandaStack client.

    If both arguments are ``None`` and a default client already exists, this is
    a no-op -- the SDK reads ``PANDASTACK_API_KEY`` / ``PANDASTACK_API`` from the
    environment on its own, and we only intervene when the caller passes
    explicit credentials.

    Args:
        api_url: Override the API base URL (else SDK reads ``PANDASTACK_API``).
        api_key: Override the API key (else SDK reads ``PANDASTACK_API_KEY``).

    Raises:
        SDKError: If client construction fails.
    """
    module = sdk()
    if api_url is None and api_key is None:
        get_default = getattr(module, "get_default_client", None)
        if get_default is not None:
            try:
                if get_default() is not None:
                    return
            except Exception:
                # No default yet; fall through to construct one from env.
                pass
        # Construct a default-from-env client so credential errors surface here.
        try:
            client = module.Client()
            module.set_default_client(client)
        except Exception as exc:  # pragma: no cover - depends on SDK internals
            raise SDKError(f"failed to configure default PandaStack client: {exc}") from exc
        return

    try:
        client = module.Client(api_url=api_url, api_key=api_key)
        module.set_default_client(client)
    except Exception as exc:  # pragma: no cover - depends on SDK internals
        raise SDKError(f"failed to configure PandaStack client: {exc}") from exc


def translate_errors(fn: F) -> F:
    """Decorator that maps SDK exceptions into the branchpoint error family.

    ``NotFoundError`` becomes :class:`~branchpoint.errors.SandboxLost`; any other
    ``PandastackError`` becomes :class:`~branchpoint.errors.SDKError`. The
    original exception is chained as ``__cause__``. Non-SDK exceptions (and
    branchpoint errors raised inside ``fn``) pass through untouched.

    Args:
        fn: A callable that may invoke the SDK.

    Returns:
        The wrapped callable.
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            translated = _translate(exc)
            if translated is None:
                raise
            raise translated from exc

    return cast(F, wrapper)


def _translate(exc: BaseException) -> Exception | None:
    """Return the branchpoint error for an SDK exception, or ``None``.

    Returns ``None`` for exceptions that are not part of the SDK's error family
    (including branchpoint's own errors), signalling the caller to re-raise the
    original unchanged.
    """
    try:
        exc_mod = _exceptions()
    except SDKError:
        # SDK not importable at all -> can't be an SDK exception we recognise.
        return None

    not_found = getattr(exc_mod, "NotFoundError", None)
    base = getattr(exc_mod, "PandastackError", None)

    if not_found is not None and isinstance(exc, not_found):
        return SandboxLost(str(exc) or "sandbox not found")
    if base is not None and isinstance(exc, base):
        return SDKError(str(exc) or exc.__class__.__name__)
    return None
