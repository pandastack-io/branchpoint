"""branchpoint command-line interface.

The CLI is a thin presentation shell over the :mod:`branchpoint` library. All
business logic lives in the library; :mod:`branchpoint.cli.commands` only
constructs library objects, calls their public verbs, and renders the result.

Entry point: :func:`branchpoint.cli.main.main` (wired as the ``branchpoint``
console script in ``pyproject.toml``).
"""

from __future__ import annotations

from .main import main

__all__ = ["main"]
