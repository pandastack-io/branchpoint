"""branchpoint integrations with external agent frameworks.

Integrations are intentionally *not* re-exported from the top-level
:mod:`branchpoint` package so that importing branchpoint never pulls in a
framework dependency. Import the adapter you want explicitly, e.g.::

    from branchpoint.integrations.langgraph import BranchpointSaver

Each adapter declares its own optional extra (see ``pyproject.toml``).
"""

from __future__ import annotations

__all__: list[str] = []
