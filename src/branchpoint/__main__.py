"""Enable ``python -m branchpoint`` as an alias for the ``branchpoint`` CLI."""

from __future__ import annotations

from branchpoint.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())
