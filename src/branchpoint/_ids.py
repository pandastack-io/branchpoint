"""Short, git-style content-addressed id generation.

A checkpoint id is a truncated SHA-256 over its content-defining fields
(snapshot id + lineage + label + timestamp). This makes identical re-runs
collide deterministically (idempotent re-record) while normal use practically
never collides. On the astronomically unlikely 8-char collision within one DAG,
:class:`~branchpoint.dag.CheckpointDAG` lengthens the id to 12 chars; this
module exposes both lengths.
"""

from __future__ import annotations

import hashlib

__all__ = [
    "SHORT_LEN",
    "LONG_LEN",
    "checkpoint_id",
    "content_hash",
]

#: Default short id length (git's default short-hash length).
SHORT_LEN = 8

#: Fallback length used when a short id collides within a single DAG.
LONG_LEN = 12


def content_hash(
    snapshot_id: str,
    parent_id: str | None,
    label: str,
    created_at: str,
) -> str:
    """Return the full hex SHA-256 digest over a checkpoint's content fields.

    The hashed payload is the four fields joined by newlines, with ``parent_id``
    normalised to the empty string when ``None`` so the root hashes stably::

        sha256(f"{snapshot_id}\\n{parent_id or ''}\\n{label}\\n{created_at}")

    Args:
        snapshot_id: PandaStack snapshot id captured by ``sb.snapshot()``.
        parent_id: Parent checkpoint id, or ``None`` for the root.
        label: Human-readable checkpoint label.
        created_at: ISO-8601 UTC creation timestamp.

    Returns:
        The full 64-character lowercase hex digest.
    """
    payload = f"{snapshot_id}\n{parent_id or ''}\n{label}\n{created_at}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def checkpoint_id(
    snapshot_id: str,
    parent_id: str | None,
    label: str,
    created_at: str,
    *,
    length: int = SHORT_LEN,
) -> str:
    """Derive a short content id for a checkpoint.

    Args:
        snapshot_id: PandaStack snapshot id captured by ``sb.snapshot()``.
        parent_id: Parent checkpoint id, or ``None`` for the root.
        label: Human-readable checkpoint label.
        created_at: ISO-8601 UTC creation timestamp.
        length: Number of leading hex chars to keep. Defaults to
            :data:`SHORT_LEN` (8); pass :data:`LONG_LEN` (12) to disambiguate a
            short-id collision.

    Returns:
        The first ``length`` characters of the content hash.

    Raises:
        ValueError: If ``length`` is not in ``1..64``.
    """
    if not 1 <= length <= 64:
        raise ValueError(f"id length must be in 1..64, got {length}")
    return content_hash(snapshot_id, parent_id, label, created_at)[:length]
