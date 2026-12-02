# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Per-item pickle checkpoints for mid-stage crash/disconnect recovery.

Layer 3 of the recovery stack, on top of per-call retry and the JSON LLM
response cache: when a run dies mid-stage — retry budget exhausted or the
endpoint disconnects — each already-completed item survives as a pickle file
in the system temp directory, and a re-run loads it instead of re-sending the
work to the model. The JSON cache alone cannot cover this: it keys on exact
prompt content, so any prompt that embeds run-dependent context (e.g. the
evolving entity list of a relationship pass) misses after a partial re-run.

Checkpoint directories are keyed by content hashes of everything that
determines the result (corpus ids, prompts, config flags), so a config or
corpus change starts a fresh directory instead of silently reusing stale
results. Force a clean restart by deleting the relevant root under the temp
dir (`graphrag_p2/`, `graphrag_community_reports/`, `graphrag_summ/`), or set
``GRAPHRAG_CHECKPOINT_DIR`` to relocate all roots.
"""

import hashlib
import logging
import os
import pickle  # noqa: S403 -- self-written local checkpoints, not untrusted input
import re
import tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Process-wide switches, set once from config by the pipeline runner via
# configure_checkpoints(). The default (enabled, no dir override) preserves
# the env-var-driven behavior for entry points that never call configure.
_enabled: bool = True
_base_dir: str | None = None


def configure_checkpoints(enabled: bool, base_dir: str | None = None) -> None:
    """Apply the ``checkpoints`` config section to this recovery layer.

    Called once per pipeline run. ``base_dir`` (when set) wins over the
    ``GRAPHRAG_CHECKPOINT_DIR`` env var; ``enabled=False`` turns
    ``write_checkpoint`` into a no-op and makes ``load_checkpoint`` always
    miss, so every item recomputes (the JSON LLM cache still applies).
    """
    global _enabled, _base_dir  # noqa: PLW0603 -- deliberate process-wide switch
    _enabled = enabled
    _base_dir = base_dir


def md5_hex(data: str) -> str:
    """Deterministic hex digest for checkpoint keys (not security-sensitive)."""
    return hashlib.md5(  # noqa: S324 -- content fingerprint, not authentication
        data.encode("utf-8")
    ).hexdigest()


def safe_name(value: str) -> str:
    """Filesystem-safe, collision-free filename component for an item id.

    The readable prefix keeps directories greppable; the hash suffix keeps two
    ids that sanitize identically (or exceed the length cap) from colliding.
    """
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value)[:60]
    return f"{cleaned}_{md5_hex(value)[:8]}"


def checkpoint_dir(root: str, key: str) -> Path:
    """Create (if needed) and return ``<base>/<root>/<key>/``.

    The base is the configured ``checkpoints.dir`` when set, else the
    ``GRAPHRAG_CHECKPOINT_DIR`` env var, else the system temp directory.
    """
    base = (
        _base_dir or os.environ.get("GRAPHRAG_CHECKPOINT_DIR") or tempfile.gettempdir()
    )
    path = Path(base) / root / key
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_checkpoint(path: Path, obj: Any) -> None:
    """Atomically persist one item: write to ``.tmp``, then rename into place.

    A crash mid-write leaves only a ``.tmp`` file, never a truncated ``.pkl``,
    so resume never loads a half-written checkpoint. Failures are logged and
    swallowed — checkpointing must never fail the pipeline it protects.
    """
    if not _enabled:
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp.open("wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        Path(tmp).replace(path)
    except Exception:
        logger.warning("failed to write checkpoint %s", path, exc_info=True)
        tmp.unlink(missing_ok=True)


def load_checkpoint(path: Path) -> Any | None:
    """Load one checkpoint, or None if absent or unreadable.

    An unreadable file (partial write from a hard kill, version skew) is
    treated as missing — the item is simply recomputed.
    """
    if not _enabled:
        return None
    if not path.is_file():
        return None
    try:
        with path.open("rb") as f:
            # Checkpoints are written exclusively by this process family into
            # the user's own temp dir — trusted local data, not untrusted input.
            return pickle.load(f)  # noqa: S301
    except Exception:
        logger.warning("discarding unreadable checkpoint %s", path, exc_info=True)
        return None
