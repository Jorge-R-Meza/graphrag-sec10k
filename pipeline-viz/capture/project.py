"""Locate the my-project workspace and load its config for zero-spend replay.

Both capture scripts share this: the repo layout is fixed (pipeline-viz/ sits
next to my-project/), the recipe is fully declarative in settings.yaml, and a
replay must never carry a real credential — the tripwire makes spend
structurally impossible, the placeholder keys make it doubly so.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

CAPTURE_DIR = Path(__file__).resolve().parent
VIZ_ROOT = CAPTURE_DIR.parent
REPO_ROOT = VIZ_ROOT.parent
DEFAULT_PROJECT_ROOT = REPO_ROOT / "my-project"

# The cache key covers the model and call args, so a replay must load the
# same model block the build used. A workspace may keep an alternate
# settings file for that (settings.validation.yaml); it is preferred when
# present. Pass --config to choose explicitly.
REPLAY_CONFIG_PREFERENCE = ("settings.validation.yaml", "settings.yaml")

PLACEHOLDER_KEYS = {
    "GRAPHRAG_API_KEY": "sk-viz-capture-no-spend",
}

# A .env entry whose name contains one of these is a credential: never loaded.
_SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD")


def load_non_secret_env(project_root: Path) -> list[str]:
    """Load the workspace .env WITHOUT its credentials.

    settings.yaml reads the model name and endpoint from the environment
    (${WORK_LLM_MODEL}, ${WORK_LLM_BASE}). Both belong to the recipe the
    cache was written with, so a replay needs them. Any entry that looks
    like a credential is skipped; the placeholders are forced in afterwards.
    Returns the names that were loaded."""
    env_file = project_root / ".env"
    if not env_file.is_file():
        return []
    loaded: list[str] = []
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        name = name.removeprefix("export ").strip()
        if not name or any(m in name.upper() for m in _SECRET_MARKERS):
            continue
        os.environ[name] = value.strip().strip("'\"")
        loaded.append(name)
    return loaded


def resolve_project_root(arg: str | None) -> Path:
    root = Path(arg).resolve() if arg else DEFAULT_PROJECT_ROOT
    if not any((root / n).exists() for n in REPLAY_CONFIG_PREFERENCE):
        msg = f"error: {root} has no settings.yaml — pass --project-root"
        raise SystemExit(msg)
    return root


def resolve_config_file(project_root: Path, name: str | None) -> Path:
    if name:
        f = project_root / name
        if not f.exists():
            msg = f"error: config {f} not found"
            raise SystemExit(msg)
        return f
    for n in REPLAY_CONFIG_PREFERENCE:
        if (project_root / n).exists():
            return project_root / n
    msg = f"error: no settings file under {project_root}"
    raise SystemExit(msg)


def resolve_index_dir(project_root: Path, arg: str | None) -> Path:
    index_dir = Path(arg).resolve() if arg else project_root / "output"
    if not (index_dir / "text_units.parquet").exists():
        msg = f"error: {index_dir} is not a built index (no text_units.parquet)"
        raise SystemExit(msg)
    return index_dir


def load_project_config(config_file: Path, *, concurrency: int | None = None):
    """Load a GraphRagConfig from an explicit settings file with NO real keys.

    Only the non-secret entries of the workspace .env are loaded (model name
    and endpoint) and placeholder credentials are forced into the environment,
    so a replay cannot reach a provider even if the tripwire were absent. The
    loader chdirs into the project root so the
    relative prompt / filer-alias paths in settings.yaml resolve as in a build.
    """
    load_non_secret_env(config_file.parent)
    os.environ.update(PLACEHOLDER_KEYS)
    from graphrag.config.models.graph_rag_config import GraphRagConfig
    from graphrag_common.config import load_config as lc

    config = lc(
        config_initializer=GraphRagConfig,
        config_path=config_file,
        load_dot_env_file=False,
    )
    if concurrency is not None:
        config.concurrent_requests = concurrency
    return config


CHUNK_LIMIT_KEYS = (
    "max_chunks_per_document",
    "max_total_chunks",
    "chunk_selection",
    "chunk_sample_seed",
)


def apply_manifest_chunk_limits(config, index_dir: Path) -> dict | None:
    """Restore the build's chunk limits from the index's build_manifest.json.

    Chunk limits are the one CLI-only build knob (build_index.py
    --limit-chunks): the settings file never carries them, so replaying a
    chunk-limited index (output_sample/) from settings alone would re-chunk
    the full corpus and cache-miss every non-sampled chunk. The manifest is
    the build's audit trail — trust it over the settings file. Returns the
    applied knobs, or None for a full build (nothing to restore)."""
    mp = index_dir / "build_manifest.json"
    if not mp.exists():
        return None
    try:
        chunking = json.loads(mp.read_text()).get("chunking") or {}
    except (OSError, json.JSONDecodeError):
        return None
    applied = {k: chunking[k] for k in CHUNK_LIMIT_KEYS if k in chunking}
    if applied.get("max_chunks_per_document") is None and (
        applied.get("max_total_chunks") is None
    ):
        return None
    for k, v in applied.items():
        setattr(config.chunking, k, v)
    return applied


def redirect_storage(config, target: Path) -> None:
    """Point every writable location at ``target`` (a disposable workspace or
    the index dir being queried) so the real index is never written."""
    target.mkdir(parents=True, exist_ok=True)
    config.output_storage.base_dir = str(target)
    config.reporting.base_dir = str(target / "logs")
    if config.cache.storage is not None:
        config.cache.storage.base_dir = str(target / "cache")
    config.vector_store.db_uri = str(target / "lancedb")
