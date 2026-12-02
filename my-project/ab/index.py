"""Index a corpus into an experiment directory using *that variant's* prompts.

Usage:
    python -m ab.index <variant_name>
    python -m ab.index <variant_name> --from baseline       # seed prompts from another variant
    python -m ab.index <variant_name> --notes "tighter entity_types"

Each variant lives at ``experiments/<name>/`` and owns:
    prompts/         — the prompts this variant was indexed with
    cache/           — variant-isolated LLM cache (different prompts ⇒ different keys)
    logs/            — indexing-engine logs
    *.parquet        — graph outputs
    lancedb/         — vector store
    meta.json        — timestamp, notes, hash of every prompt actually used,
                       settings hash (for reproducibility)

Why isolate per variant?
- Output_b's prompt was lost because runs shared one ``prompts/`` and one
  ``cache/``. With this layout, the prompt that produced a graph lives next
  to the graph, and prompt diffs don't poison each other's cache.

Workflow:
    1. python -m ab.index my_variant --from baseline    # creates dir, copies prompts
    2. edit experiments/my_variant/prompts/extract_graph.txt
    3. python -m ab.index my_variant                    # re-index using local prompts

The question-battery runner and the side-by-side comparison that used to
follow these steps were removed (see my-project/README.md); query a variant
with the hop engine instead.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
SETTINGS_FILE = PROJECT_ROOT / "settings.yaml"


# (config attribute path, prompt field name) for every prompt path the
# config knows about. Kept explicit because the config tree is heterogeneous
# (some fields are ``prompt``, some are ``map_prompt`` / ``reduce_prompt``,
# etc.) and silent rewrites are scarier than a literal table.
PROMPT_FIELDS: list[tuple[str, str]] = [
    ("extract_graph", "prompt"),
    ("summarize_descriptions", "prompt"),
    ("extract_claims", "prompt"),
    ("community_reports", "graph_prompt"),
    ("community_reports", "text_prompt"),
    ("local_search", "prompt"),
    ("global_search", "map_prompt"),
    ("global_search", "reduce_prompt"),
    ("global_search", "knowledge_prompt"),
    ("drift_search", "prompt"),
    ("drift_search", "reduce_prompt"),
    ("basic_search", "prompt"),
]


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _seed_prompts(variant_dir: Path, source: Path) -> list[str]:
    """Copy any prompt files from ``source`` into ``variant_dir/prompts``.

    Only files missing in the destination are copied — never overwrite a
    prompt the user has edited.
    """
    dest = variant_dir / "prompts"
    dest.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        return []
    copied = []
    for prompt_file in sorted(source.glob("*.txt")):
        target = dest / prompt_file.name
        if not target.exists():
            shutil.copy2(prompt_file, target)
            copied.append(prompt_file.name)
    return copied


def _rewrite_prompt_paths(config, variant_prompts: Path) -> dict[str, str]:
    """For every prompt field on the config, point it at the variant's local
    copy when one exists. Returns a {field: absolute_path} record of what was
    actually swapped, so the run can be audited later.
    """
    swapped: dict[str, str] = {}
    for section, field in PROMPT_FIELDS:
        section_obj = getattr(config, section, None)
        if section_obj is None:
            continue
        current = getattr(section_obj, field, None)
        if current is None:
            continue
        # The base config stores either a relative path (from settings.yaml)
        # or an absolute one (after pydantic validation resolved it). Either
        # way, what we want is its filename in the variant's prompts dir.
        filename = Path(current).name
        local = variant_prompts / filename
        if local.exists():
            setattr(section_obj, field, str(local.resolve()))
            swapped[f"{section}.{field}"] = str(local.resolve())
    return swapped


def _apply_variant_paths(config, variant_dir: Path) -> None:
    """Redirect outputs, cache, reporting, and vector store into the variant dir."""
    variant_dir.mkdir(parents=True, exist_ok=True)
    config.output_storage.base_dir = str(variant_dir.resolve())
    config.reporting.base_dir = str((variant_dir / "logs").resolve())
    if config.cache.storage is not None:
        config.cache.storage.base_dir = str((variant_dir / "cache").resolve())
    config.vector_store.db_uri = str((variant_dir / "lancedb").resolve())

    # Use the variant's own query prompts when present, so a hardened glossary
    # baked into the index's prompts/ travels with the index (no env flag). For
    # un-hardened variants these are the stock prompts — behaviour-neutral.
    pdir = variant_dir / "prompts"
    for section, field, fname in (
        ("global_search", "map_prompt", "global_search_map_system_prompt.txt"),
        ("global_search", "reduce_prompt", "global_search_reduce_system_prompt.txt"),
    ):
        fp = pdir / fname
        if fp.exists():
            setattr(getattr(config, section), field, str(fp.resolve()))


def _prompt_hashes(prompts_dir: Path) -> dict[str, str]:
    """sha256 of every prompt the variant owns — small enough to inline in meta.json."""
    return {p.name: _file_hash(p) for p in sorted(prompts_dir.glob("*.txt"))}


def _write_meta(
    variant_dir: Path,
    *,
    notes: str,
    swapped: dict[str, str],
    seed_source: str | None,
    seeded_files: list[str],
) -> None:
    settings_hash = _file_hash(SETTINGS_FILE) if SETTINGS_FILE.exists() else None
    meta = {
        "name": variant_dir.name,
        "indexed_at": datetime.now(timezone.utc).isoformat(),
        "notes": notes,
        "settings_hash": settings_hash,
        "seeded_from": seed_source,
        "seeded_files": seeded_files,
        "prompts_used": swapped,  # which fields were swapped to local
        "prompt_hashes": _prompt_hashes(variant_dir / "prompts"),
    }
    (variant_dir / "meta.json").write_text(json.dumps(meta, indent=2))


async def _build(config) -> int:
    # Imported lazily so ``python -m ab.index --help`` doesn't pay the cost.
    from graphrag import api
    from graphrag.callbacks.console_workflow_callbacks import ConsoleWorkflowCallbacks
    from graphrag.config.enums import IndexingMethod

    outputs = await api.build_index(
        config=config,
        method=IndexingMethod.Standard,
        is_update_run=False,
        callbacks=[ConsoleWorkflowCallbacks(verbose=False)],
        verbose=False,
    )
    errored = [o for o in outputs if o.error is not None]
    for _o in errored:
        pass
    return 1 if errored else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", help="variant name; lives at experiments/<variant>/")
    parser.add_argument(
        "--from",
        dest="seed_from",
        default=None,
        help="seed prompts/ from another variant (e.g. 'baseline') or 'project' for "
        "the project-level prompts/ dir. Only copies prompts that aren't already "
        "present in the destination — never overwrites your edits.",
    )
    parser.add_argument(
        "--notes",
        default="",
        help="free-text description recorded in meta.json",
    )
    parser.add_argument(
        "--no-seed",
        action="store_true",
        help="skip seeding prompts; assumes prompts/ already exists for this variant",
    )
    parser.add_argument(
        "--seed-only",
        action="store_true",
        help="seed prompts/ and exit without indexing — for the common case "
        "of creating a new variant, editing a prompt, then re-running.",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="skip the preflight LLM + embedding connectivity check. Mirrors "
        "the `graphrag index --skip-validation` flag. The validator also "
        "auto-syncs vector_store.vector_size to the embedding model's "
        "actual output dim, so skipping it means you must pin "
        "vector_size in settings.yaml yourself.",
    )
    args = parser.parse_args()

    variant_dir = EXPERIMENTS_DIR / args.variant
    variant_prompts = variant_dir / "prompts"

    seeded_files: list[str] = []
    seed_source: str | None = None
    if not args.no_seed:
        if args.seed_from and args.seed_from != "project":
            source_dir = EXPERIMENTS_DIR / args.seed_from / "prompts"
            seed_source = args.seed_from
        else:
            source_dir = PROMPTS_DIR
            seed_source = "project"
        if not source_dir.exists():
            sys.exit(f"error: seed source {source_dir} does not exist")
        seeded_files = _seed_prompts(variant_dir, source_dir)
        if seeded_files:
            pass

    if not variant_prompts.exists() or not any(variant_prompts.glob("*.txt")):
        sys.exit(
            f"error: {variant_prompts} has no prompts. "
            "Run again with --from <variant> or --from project to seed it, "
            "or drop your own prompt files in there."
        )

    if args.seed_only:
        return

    # Late import so --help is responsive even without graphrag installed.
    from graphrag.config.load_config import load_config

    config = load_config(root_dir=PROJECT_ROOT)
    swapped = _rewrite_prompt_paths(config, variant_prompts)
    _apply_variant_paths(config, variant_dir)

    # Preflight validation: probes every completion + embedding model with a
    # one-shot call. The embedding probe auto-syncs vector_store.vector_size
    # to the model's actual output dim, which is what the standard CLI does
    # but api.build_index() does not. Without this, a model dim mismatch
    # (e.g. bge-m3 = 1024 vs the default 3072) crashes mid-pipeline when
    # LanceDB rejects the FixedSizeList write.
    if args.skip_validation:
        pass
    else:
        from graphrag.index.validate_config import validate_config_names

        validate_config_names(config)

    rc = asyncio.run(_build(config))
    if rc != 0:
        sys.exit(rc)

    _write_meta(
        variant_dir,
        notes=args.notes,
        swapped=swapped,
        seed_source=seed_source,
        seeded_files=seeded_files,
    )


if __name__ == "__main__":
    main()
