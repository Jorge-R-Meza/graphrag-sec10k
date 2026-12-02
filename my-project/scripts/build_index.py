"""Build (or resume) the index defined by my-project/settings.yaml.

The whole recipe is declarative — this script mutates NO config. It exists to:
  1. set up the environment (corp trust store, .env),
  2. run the standard pipeline via the public API,
  3. write output/build_manifest.json — the audit record of exactly what the
     index was built with (config knobs, prompt hashes, input hashes),
  4. derive output/edge_claims.parquet for the hop engines.

Usage (from the repo root):
    uv run --no-sync python my-project/scripts/build_index.py
    uv run --no-sync python my-project/scripts/build_index.py \
        --workflows create_communities,create_final_text_units,create_community_reports,generate_text_embeddings

--workflows resumes a partial run by overriding the workflow list (the old
finish_downstream use case); everything else still comes from settings.yaml,
so the LLM cache and pickle checkpoints line up with the original run.

Sample builds — index only some chunks (config: chunking.max_chunks_per_document /
max_total_chunks / chunk_selection / chunk_sample_seed; CLI overrides below):
    uv run --no-sync python my-project/scripts/build_index.py \
        --limit-chunks 16 --chunk-selection random --chunk-seed 42
The cut happens after chunking and before hashing, so the kept chunks carry the
same ids as a full build. When a limit is active and output would land in the
production output/ dir, output is redirected to output_sample/ (and its lancedb)
so a smoke build never overwrites the real index.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parent
for p in (str(REPO_ROOT), str(PROJECT_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

# Corp networks MITM TLS; certifi's bundle doesn't include the corp CA.
try:
    import truststore  # type: ignore[import-untyped]

    truststore.inject_into_ssl()
except ImportError:
    pass

# Load my-project/.env BEFORE the config loader runs.
try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=True)
except ImportError:
    pass


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _write_manifest(config, workflows: list[str] | None) -> Path:
    """Record everything the build depended on. This is the audit trail that
    the old variant system never had — meta.json recorded prompt hashes but
    not extraction flags, and sec10k_pred had no meta.json at all."""
    prompts_dir = PROJECT_ROOT / "prompts"
    input_dir = PROJECT_ROOT / "input"
    manifest = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_sha": _git_sha(),
        "workflows_override": workflows,
        "extract_graph": config.extract_graph.model_dump(),
        "scoped_facts": config.scoped_facts.model_dump(),
        "document_scoped_communities": (
            config.document_scoped_communities.model_dump()
        ),
        "checkpoints": config.checkpoints.model_dump(),
        "snapshots": config.snapshots.model_dump(),
        "chunking": config.chunking.model_dump(),
        "concurrent_requests": config.concurrent_requests,
        "prompt_sha256": {
            p.name: _sha256(p) for p in sorted(prompts_dir.glob("*.txt"))
        },
        "input_sha256": {
            p.name: _sha256(p) for p in sorted(input_dir.iterdir()) if p.is_file()
        },
        "filer_names_sha256": _sha256(PROJECT_ROOT / "filer_names.json"),
    }
    out_dir = Path(config.output_storage.base_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out = out_dir / "build_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return out


SAMPLE_OUTPUT_DIR = "output_sample"


def _apply_chunk_limits(config, chunk_limits: dict[str, object]) -> Path | None:
    """Override chunking limits from the CLI; redirect output away from the
    production index when a limit is active. Returns the redirected dir."""
    for key, value in chunk_limits.items():
        setattr(config.chunking, key, value)
    ch = config.chunking
    if ch.max_chunks_per_document is None and ch.max_total_chunks is None:
        return None
    out_dir = Path(config.output_storage.base_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    if out_dir.resolve() != (PROJECT_ROOT / "output").resolve():
        return None  # already pointed elsewhere by the settings file
    sample_dir = PROJECT_ROOT / SAMPLE_OUTPUT_DIR
    config.output_storage.base_dir = str(sample_dir)
    config.vector_store.db_uri = str(sample_dir / "lancedb")
    print(
        f"chunk limit active ({ch.chunk_selection} selection, "
        f"per_doc={ch.max_chunks_per_document}, total={ch.max_total_chunks}, "
        f"seed={ch.chunk_sample_seed}) -> output redirected to {sample_dir}/"
    )
    return sample_dir


async def _run(
    workflows: list[str] | None,
    config_file: str | None,
    chunk_limits: dict[str, object] | None = None,
) -> tuple[int, Path]:
    from graphrag.api import build_index
    from graphrag.config.load_config import load_config

    config = load_config(
        root_dir=(PROJECT_ROOT / config_file) if config_file else PROJECT_ROOT
    )
    if workflows:
        # Resume path: run only the named workflows (finish_downstream's job).
        config.workflows = workflows
    _apply_chunk_limits(config, chunk_limits or {})

    results = await build_index(config=config)

    errors = [r for r in results if r.error]
    for r in results:
        status = "ERROR" if r.error else "ok"
        print(f"  [{status}] {r.workflow}")
        if r.error:
            print(f"          {r.error}")

    manifest_path = _write_manifest(config, workflows)
    print(f"\nbuild manifest: {manifest_path}")
    return (1 if errors else 0), manifest_path.parent


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--workflows",
        default=None,
        help="Comma-separated workflow subset to (re)run — resumes a partial "
        "build. Omit to run the full standard pipeline.",
    )
    ap.add_argument(
        "--config",
        default=None,
        help="Alternate settings file (relative to my-project/), e.g. "
        "settings.validation.yaml for a cache-replay validation build.",
    )
    ap.add_argument(
        "--skip-edge-claims",
        action="store_true",
        help="Skip deriving edge_claims.parquet after the build.",
    )
    ap.add_argument(
        "--limit-chunks",
        type=int,
        default=None,
        help="Index at most N chunks in total (chunking.max_total_chunks).",
    )
    ap.add_argument(
        "--limit-chunks-per-doc",
        type=int,
        default=None,
        help="Index at most N chunks of each document (chunking.max_chunks_per_document).",
    )
    ap.add_argument(
        "--chunk-selection",
        choices=["first", "random"],
        default=None,
        help="Which chunks a limit keeps: the document prefix, or a seeded random "
        "sample in document order (chunking.chunk_selection).",
    )
    ap.add_argument(
        "--chunk-seed",
        type=int,
        default=None,
        help="Seed for --chunk-selection random (chunking.chunk_sample_seed).",
    )
    args = ap.parse_args()
    chunk_limits: dict[str, object] = {
        k: v
        for k, v in (
            ("max_total_chunks", args.limit_chunks),
            ("max_chunks_per_document", args.limit_chunks_per_doc),
            ("chunk_selection", args.chunk_selection),
            ("chunk_sample_seed", args.chunk_seed),
        )
        if v is not None
    }
    workflows = (
        [w.strip() for w in args.workflows.split(",") if w.strip()]
        if args.workflows
        else None
    )

    rc, out_dir = asyncio.run(_run(workflows, args.config, chunk_limits))

    raw_rel = out_dir / "raw_relationships.parquet"
    if out_dir.resolve() != (PROJECT_ROOT / "output").resolve():
        print(
            f"\n(output in {out_dir.name}/ — edge_claims.parquet not derived; "
            "build_edge_claims.py reads output/)"
        )
    elif not args.skip_edge_claims and rc == 0 and raw_rel.is_file():
        print("\nderiving edge_claims.parquet ...")
        import build_edge_claims

        build_edge_claims.main()
    elif not raw_rel.is_file():
        print(
            "\n(no raw_relationships.parquet — skipping edge claims; "
            "extraction has not run yet or snapshots.raw_graph is off)"
        )

    sys.exit(rc)


if __name__ == "__main__":
    main()
