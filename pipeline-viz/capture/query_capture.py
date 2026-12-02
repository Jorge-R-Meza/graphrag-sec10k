"""Retrieval-only query traces -> <index>/pipeline_trace/query_traces.jsonl.

Runs the REAL context builders (the same code the query engines use) but calls
engine.context_builder.build_context(query) instead of engine.search() — so
retrieval happens exactly as in production while the synthesis LLM is never
invoked. A completion tripwire is ALWAYS armed: methods that would complete
(drift's HyDE primer, global dynamic selection) abort instead of spending.

Cost model (explicit):
  * global — zero API calls of any kind (static report selection).
  * local / basic — the query string is embedded ONCE. my-project embeds with
    a local sentence_transformers model (BAAI/bge-m3, CPU), so that is zero
    spend too; with an API embedding model it is one embedding call, and
    --strict-zero forbids even that.

Mirrors api/query.py's data loading and the eval-runner lesson: the vector
store is pointed at the index dir's own lancedb/, never a stale store.
Placeholder credentials are forced into the process (capture/project.py); the
completion model is constructed but never called.

Run from the repo root (graphrag venv):
    uv run --no-sync python pipeline-viz/capture/query_capture.py \
        --method local --query "..." [--index my-project/output] [--strict-zero]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

CAPTURE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CAPTURE_DIR.parent))

from capture.project import (  # noqa: E402
    DEFAULT_PROJECT_ROOT,
    load_project_config,
    resolve_config_file,
    resolve_index_dir,
    resolve_project_root,
)
from capture.zero_spend import CacheMissError, Tripwire  # noqa: E402

PROVENANCE_NOTES = {
    "global": "global search is map-reduce over community reports — it carries "
    "NO chunk-level provenance by design (reports only).",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--index", default=None, help="built index dir (default: <project-root>/output)"
    )
    p.add_argument(
        "--project-root",
        default=None,
        help=f"workspace holding settings.yaml (default: {DEFAULT_PROJECT_ROOT})",
    )
    p.add_argument(
        "--config",
        default=None,
        help="settings file name relative to the project root "
        "(default: settings.validation.yaml if present, else settings.yaml)",
    )
    p.add_argument(
        "--method",
        choices=["local", "basic", "global"],
        required=True,
        help="drift is unsupported: its primer requires a completion call",
    )
    p.add_argument("--query", required=True)
    p.add_argument("--community-level", type=int, default=2)
    p.add_argument(
        "--strict-zero",
        action="store_true",
        help="tripwire embeddings too (global always passes; "
        "local/basic then require a previously-cached query)",
    )
    return p.parse_args()


def _load_frames(index_dir: Path) -> dict:
    import pandas as pd

    def rd(name):
        p = index_dir / f"{name}.parquet"
        return pd.read_parquet(p) if p.exists() else None

    return {
        n: rd(n)
        for n in (
            "entities",
            "communities",
            "community_reports",
            "text_units",
            "relationships",
            "covariates",
        )
    }


def _wrap_store_for_seeds(store, seeds_out: list) -> None:
    orig = store.similarity_search_by_text

    def wrapped(*args, **kwargs):
        results = orig(*args, **kwargs)
        for rank, r in enumerate(results):
            seeds_out.append({
                "id": getattr(r.document, "id", None),
                "score": float(getattr(r, "score", 0.0)),
                "rank": rank,
            })
        return results

    store.similarity_search_by_text = wrapped


async def run_trace(args, config, index_dir: Path) -> dict:
    from graphrag.config.embeddings import (
        entity_description_embedding,
        text_unit_text_embedding,
    )
    from graphrag.query.factory import (
        get_basic_search_engine,
        get_global_search_engine,
        get_local_search_engine,
    )
    from graphrag.query.indexer_adapters import (
        read_indexer_communities,
        read_indexer_covariates,
        read_indexer_entities,
        read_indexer_relationships,
        read_indexer_reports,
        read_indexer_text_units,
    )
    from graphrag.utils.api import get_embedding_store, load_search_prompt

    f = _load_frames(index_dir)
    trace: dict = {
        "query": args.query,
        "method": args.method,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seeds": [],
        "entity_titles": [],
        "text_unit_ids": [],
        "reports": [],
    }
    seeds_raw: list[dict] = []

    if args.method == "local":
        store = get_embedding_store(config.vector_store, entity_description_embedding)
        _wrap_store_for_seeds(store, seeds_raw)
        entities_ = read_indexer_entities(
            f["entities"], f["communities"], args.community_level
        )
        covs = (
            read_indexer_covariates(f["covariates"])
            if f["covariates"] is not None
            else []
        )
        engine = get_local_search_engine(
            config=config,
            reports=read_indexer_reports(
                f["community_reports"], f["communities"], args.community_level
            ),
            text_units=read_indexer_text_units(f["text_units"]),
            entities=entities_,
            relationships=read_indexer_relationships(f["relationships"]),
            covariates={"claims": covs},
            description_embedding_store=store,
            response_type="multiple paragraphs",
            system_prompt=load_search_prompt(config.local_search.prompt),
        )
        result = engine.context_builder.build_context(query=args.query)
        _extract_local(result, f, seeds_raw, trace)

    elif args.method == "basic":
        store = get_embedding_store(config.vector_store, text_unit_text_embedding)
        _wrap_store_for_seeds(store, seeds_raw)
        engine = get_basic_search_engine(
            config=config,
            text_units=read_indexer_text_units(f["text_units"]),
            text_unit_embeddings=store,
            response_type="multiple paragraphs",
            system_prompt=load_search_prompt(config.basic_search.prompt),
        )
        result = engine.context_builder.build_context(query=args.query)
        trace["text_unit_ids"] = _short_ids_to_chunk_ids(
            _records(result).get("sources"), f["text_units"]
        )
        trace["seeds"] = seeds_raw  # basic seeds ARE chunks

    else:  # global — static selection, no vector store, no embedding
        communities_ = read_indexer_communities(
            f["communities"], f["community_reports"]
        )
        reports_ = read_indexer_reports(
            f["community_reports"],
            f["communities"],
            args.community_level,
            dynamic_community_selection=False,
        )
        entities_ = read_indexer_entities(
            f["entities"], f["communities"], args.community_level
        )
        engine = get_global_search_engine(
            config=config,
            reports=reports_,
            entities=entities_,
            communities=communities_,
            response_type="multiple paragraphs",
            dynamic_community_selection=False,
            map_system_prompt=load_search_prompt(config.global_search.map_prompt),
            reduce_system_prompt=load_search_prompt(config.global_search.reduce_prompt),
            general_knowledge_inclusion_prompt=load_search_prompt(
                config.global_search.knowledge_prompt
            ),
        )
        result = await engine.context_builder.build_context(query=args.query)
        recs = _records(result).get("reports")
        if recs is not None and len(recs):
            id_col = "id" if "id" in recs.columns else recs.columns[0]
            title_col = "title" if "title" in recs.columns else recs.columns[-1]
            trace["reports"] = [
                {"community": r[id_col], "title": str(r[title_col])[:80]}
                for _, r in recs.iterrows()
            ]
        trace["n_context_batches"] = (
            len(result.context_chunks) if isinstance(result.context_chunks, list) else 1
        )
        trace["provenance_note"] = PROVENANCE_NOTES["global"]

    return trace


def _records(result) -> dict:
    return getattr(result, "context_records", {}) or {}


def _extract_local(result, f, seeds_raw, trace) -> None:
    recs = _records(result)
    ents = f["entities"]
    id_to_title = dict(zip(ents["id"], ents["title"], strict=False))
    trace["seeds"] = [
        {
            "title": id_to_title.get(s["id"], s["id"]),
            "score": round(s["score"], 4),
            "rank": s["rank"],
        }
        for s in seeds_raw
    ]
    edf = recs.get("entities")
    if edf is not None and len(edf):
        col = (
            "entity"
            if "entity" in edf.columns
            else "title"
            if "title" in edf.columns
            else None
        )
        if col:
            trace["entity_titles"] = [str(t) for t in edf[col]]
    trace["text_unit_ids"] = _short_ids_to_chunk_ids(
        recs.get("sources"), f["text_units"]
    )
    rdf = recs.get("reports")
    if rdf is not None and len(rdf):
        id_col = "id" if "id" in rdf.columns else rdf.columns[0]
        title_col = "title" if "title" in rdf.columns else rdf.columns[-1]
        trace["reports"] = [
            {"community": r[id_col], "title": str(r[title_col])[:80]}
            for _, r in rdf.iterrows()
        ]


def _short_ids_to_chunk_ids(sources_df, text_units) -> list[str]:
    """Context 'sources' tables carry short_id (= human_readable_id) — map back
    to the sha512 chunk ids the lineage spine uses."""
    if sources_df is None or not len(sources_df) or text_units is None:
        return []
    hr_to_id = {
        str(hr): cid
        for hr, cid in zip(
            text_units["human_readable_id"], text_units["id"], strict=False
        )
    }
    id_col = "id" if "id" in sources_df.columns else sources_df.columns[0]
    return [hr_to_id[str(s)] for s in sources_df[id_col] if str(s) in hr_to_id]


def main() -> None:
    args = parse_args()
    project_root = resolve_project_root(args.project_root)
    config_file = resolve_config_file(project_root, args.config)
    index_dir = resolve_index_dir(project_root, args.index)

    config = load_project_config(config_file)
    # query THIS index's vectors, never a stale store; nothing else is written
    config.output_storage.base_dir = str(index_dir)
    config.vector_store.db_uri = str(index_dir / "lancedb")

    tw = Tripwire().install(strict_embeddings=args.strict_zero)
    try:
        trace = asyncio.run(run_trace(args, config, index_dir))
    except CacheMissError as e:
        sys.exit(f"aborted with zero spend — {e}")
    finally:
        tw.uninstall()

    trace_dir = index_dir / "pipeline_trace"
    trace_dir.mkdir(exist_ok=True)
    with (trace_dir / "query_traces.jsonl").open("a") as fh:
        fh.write(json.dumps(trace, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                k: (v if not isinstance(v, list) else f"[{len(v)} items]")
                for k, v in trace.items()
            },
            indent=2,
        )
    )
    print(f"\nappended to {trace_dir / 'query_traces.jsonl'}")


if __name__ == "__main__":
    main()
