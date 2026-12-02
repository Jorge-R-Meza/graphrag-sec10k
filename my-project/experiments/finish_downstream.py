"""Finish a variant's downstream workflows WITHOUT re-running extraction.

When a build's extract_graph already produced entities/relationships/communities
but the run died before community_reports + embeddings (e.g. a rate-limit
stall), re-running the full pipeline wastefully re-walks extraction (and on this
setup the relationship-pass cache misses because the injected entity-list string
reorders between runs). This runs ONLY the downstream workflows via a
config.workflows override, reading the already-written parquets.

Usage:
    python -m experiments.finish_downstream <variant_name> [--concurrency N]
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

# create_communities already ran (communities.parquet exists); re-running it
# could reshuffle clusters and miss the community_reporting cache, so we start
# from the final-text-units join onward.
DOWNSTREAM = [
    "create_final_text_units",
    "create_community_reports",
    "generate_text_embeddings",
]

# Local search needs only the entity/text embeddings, not community reports.
# When the rate-limited community-reports step is the blocker, skip it: embeddings
# are local (no rate limit) so this finishes a queryable-for-local-search index fast.
DOWNSTREAM_NO_REPORTS = [
    "create_final_text_units",
    "generate_text_embeddings",
]

# Everything from the extraction merge onward. extract_graph re-runs but its
# per-chunk LLM calls hit the copied cache, so only the merge summarization
# (and downstream reports/embeddings) actually spend. This is the path for
# scoped-facts rebuilds, whose changes live inside extract_graph.
FROM_EXTRACTION = [
    "extract_graph",
    "resolve_entity_aliases",
    "finalize_graph",
]


async def _build(config) -> int:
    from graphrag import api
    from graphrag.callbacks.console_workflow_callbacks import ConsoleWorkflowCallbacks
    from graphrag.config.enums import IndexingMethod

    outputs = await api.build_index(
        config=config,
        method=IndexingMethod.Standard,  # ignored: config.workflows takes precedence
        is_update_run=False,
        callbacks=[ConsoleWorkflowCallbacks(verbose=False)],
        verbose=False,
    )
    errored = [o for o in outputs if o.error is not None]
    for o in errored:
        print(f"  workflow error: {o.workflow}: {o.error}", file=sys.stderr)
    return 1 if errored else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--skip-reports",
        action="store_true",
        help="skip create_community_reports (rate-limit blocker); "
        "embeddings still enable local search",
    )
    parser.add_argument(
        "--recluster",
        action="store_true",
        help="re-run create_communities first (picks up a changed "
        "cluster_graph.max_cluster_size) before reports",
    )
    parser.add_argument(
        "--doc-scoped",
        dest="doc_scoped",
        action="store_true",
        help="enable document_scoped_communities: per-document "
        "Leiden (no cross-document communities), document_ids "
        "on communities/reports, SOURCE DOCUMENT header in "
        "report contexts; implies --recluster since the "
        "community structure changes",
    )
    parser.add_argument(
        "--exclude-doc",
        dest="exclude_docs",
        action="append",
        default=[],
        help="regex on document title; matching docs are excluded "
        "from community formation (entities stay in the "
        "graph). Repeatable. Only meaningful with "
        "--doc-scoped, e.g. --exclude-doc '_tables'",
    )
    parser.add_argument(
        "--from-extraction",
        dest="from_extraction",
        action="store_true",
        help="also re-run extract_graph -> resolve_entity_aliases "
        "-> finalize_graph before the downstream workflows. "
        "Per-chunk extraction calls hit the cache; only the "
        "merge summarization spends. Needed when the merge "
        "step changed (e.g. --scoped-facts); implies "
        "--recluster",
    )
    parser.add_argument(
        "--scoped-facts",
        dest="scoped_facts",
        action="store_true",
        help="enable scoped_facts: document_ids provenance on "
        "entities/relationships, scope-aware merge "
        "summarization (doc-tagged fragments, general-portrait "
        "descriptions), and merge-time scoped claims written "
        "to covariates. Pair with --from-extraction",
    )
    parser.add_argument(
        "--derive-scope",
        dest="derive_scope",
        action="store_true",
        help="scoped_facts variant: the merge summarizer emits only a "
        "within-document condition per claim and the document half of "
        "each claim's scope is assigned from its cited fragments (not "
        "authored by the model). Pair with --scoped-facts --from-extraction",
    )
    parser.add_argument(
        "--group-sub",
        dest="group_sub",
        nargs=2,
        metavar=("PATTERN", "REPL"),
        default=None,
        help="re.sub over document titles -> clustering partition key, so "
        "several docs share one scope group (communities may span a "
        "company's filings but never cross companies). Needs --doc-scoped",
    )
    parser.add_argument(
        "--label-sub",
        dest="label_sub",
        nargs=2,
        metavar=("PATTERN", "REPL"),
        default=None,
        help="re.sub over document titles -> scoped-facts fragment/claim "
        "label (e.g. 'JPM FY2023'). Needs --scoped-facts --from-extraction; "
        "changes the merge prompts, so the summarize cache misses",
    )
    parser.add_argument(
        "--edgar-scope",
        dest="edgar_scope",
        action="store_true",
        help="preset for TICKER_10k_YYYY.* corpora: clustering partitions "
        "by company (--group-sub '^([A-Z.-]+)_10k_.*$' '\\1') and scoped "
        "facts label per filing-year (--label-sub "
        "'^([A-Z.-]+)_10k_(\\d{4}).*$' '\\1 FY\\2')",
    )
    # Extraction overrides for --from-extraction. The two-phase flags are
    # CLI-only in run_twophase (settings.yaml never carries them), so a
    # from-extraction rerun MUST restate the original build's combo or
    # extraction runs single-phase with an entities-only prompt and dies
    # with "No relationships detected".
    parser.add_argument(
        "--two-phase",
        dest="two_phase",
        action="store_true",
        help="extraction override: two-phase extraction "
        "(must match the original build)",
    )
    parser.add_argument(
        "--inline-classify",
        dest="inline_classify",
        action="store_true",
        help="extraction override: inline endpoint classification",
    )
    parser.add_argument(
        "--phase1-entities-only",
        dest="phase1_entities_only",
        action="store_true",
        help="extraction override: entities-only phase 1",
    )
    parser.add_argument(
        "--extraction-variant",
        dest="extraction_variant",
        choices=["v5", "v4_middle_path", "v4_clean_inferred"],
        default=None,
        help="extraction override: orphan-endpoint handling "
        "variant (must match the original build)",
    )
    parser.add_argument(
        "--entity-types",
        dest="entity_types",
        default=None,
        help="comma-separated entity type list; a from-extraction "
        "replay MUST restate the original build's list or the "
        "extraction cache misses",
    )
    parser.add_argument(
        "--relationship-prompt",
        dest="relationship_prompt",
        default=None,
        help="phase-2 relationship prompt file path; a "
        "from-extraction replay MUST restate the original "
        "build's file or the extraction cache misses",
    )
    parser.add_argument(
        "--filer-aliases",
        dest="filer_aliases",
        default=None,
        help="JSON file mapping document titles to canonical filer "
        "names; renames generic self-references (THE COMPANY, ...) "
        "per document before the merge. Deterministic post-processing "
        "— does not affect the extraction cache",
    )
    parser.add_argument(
        "--report-max-length",
        dest="report_max_length",
        type=int,
        default=None,
        help="override community_reports.max_length (report length target). "
        "Use a smaller value when giant hub communities' reports overrun "
        "the provider's output window and fail JSON validation. CHANGES "
        "the report prompt, so ALL community report cache entries miss "
        "and every report regenerates",
    )
    parser.add_argument(
        "--log-calls",
        dest="log_calls",
        nargs="?",
        const="__default__",
        default=None,
        help="record every OpenRouter completion call as JSONL "
        "(gen-id, routed provider, latency; timeouts logged as "
        "failures). Cache hits never reach the endpoint so only "
        "real calls appear. Bare flag -> <variant>/logs/"
        "or_calls_downstream.jsonl, or pass an explicit path",
    )
    parser.add_argument(
        "--resolve-analogs",
        dest="resolve_analogs",
        action="store_true",
        help="Phase C: learned cross-document entity resolution (embedding "
        "blocking + LLM adjudication + scope-aware merge). Inserts the "
        "resolve_entity_analogs workflow. Pair with --from-extraction.",
    )
    parser.add_argument(
        "--analog-threshold",
        dest="analog_threshold",
        type=float,
        default=None,
        help="override resolve_entity_analogs.similarity_threshold",
    )
    args = parser.parse_args()

    from ab.index import _apply_variant_paths, _rewrite_prompt_paths
    from graphrag.config.load_config import load_config

    variant_dir = EXPERIMENTS_DIR / args.variant
    if not variant_dir.exists():
        sys.exit(f"error: {variant_dir} does not exist")

    config = load_config(root_dir=PROJECT_ROOT)
    _rewrite_prompt_paths(config, variant_dir / "prompts")
    _apply_variant_paths(config, variant_dir)
    config.concurrent_requests = args.concurrency
    if args.edgar_scope:
        args.group_sub = args.group_sub or [r"^([A-Z.-]+)_10k_.*$", r"\1"]
        args.label_sub = args.label_sub or [r"^([A-Z.-]+)_10k_(\d{4}).*$", r"\1 FY\2"]
    if args.doc_scoped:
        config.document_scoped_communities.enabled = True
    if args.exclude_docs:
        config.document_scoped_communities.exclude_documents = args.exclude_docs
    if args.group_sub:
        config.document_scoped_communities.group_pattern = args.group_sub[0]
        config.document_scoped_communities.group_replacement = args.group_sub[1]
    if args.scoped_facts:
        config.scoped_facts.enabled = True
    if args.derive_scope:
        config.scoped_facts.derive_scope = True
    if args.label_sub:
        config.scoped_facts.label_pattern = args.label_sub[0]
        config.scoped_facts.label_replacement = args.label_sub[1]
    if args.two_phase:
        config.extract_graph.two_phase = True
    if args.inline_classify:
        config.extract_graph.inline_endpoint_classification = True
    if args.phase1_entities_only:
        config.extract_graph.phase1_entities_only = True
    if args.extraction_variant is not None:
        config.extract_graph.variant = args.extraction_variant
    if args.entity_types:
        config.extract_graph.entity_types = [
            t.strip() for t in args.entity_types.split(",") if t.strip()
        ]
    if args.relationship_prompt:
        config.extract_graph.relationship_prompt = str(
            Path(args.relationship_prompt).resolve()
        )
    if args.filer_aliases:
        config.extract_graph.filer_alias_file = str(Path(args.filer_aliases).resolve())
    if args.report_max_length is not None:
        config.community_reports.max_length = args.report_max_length
    if args.resolve_analogs:
        config.resolve_entity_analogs.enabled = True
    if args.analog_threshold is not None:
        config.resolve_entity_analogs.similarity_threshold = args.analog_threshold
    workflows = DOWNSTREAM_NO_REPORTS if args.skip_reports else DOWNSTREAM
    if args.recluster or args.doc_scoped or args.from_extraction:
        workflows = [
            "create_communities",
            *workflows,
        ]  # re-cluster w/ new max_cluster_size
    if args.from_extraction:
        from_extraction = list(FROM_EXTRACTION)
        if args.resolve_analogs:
            # insert resolve_entity_analogs just before finalize_graph
            idx = from_extraction.index("finalize_graph")
            from_extraction.insert(idx, "resolve_entity_analogs")
        workflows = [*from_extraction, *workflows]
    config.workflows = workflows  # run ONLY these

    print(
        f"finishing downstream for {args.variant}: {workflows} | "
        f"doc_scoped={config.document_scoped_communities.enabled} | "
        f"group_sub={config.document_scoped_communities.group_pattern!r}"
        f"->{config.document_scoped_communities.group_replacement!r} | "
        f"scoped_facts={config.scoped_facts.enabled} | "
        f"label_sub={config.scoped_facts.label_pattern!r}"
        f"->{config.scoped_facts.label_replacement!r} | "
        f"derive_scope={config.scoped_facts.derive_scope} | "
        f"two_phase={config.extract_graph.two_phase} | "
        f"phase1_entities_only={config.extract_graph.phase1_entities_only} | "
        f"inline_classify={config.extract_graph.inline_endpoint_classification} | "
        f"extraction_variant={config.extract_graph.variant} | "
        f"concurrency={config.concurrent_requests}"
    )

    if args.log_calls is not None:
        from experiments.or_call_logger import install

        log_path = (
            variant_dir / "logs" / "or_calls_downstream.jsonl"
            if args.log_calls == "__default__"
            else Path(args.log_calls)
        )
        log_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"OpenRouter call logging -> {install(str(log_path))}")

    rc = asyncio.run(_build(config))
    if rc != 0:
        sys.exit(rc)
    print(f"\ndone. {args.variant} is now queryable.")


if __name__ == "__main__":
    main()
