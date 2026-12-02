"""Build a two-phase-extraction variant from an existing variant's prompts.

Isolates ONE variable vs a baseline variant (default: v3): the extraction is
run two-phase (all entities first → merge to a document-wide list → relationships
per chunk with that list in context) instead of single-pass. Every prompt is
seeded from the baseline so phase-1 entity extraction uses the SAME tuned prompt
the baseline used; the only new prompt is the built-in phase-2 relationship
prompt (graphrag.prompts.index.extract_graph.RELATIONSHIP_EXTRACTION_PROMPT).

Usage:
    python -m experiments.run_twophase                       # v3 -> v3_twophase
    python -m experiments.run_twophase --from v3 --name v3_twophase
    python -m experiments.run_twophase --skip-validation

Corpus defaults to the 10-K filings in input/ (TICKER_10k_YYYY.txt). Override
with --pattern to target a different corpus.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# Default corpus: the 10-K filings in input/. Matched with re.search against
# the full path (file_storage uses .search), so no leading anchor. Override
# with --pattern to target a different corpus.
CORPUS_PATTERN = r"_10k_.*\.txt$"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"


async def _build(config) -> int:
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
    for o in errored:
        print(f"  workflow error: {o.workflow}: {o.error}", file=sys.stderr)
    return 1 if errored else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from",
        dest="seed_from",
        default="v3",
        help="baseline variant to seed prompts from (default: v3)",
    )
    parser.add_argument(
        "--name",
        default="v3_twophase",
        help="output variant name (default: v3_twophase)",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="skip preflight LLM/embedding probe (vector_size is "
        "pinned in settings.yaml, so this is safe)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=25,
        help="override concurrent_requests (default: 25; the "
        "endpoint has no real rate limit)",
    )
    parser.add_argument(
        "--passes",
        type=int,
        default=None,
        help="relationship_passes for two-phase (1 = single "
        "injected pass, no iteration; default: config value)",
    )
    parser.add_argument(
        "--pattern",
        default=None,
        help="regex selecting the input corpus (re.search vs full "
        f"path); default: {CORPUS_PATTERN!r}",
    )
    parser.add_argument(
        "--log-calls",
        nargs="?",
        const="__default__",
        default=None,
        help="record every OpenRouter completion call as JSONL "
        "(gen-id, routed provider, latency; timeouts logged "
        "as failures) to diagnose the 'reports N-1' stalls. "
        "Bare flag -> <variant>/logs/or_calls.jsonl, or pass "
        "an explicit path.",
    )
    parser.add_argument(
        "--inline-classify",
        action="store_true",
        help="classify new relationship endpoints inline (per "
        "chunk, with the chunk text in context) during the "
        "phase-2 passes, instead of only document-wide "
        "afterwards; minted entities feed the convergence "
        "check so pass 2 can trigger",
    )
    parser.add_argument(
        "--phase1-entities-only",
        action="store_true",
        help="use the entities-only gleaning continuation for "
        "the phase-1 entity pass; pair with an entities-only "
        "extract_graph.txt so phase 1 spends its whole "
        "output window on entities instead of minting "
        "relationships that get discarded",
    )
    parser.add_argument(
        "--no-entity-list",
        dest="no_entity_list",
        action="store_true",
        help="ablation: do NOT inject the document-wide entity "
        "list into the phase-2 relationship prompt. Isolates "
        "the list's contribution — and, since multi-pass "
        "feedback only adds value by growing that list, the "
        "passes' contribution too (passes 2+ become "
        "near-redundant re-extractions without it)",
    )
    parser.add_argument(
        "--doc-scoped",
        dest="doc_scoped",
        action="store_true",
        help="document-scoped communities: assign each entity to "
        "its dominant source document and run Leiden per "
        "document, so no community (or community report) "
        "ever mixes documents; report contexts get a SOURCE "
        "DOCUMENT header and communities/reports gain a "
        "document_ids column. Entities/relationships are "
        "unchanged (cross-doc edges stay for local search)",
    )
    parser.add_argument(
        "--exclude-doc",
        dest="exclude_docs",
        action="append",
        default=[],
        help="regex on document title; matching docs are excluded "
        "from community formation (entities stay in the "
        "graph). Repeatable; needs --doc-scoped",
    )
    parser.add_argument(
        "--scoped-facts",
        dest="scoped_facts",
        action="store_true",
        help="scoped facts phase A: derive document_ids provenance "
        "at the extraction merge and persist it on entities "
        "and relationships (deterministic; no extra LLM "
        "calls). Prerequisite for the scope-aware merge",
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
        "label (e.g. 'JPM FY2023'). Needs --scoped-facts",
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
    parser.add_argument(
        "--entity-types",
        dest="entity_types",
        default=None,
        help="comma-separated entity type list overriding "
        "settings.yaml (e.g. 'organization,person,geo,product,"
        "business segment,financial metric,debt instrument,"
        "regulation,event' for 10-K corpora). Replays via "
        "finish_downstream must restate this or the extraction "
        "cache misses",
    )
    parser.add_argument(
        "--relationship-prompt",
        dest="relationship_prompt",
        default=None,
        help="path to a phase-2 relationship prompt file "
        "overriding the built-in SECOND_PHASE_PROMPT (e.g. the "
        "variant's prompts/extract_graph_rel.txt). Replays must "
        "restate this too",
    )
    parser.add_argument(
        "--filer-aliases",
        dest="filer_aliases",
        default=None,
        help="path to a JSON file mapping document titles to canonical "
        "filer names ({'SWKS_10k_2025.txt': 'SKYWORKS SOLUTIONS'}); "
        "generic self-references (THE COMPANY, ...) extracted from a "
        "document are deterministically renamed to its filer before "
        "the merge. Prevents multi-company self-reference welding",
    )
    parser.add_argument(
        "--no-analogs",
        dest="no_analogs",
        action="store_true",
        help="drop the resolve_entity_analogs (Phase C) workflow "
        "from the pipeline. Phase C is unconditionally wired "
        "into the Standard pipeline in factory.py, but tested "
        "as net-negative on this corpus (marquee analogs "
        "embedding-unreachable; reachable tier over-merged "
        "rating letters B/BB/BBB/CCC). Sets config.workflows "
        "to the Standard list minus that one step",
    )
    parser.add_argument(
        "--variant",
        choices=["v5", "v4_middle_path", "v4_clean_inferred"],
        default=None,
        help="orphan-endpoint handling: 'v5' drops them; "
        "'v4_middle_path' promotes CLASSIFIED endpoints with "
        "LLM-inferred types (residual dropped); "
        "'v4_clean_inferred' promotes ALL endpoints (inferred "
        "type, UNKNOWN fallback) for v4-level density "
        "(default: config value, normally v5)",
    )
    args = parser.parse_args()

    # Reuse the audited path-rewrite + meta helpers from the ab harness.
    from ab.index import (
        _apply_variant_paths,
        _rewrite_prompt_paths,
        _seed_prompts,
        _write_meta,
    )

    variant_dir = EXPERIMENTS_DIR / args.name
    variant_prompts = variant_dir / "prompts"
    source_prompts = EXPERIMENTS_DIR / args.seed_from / "prompts"
    if not source_prompts.exists():
        sys.exit(f"error: seed source {source_prompts} does not exist")

    seeded = _seed_prompts(variant_dir, source_prompts)
    print(
        f"seeded {len(seeded)} prompt(s) from {args.seed_from} into {variant_prompts}"
    )

    from graphrag.config.load_config import load_config

    config = load_config(root_dir=PROJECT_ROOT)
    swapped = _rewrite_prompt_paths(config, variant_prompts)
    _apply_variant_paths(config, variant_dir)

    # The two-phase switch. relationship_prompt stays unset -> the built-in
    # phase-2 prompt is used; phase-1 keeps the seeded (v3) entity prompt.
    config.extract_graph.two_phase = True
    if args.passes is not None:
        config.extract_graph.relationship_passes = args.passes
    if args.variant is not None:
        config.extract_graph.variant = args.variant
    if args.inline_classify:
        config.extract_graph.inline_endpoint_classification = True
    if args.phase1_entities_only:
        config.extract_graph.phase1_entities_only = True
    if args.no_entity_list:
        config.extract_graph.pass_entity_list = False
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
    if args.label_sub:
        config.scoped_facts.label_pattern = args.label_sub[0]
        config.scoped_facts.label_replacement = args.label_sub[1]
    if args.no_analogs:
        from graphrag.config.enums import IndexingMethod
        from graphrag.index.workflows.factory import PipelineFactory

        standard = PipelineFactory.pipelines.get(IndexingMethod.Standard, [])
        config.workflows = [w for w in standard if w != "resolve_entity_analogs"]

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

    # Pin the corpus (default: v3's exact 2 documents; override with --pattern).
    config.input.file_pattern = args.pattern or CORPUS_PATTERN
    config.concurrent_requests = args.concurrency

    print(
        f"two_phase={config.extract_graph.two_phase} | "
        f"relationship_passes={config.extract_graph.relationship_passes} | "
        f"inline_classify={config.extract_graph.inline_endpoint_classification} | "
        f"phase1_entities_only={config.extract_graph.phase1_entities_only} | "
        f"pass_entity_list={config.extract_graph.pass_entity_list} | "
        f"variant={config.extract_graph.variant} | "
        f"doc_scoped={config.document_scoped_communities.enabled} | "
        f"scoped_facts={config.scoped_facts.enabled} | "
        f"group_sub={config.document_scoped_communities.group_pattern!r}"
        f"->{config.document_scoped_communities.group_replacement!r} | "
        f"label_sub={config.scoped_facts.label_pattern!r}"
        f"->{config.scoped_facts.label_replacement!r} | "
        f"no_analogs={args.no_analogs} | "
        f"corpus_pattern={config.input.file_pattern!r} | "
        f"concurrency={config.concurrent_requests} | "
        f"entity_types={config.extract_graph.entity_types} | "
        f"relationship_prompt={config.extract_graph.relationship_prompt} | "
        f"entity_prompt={config.extract_graph.prompt}"
    )

    if args.log_calls is not None:
        from experiments.or_call_logger import install

        log_path = (
            variant_dir / "logs" / "or_calls.jsonl"
            if args.log_calls == "__default__"
            else Path(args.log_calls)
        )
        log_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"OpenRouter call logging -> {install(str(log_path))}")

    if not args.skip_validation:
        from graphrag.index.validate_config import validate_config_names

        validate_config_names(config)

    rc = asyncio.run(_build(config))
    if rc != 0:
        sys.exit(rc)

    _write_meta(
        variant_dir,
        notes="two-phase extraction (entities document-wide, then relationships "
        f"per chunk with full entity list); prompts seeded from {args.seed_from}",
        swapped=swapped,
        seed_source=args.seed_from,
        seeded_files=seeded,
    )
    print(f"\ndone. variant at {variant_dir}")


if __name__ == "__main__":
    main()
