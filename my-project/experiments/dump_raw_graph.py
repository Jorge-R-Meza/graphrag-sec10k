"""Dump the PRE-MERGE (pre-squash) extraction graph via cache replay.

Re-runs ONLY the extract_graph workflow with snapshots.raw_graph enabled.
Every per-chunk extraction call hits the completion cache, so this writes
raw_entities.parquet / raw_relationships.parquet (one row per per-chunk
extraction, BEFORE the (source,target) merge collapses them) at near-zero
LLM spend. Extraction knobs must restate the original build's combo.

Usage:
    uv run python -m experiments.dump_raw_graph sec10k_pred
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

ENTITY_TYPES = (
    "organization,person,geo,product,business segment,financial metric,"
    "debt instrument,regulation,event"
)


async def _build(config) -> int:
    from graphrag import api
    from graphrag.callbacks.console_workflow_callbacks import ConsoleWorkflowCallbacks
    from graphrag.config.enums import IndexingMethod

    outputs = await api.build_index(
        config=config,
        method=IndexingMethod.Standard,  # ignored: config.workflows wins
        is_update_run=False,
        callbacks=[ConsoleWorkflowCallbacks(verbose=False)],
        verbose=False,
    )
    errored = [o for o in outputs if o.error is not None]
    for o in errored:
        print(f"  workflow error: {o.workflow}: {o.error}", file=sys.stderr)
    return 1 if errored else 0


def main() -> None:
    variant = sys.argv[1] if len(sys.argv) > 1 else "sec10k_pred"
    variant_dir = EXPERIMENTS_DIR / variant

    from ab.index import _apply_variant_paths, _rewrite_prompt_paths
    from graphrag.config.load_config import load_config

    config = load_config(root_dir=PROJECT_ROOT)
    _rewrite_prompt_paths(config, variant_dir / "prompts")
    _apply_variant_paths(config, variant_dir)

    # Restate the sec10k build's extraction combo so the cache replays.
    config.extract_graph.two_phase = True
    config.extract_graph.inline_endpoint_classification = True
    config.extract_graph.phase1_entities_only = True
    config.extract_graph.variant = "v4_clean_inferred"
    config.extract_graph.entity_types = ENTITY_TYPES.split(",")
    config.extract_graph.relationship_prompt = str(
        (variant_dir / "prompts" / "extract_graph_rel.txt").resolve()
    )
    config.extract_graph.filer_alias_file = str(
        (variant_dir / "filer_names.json").resolve()
    )
    config.scoped_facts.enabled = True
    config.scoped_facts.label_pattern = r"^([A-Z.-]+)_10k_(\d{4}).*$"
    config.scoped_facts.label_replacement = r"\1 FY\2"
    config.snapshots.raw_graph = True
    config.concurrent_requests = 16
    config.workflows = ["extract_graph"]

    print(f"replaying extract_graph for {variant} with raw_graph snapshot on")
    rc = asyncio.run(_build(config))
    if rc:
        sys.exit(rc)
    import pandas as pd

    raw = pd.read_parquet(variant_dir / "raw_relationships.parquet")
    merged = pd.read_parquet(variant_dir / "relationships.parquet")
    print(
        f"raw_relationships: {len(raw)} rows (pre-squash) vs "
        f"{len(merged)} merged edges"
    )


if __name__ == "__main__":
    main()
