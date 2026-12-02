# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""A module containing extract_graph method.

``extract_graph`` is the single entry point for graph extraction. It
dispatches on config: the default path is upstream's single-pass per-chunk
extraction; with ``two_phase`` (and a relationship prompt) it delegates to
``strategies.two_phase``, which composes the toggleable strategies (inline
endpoint classification, orphan classification, filer self-reference
renaming, stateless gleanings). See ``strategies/__init__.py`` for the
strategy-to-config-knob map.
"""

import logging
from typing import TYPE_CHECKING

import pandas as pd

from graphrag.callbacks.workflow_callbacks import WorkflowCallbacks
from graphrag.config.enums import AsyncType
from graphrag.index.operations.extract_graph.graph_extractor import GraphExtractor
from graphrag.index.operations.extract_graph.strategies.name_variants import (
    fold_name_variants,
)
from graphrag.index.operations.extract_graph.strategies.two_phase import (
    TwoPhaseVariant,
    extract_graph_two_phase,
)
from graphrag.index.operations.extract_graph.utils import (
    filter_orphan_relationships,
    merge_entities,
    merge_relationships,
)
from graphrag.index.utils.derive_from_rows import derive_from_rows

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from graphrag_llm.completion import LLMCompletion

__all__ = ["TwoPhaseVariant", "extract_graph"]

logger = logging.getLogger(__name__)


async def extract_graph(
    text_units: pd.DataFrame,
    callbacks: WorkflowCallbacks,
    text_column: str,
    id_column: str,
    model: "LLMCompletion",
    prompt: str,
    entity_types: list[str],
    max_gleanings: int,
    num_threads: int,
    async_type: AsyncType,
    two_phase: bool = False,
    relationship_prompt: str | None = None,
    relationship_passes: int = 2,
    inline_endpoint_classification: bool = False,
    phase1_entities_only: bool = False,
    pass_entity_list: bool = True,
    entity_list_max: int | None = None,
    embed_texts: "Callable[[list[str]], Awaitable[list[list[float]]]] | None" = None,
    embed_model_id: str | None = None,
    variant: TwoPhaseVariant = "v5",
    self_reference_map: dict[str, str] | None = None,
    stateless_gleanings: bool = False,
    merge_name_variants: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract a graph from a piece of text using a language model.

    ``stateless_gleanings`` swaps the conversational gleaning continuation for
    fresh, independent calls: each gleaning pass re-sends the original prompt
    plus a list of everything found so far and asks only for the misses. It
    applies wherever gleaning runs — the single-pass extractor, the phase-1
    entity pass, and the phase-2 relationship passes.

    ``self_reference_map`` (chunk id -> canonical filer name) deterministically
    renames generic self-references the model emits ("THE COMPANY", "THE
    REGISTRANT", ...) to the named filer of the chunk's source document,
    BEFORE the cross-chunk merge. Without it, a multi-company corpus welds
    every filer's "THE COMPANY" into one contaminated node. Applied
    post-extraction, so it does not perturb the completion cache.

    ``merge_name_variants`` renames spelling variants of one name ("GLOBAL
    FOUNDRIES" / "GLOBALFOUNDRIES", "/QUALCOMM" / "QUALCOMM") to a single
    representative on the per-chunk records, BEFORE the cross-chunk merge,
    and gives each name a single type. The merged entity then reaches
    summarization with every variant's descriptions. See
    ``strategies/name_variants``.

    When ``two_phase`` is set (and a ``relationship_prompt`` is provided),
    entities are extracted from every chunk and merged into a document-wide
    list FIRST, then relationships are extracted per chunk with that full list
    in context. This recovers cross-chunk edges that single-pass per-chunk
    extraction misses — chiefly relationships to entities that are only
    recognizable as entities elsewhere in the document (e.g. glossary terms
    referenced before their defining page).

    The ``variant`` selects how undeclared relationship endpoints are handled
    after the relationship passes:
    - ``"v5"`` (default): drop edges whose endpoints were never declared as
      entities (clean graph, every node model-typed, may lose load-bearing
      cross-chunk edges).
    - ``"v4_middle_path"``: keep+merge v5's declared entities AND promote the
      remaining orphan endpoints to entities with types INFERRED by the model
      from the relationship snippets that reference them (recovers most of v4's
      connectivity without v4's hardcoded ``TERMINOLOGY`` type). Orphans the
      classifier fails to recover still fall through the orphan filter.
    - ``"v4_clean_inferred"``: like ``v4_middle_path`` but promotes EVERY
      orphan endpoint — inferred type where the classifier succeeds, a generic
      ``UNKNOWN`` type for the residual it cannot classify — so NO edge is
      dropped. This reproduces v4's class-leading density (every endpoint kept)
      while giving the vast majority of promoted nodes real, model-inferred
      types instead of v4's blanket ``TERMINOLOGY``.
    """
    if two_phase and relationship_prompt:
        return await extract_graph_two_phase(
            text_units=text_units,
            callbacks=callbacks,
            text_column=text_column,
            id_column=id_column,
            model=model,
            entity_prompt=prompt,
            relationship_prompt=relationship_prompt,
            entity_types=entity_types,
            max_gleanings=max_gleanings,
            num_threads=num_threads,
            async_type=async_type,
            relationship_passes=relationship_passes,
            inline_endpoint_classification=inline_endpoint_classification,
            phase1_entities_only=phase1_entities_only,
            pass_entity_list=pass_entity_list,
            entity_list_max=entity_list_max,
            embed_texts=embed_texts,
            embed_model_id=embed_model_id,
            variant=variant,
            self_reference_map=self_reference_map,
            stateless_gleanings=stateless_gleanings,
            merge_name_variants=merge_name_variants,
        )

    num_started = 0

    async def run_strategy(row):
        nonlocal num_started
        text = row[text_column]
        id = row[id_column]
        result = await _run_extract_graph(
            text=text,
            source_id=id,
            entity_types=entity_types,
            model=model,
            prompt=prompt,
            max_gleanings=max_gleanings,
            stateless_gleanings=stateless_gleanings,
        )
        num_started += 1
        return result

    results = await derive_from_rows(
        text_units,
        run_strategy,
        callbacks,
        num_threads=num_threads,
        async_type=async_type,
        progress_msg="extract graph progress: ",
    )

    entity_dfs = []
    relationship_dfs = []
    for result in results:
        if result:
            entity_dfs.append(result[0])
            relationship_dfs.append(result[1])

    if merge_name_variants:
        folded_entities, folded_relationships, _ = fold_name_variants(
            entity_dfs, relationship_dfs
        )
        entity_dfs = folded_entities or entity_dfs
        relationship_dfs = folded_relationships or relationship_dfs

    entities = merge_entities(entity_dfs)
    relationships = merge_relationships(relationship_dfs)
    relationships = filter_orphan_relationships(relationships, entities)

    return (entities, relationships)


async def _run_extract_graph(
    text: str,
    source_id: str,
    entity_types: list[str],
    model: "LLMCompletion",
    prompt: str,
    max_gleanings: int,
    stateless_gleanings: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the graph intelligence entity extraction strategy."""
    extractor = GraphExtractor(
        model=model,
        prompt=prompt,
        max_gleanings=max_gleanings,
        on_error=lambda e, s, d: logger.error(
            "Entity Extraction Error", exc_info=e, extra={"stack": s, "details": d}
        ),
        stateless_gleanings=stateless_gleanings,
    )
    text = text.strip()

    entities_df, relationships_df = await extractor(
        text,
        entity_types=entity_types,
        source_id=source_id,
    )

    return (entities_df, relationships_df)
