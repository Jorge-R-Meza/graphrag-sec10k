# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""A module containing the summarize_descriptions verb."""

import asyncio
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from graphrag.callbacks.workflow_callbacks import WorkflowCallbacks
from graphrag.index.operations.summarize_descriptions.description_summary_extractor import (
    SummarizeExtractor,
)
from graphrag.index.operations.summarize_descriptions.scoped_summary_extractor import (
    ScopedSummarizeExtractor,
    build_fragments,
)
from graphrag.index.operations.summarize_descriptions.typing import (
    SummarizedDescriptionResult,
)
from graphrag.index.utils.pickle_checkpoints import (
    checkpoint_dir,
    load_checkpoint,
    md5_hex,
    write_checkpoint,
)
from graphrag.logger.progress import ProgressTicker, progress_ticker

if TYPE_CHECKING:
    from graphrag_llm.completion import LLMCompletion

logger = logging.getLogger(__name__)

CLAIMS_COLUMNS = [
    "covariate_type",
    "type",
    "description",
    "subject_id",
    "object_id",
    "status",
    "start_date",
    "end_date",
    "source_text",
    "text_unit_id",
]


async def summarize_descriptions(
    entities_df: pd.DataFrame,
    relationships_df: pd.DataFrame,
    callbacks: WorkflowCallbacks,
    model: "LLMCompletion",
    max_summary_length: int,
    max_input_tokens: int,
    prompt: str,
    num_threads: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize entity and relationship descriptions from an entity graph, using a language model."""
    # Layer-3 recovery: each summarized item is checkpointed as a pickle so a
    # mid-stage disconnect only re-sends the items without one. The directory
    # is keyed by everything that shapes the outputs (graph content, prompt,
    # budgets); the per-item filename additionally hashes that item's inputs,
    # so an item whose description set changed is recomputed, never reused.
    ckpt_dir = _summary_checkpoint_dir(
        entities_df,
        relationships_df,
        prompt=prompt,
        max_summary_length=max_summary_length,
        max_input_tokens=max_input_tokens,
        mode="plain",
    )

    async def get_summarized(
        nodes: pd.DataFrame, edges: pd.DataFrame, semaphore: asyncio.Semaphore
    ):
        ticker_length = len(nodes) + len(edges)

        ticker = progress_ticker(
            callbacks.progress,
            ticker_length,
            description="Summarize entity/relationship description progress: ",
        )

        node_futures = [
            do_summarize_descriptions(
                str(row.title),  # type: ignore
                sorted(set(row.description)),  # type: ignore
                ticker,
                semaphore,
            )
            for row in nodes.itertuples(index=False)
        ]

        node_results = await asyncio.gather(*node_futures)

        node_descriptions = [
            {
                "title": result.id,
                "description": result.description,
            }
            for result in node_results
        ]

        edge_futures = [
            do_summarize_descriptions(
                (str(row.source), str(row.target)),  # type: ignore
                sorted(set(row.description)),  # type: ignore
                ticker,
                semaphore,
            )
            for row in edges.itertuples(index=False)
        ]

        edge_results = await asyncio.gather(*edge_futures)

        edge_descriptions = [
            {
                "source": result.id[0],
                "target": result.id[1],
                "description": result.description,
            }
            for result in edge_results
        ]

        entity_descriptions = pd.DataFrame(node_descriptions)
        relationship_descriptions = pd.DataFrame(edge_descriptions)
        return entity_descriptions, relationship_descriptions

    async def do_summarize_descriptions(
        id: str | tuple[str, str],
        descriptions: list[str],
        ticker: ProgressTicker,
        semaphore: asyncio.Semaphore,
    ):
        async with semaphore:
            ckpt_path = ckpt_dir / f"{_summary_item_key(id, descriptions)}.pkl"
            # Single-description items never reach the model — recompute those
            # instead of minting thousands of no-op checkpoint files.
            checkpointable = len(descriptions) > 1
            if checkpointable:
                cached = load_checkpoint(ckpt_path)
                if cached is not None:
                    ticker(1)
                    return cached
            results = await run_summarize_descriptions(
                id,
                descriptions,
                model,
                max_summary_length,
                max_input_tokens,
                prompt,
            )
            if checkpointable:
                write_checkpoint(ckpt_path, results)
            ticker(1)
        return results

    semaphore = asyncio.Semaphore(num_threads)

    return await get_summarized(entities_df, relationships_df, semaphore)


async def run_summarize_descriptions(
    id: str | tuple[str, str],
    descriptions: list[str],
    model: "LLMCompletion",
    max_summary_length: int,
    max_input_tokens: int,
    prompt: str,
) -> SummarizedDescriptionResult:
    """Run the graph intelligence entity extraction strategy."""
    extractor = SummarizeExtractor(
        model=model,
        summarization_prompt=prompt,
        on_error=lambda e, stack, details: logger.error(
            "Entity Extraction Error",
            exc_info=e,
            extra={"stack": stack, "details": details},
        ),
        max_summary_length=max_summary_length,
        max_input_tokens=max_input_tokens,
    )

    result = await extractor(id=id, descriptions=descriptions)
    return SummarizedDescriptionResult(id=result.id, description=result.description)


async def summarize_descriptions_scoped(
    entities_df: pd.DataFrame,
    relationships_df: pd.DataFrame,
    callbacks: WorkflowCallbacks,
    model: "LLMCompletion",
    max_summary_length: int,
    max_input_tokens: int,
    prompt: str,
    num_threads: int,
    text_unit_document_labels: dict[str, str],
    emit_claims: bool = False,
    context_relationships: int = 5,
    derive_scope: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Scope-aware sibling of summarize_descriptions.

    Fragments are paired with their source-document labels (the merge
    keeps description[i] aligned with text_unit_ids[i]), each entity's
    call carries its top-K doc-tagged relationships as context, and
    scoped claims parsed from entity calls are returned as a third
    DataFrame shaped for the covariates table (ids added by the caller).
    Edge calls never collect claims.
    """
    document_labels = set(text_unit_document_labels.values())
    entity_extractor = ScopedSummarizeExtractor(
        model=model,
        summarization_prompt=prompt,
        max_summary_length=max_summary_length,
        max_input_tokens=max_input_tokens,
        emit_claims=emit_claims,
        document_labels=document_labels,
        derive_scope=derive_scope,
    )
    edge_extractor = ScopedSummarizeExtractor(
        model=model,
        summarization_prompt=prompt,
        max_summary_length=max_summary_length,
        max_input_tokens=max_input_tokens,
        emit_claims=False,
    )
    edge_context = _build_edge_context_index(
        relationships_df, text_unit_document_labels
    )
    # Layer-3 recovery — same scheme as the plain path (see
    # summarize_descriptions); the scope-shaping knobs join the directory key
    # since they change what a call returns.
    ckpt_dir = _summary_checkpoint_dir(
        entities_df,
        relationships_df,
        prompt=prompt,
        max_summary_length=max_summary_length,
        max_input_tokens=max_input_tokens,
        mode="scoped",
        extra=f"{emit_claims}|{derive_scope}|{context_relationships}",
    )

    ticker = progress_ticker(
        callbacks.progress,
        len(entities_df) + len(relationships_df),
        description="Summarize entity/relationship description progress: ",
    )
    semaphore = asyncio.Semaphore(num_threads)

    async def do_node(row):
        async with semaphore:
            fragments = build_fragments(
                list(row.description),
                list(row.text_unit_ids),
                text_unit_document_labels,
            )
            context_lines = [
                line
                for _, line in edge_context.get(str(row.title), [])[
                    :context_relationships
                ]
            ]
            item_parts = [
                *(f"{f.label}|{f.text}" for f in fragments),
                *context_lines,
            ]
            ckpt_path = (
                ckpt_dir / f"{_summary_item_key(str(row.title), item_parts)}.pkl"
            )
            # ≤1 fragment never reaches the model — recompute, don't checkpoint.
            checkpointable = len(fragments) > 1
            if checkpointable:
                cached = load_checkpoint(ckpt_path)
                if cached is not None and not getattr(cached, "fallback", False):
                    ticker(1)
                    return cached
            result = await entity_extractor(
                str(row.title), fragments, context_lines or None
            )
            # A fallback result stands in for a failed call: leave it
            # un-checkpointed so a resumed run retries it instead of freezing
            # the stand-in as that item's summary.
            if checkpointable and not result.fallback:
                write_checkpoint(ckpt_path, result)
            ticker(1)
            return result

    async def do_edge(row):
        async with semaphore:
            fragments = build_fragments(
                list(row.description),
                list(row.text_unit_ids),
                text_unit_document_labels,
            )
            item_id = (str(row.source), str(row.target))
            item_parts = [f"{f.label}|{f.text}" for f in fragments]
            ckpt_path = ckpt_dir / f"{_summary_item_key(item_id, item_parts)}.pkl"
            checkpointable = len(fragments) > 1
            if checkpointable:
                cached = load_checkpoint(ckpt_path)
                if cached is not None and not getattr(cached, "fallback", False):
                    ticker(1)
                    return cached
            result = await edge_extractor(item_id, fragments)
            if checkpointable and not result.fallback:
                write_checkpoint(ckpt_path, result)
            ticker(1)
            return result

    node_results = await asyncio.gather(*[
        do_node(row) for row in entities_df.itertuples(index=False)
    ])
    edge_results = await asyncio.gather(*[
        do_edge(row) for row in relationships_df.itertuples(index=False)
    ])

    failed = sum(
        getattr(result, "fallback", False) for result in (*node_results, *edge_results)
    )
    if failed:
        logger.warning(
            "scoped summarize: %d of %d item(s) fell back to their raw fragments "
            "because the model call failed; they were not checkpointed, so a "
            "re-run retries them",
            failed,
            len(node_results) + len(edge_results),
        )

    entity_descriptions = pd.DataFrame([
        {"title": result.id, "description": result.description}
        for result in node_results
    ])
    relationship_descriptions = pd.DataFrame([
        {
            "source": result.id[0],
            "target": result.id[1],
            "description": result.description,
        }
        for result in edge_results
    ])

    claim_rows = [
        {
            "covariate_type": "scoped_fact",
            "type": claim.scope,
            "description": claim.statement,
            "subject_id": result.id,
            "object_id": None,
            "status": "TRUE",
            "start_date": None,
            "end_date": None,
            "source_text": claim.source_text,
            "text_unit_id": ",".join(claim.text_unit_ids),
        }
        for result in node_results
        for claim in result.claims
    ]
    claims = pd.DataFrame(claim_rows, columns=pd.Index(CLAIMS_COLUMNS))
    if len(claims):
        logger.info(
            "scoped summarize: %d claim(s) minted across %d entities",
            len(claims),
            claims["subject_id"].nunique(),
        )
    return entity_descriptions, relationship_descriptions, claims


def _summary_checkpoint_dir(
    entities_df: pd.DataFrame,
    relationships_df: pd.DataFrame,
    *,
    prompt: str,
    max_summary_length: int,
    max_input_tokens: int,
    mode: str,
    extra: str = "",
) -> Path:
    """Layer-3 checkpoint directory keyed by everything shaping the summaries.

    Sorted entity titles + sorted relationship pairs + prompt + budgets (and
    ``extra`` mode knobs), so any graph or config change starts a fresh
    directory instead of reusing stale summaries.
    """
    key = md5_hex(
        "\n".join([
            mode,
            extra,
            str(max_summary_length),
            str(max_input_tokens),
            ",".join(sorted(entities_df["title"].astype(str))),
            ",".join(
                sorted(
                    f"{s}->{t}"
                    for s, t in zip(
                        relationships_df["source"],
                        relationships_df["target"],
                        strict=True,
                    )
                )
            ),
            prompt,
        ])
    )
    return checkpoint_dir("graphrag_summ", key)


def _summary_item_key(id: str | tuple[str, str], parts: list[str]) -> str:
    """Per-item checkpoint key: the item id plus the exact inputs summarized.

    Hashing the inputs (not just the id) means an item whose description set
    changed since the checkpoint is recomputed rather than served stale.
    """
    item_id = f"node:{id}" if isinstance(id, str) else f"edge:{id[0]}|{id[1]}"
    return md5_hex("\x00".join([item_id, *parts]))


def _build_edge_context_index(
    relationships_df: pd.DataFrame,
    labels: dict[str, str],
) -> dict[str, list[tuple[float, str]]]:
    """Index each entity's edges as doc-tagged context lines, strongest first."""
    index: dict[str, list[tuple[float, str]]] = {}
    for row in relationships_df.itertuples(index=False):
        text_units = list(row.text_unit_ids)  # type: ignore
        edge_labels = sorted({
            labels[text_unit] for text_unit in text_units if text_unit in labels
        })
        label = ", ".join(edge_labels) if edge_labels else "UNKNOWN DOCUMENT"
        fragments = list(row.description)  # type: ignore
        first = str(fragments[0])[:240] if len(fragments) else ""
        line = f"- [{label}] {row.source} -> {row.target}: {first}"
        weight = float(getattr(row, "weight", 1.0) or 1.0)
        index.setdefault(str(row.source), []).append((weight, line))
        index.setdefault(str(row.target), []).append((weight, line))
    for lines in index.values():
        lines.sort(key=lambda entry: -entry[0])
    return index
