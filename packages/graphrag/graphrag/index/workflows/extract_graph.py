# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""A module containing run_workflow method definition."""

import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import pandas as pd
from graphrag_llm.completion import create_completion
from graphrag_llm.embedding import create_embedding

from graphrag.cache.cache_key_creator import cache_key_creator
from graphrag.callbacks.workflow_callbacks import WorkflowCallbacks
from graphrag.config.enums import AsyncType
from graphrag.config.models.graph_rag_config import GraphRagConfig
from graphrag.data_model.data_reader import DataReader
from graphrag.data_model.schemas import COVARIATES_FINAL_COLUMNS, DOCUMENT_IDS
from graphrag.index.operations.extract_graph.extract_graph import (
    TwoPhaseVariant,
)
from graphrag.index.operations.extract_graph.extract_graph import (
    extract_graph as extractor,
)
from graphrag.index.operations.summarize_descriptions.scoped_summary_extractor import (
    sanitize_scope_label,
)
from graphrag.index.operations.summarize_descriptions.summarize_descriptions import (
    summarize_descriptions,
    summarize_descriptions_scoped,
)
from graphrag.index.typing.context import PipelineRunContext
from graphrag.index.typing.workflow import WorkflowFunctionOutput
from graphrag.prompts.index.summarize_descriptions import (
    SCOPED_SUMMARIZE_DERIVED_PROMPT,
    SCOPED_SUMMARIZE_PROMPT,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from graphrag_llm.completion import LLMCompletion

logger = logging.getLogger(__name__)


async def run_workflow(
    config: GraphRagConfig,
    context: PipelineRunContext,
) -> WorkflowFunctionOutput:
    """All the steps to create the base entity graph."""
    logger.info("Workflow started: extract_graph")
    reader = DataReader(context.output_table_provider)
    text_units = await reader.text_units()

    extraction_model_config = config.get_completion_model_config(
        config.extract_graph.completion_model_id
    )
    extraction_prompts = config.extract_graph.resolved_prompts()
    extraction_model = create_completion(
        extraction_model_config,
        cache=context.cache.child(config.extract_graph.model_instance_name),
        cache_key_creator=cache_key_creator,
    )

    summarization_model_config = config.get_completion_model_config(
        config.summarize_descriptions.completion_model_id
    )
    summarization_prompts = config.summarize_descriptions.resolved_prompts()
    summarization_model = create_completion(
        summarization_model_config,
        cache=context.cache.child(config.summarize_descriptions.model_instance_name),
        cache_key_creator=cache_key_creator,
    )

    scoped_cfg = config.scoped_facts
    summarize_prompt = summarization_prompts.summarize_prompt
    scoped_labels: dict[str, str] | None = None
    if scoped_cfg.enabled:
        if "document_id" in text_units.columns:
            documents = await reader.documents()
            doc_titles = dict(zip(documents["id"], documents["title"], strict=True))

            def _label(title: str) -> str:
                if scoped_cfg.label_pattern:
                    title = re.sub(
                        scoped_cfg.label_pattern,
                        scoped_cfg.label_replacement,
                        str(title),
                    )
                return sanitize_scope_label(title)

            scoped_labels = {
                text_unit: _label(doc_titles.get(doc, doc))
                for text_unit, doc in zip(
                    text_units["id"], text_units["document_id"], strict=True
                )
            }
            if scoped_cfg.label_pattern:
                logger.info(
                    "scoped_facts: label_pattern produced %d scope label(s): %s",
                    len(set(scoped_labels.values())),
                    sorted(set(scoped_labels.values())),
                )
        else:
            logger.warning(
                "scoped_facts: text units have no document_id column; "
                "falling back to plain summarization"
            )
        if scoped_labels is not None and not (
            summarize_prompt and "{fragment_list}" in summarize_prompt
        ):
            summarize_prompt = (
                SCOPED_SUMMARIZE_DERIVED_PROMPT
                if scoped_cfg.derive_scope
                else SCOPED_SUMMARIZE_PROMPT
            )
            logger.info(
                "scoped_facts: configured summarize prompt lacks {fragment_list}; "
                "using the built-in %s merge prompt",
                "derived-scope" if scoped_cfg.derive_scope else "scoped",
            )

    self_reference_map: dict[str, str] | None = None
    if config.extract_graph.filer_alias_file and "document_id" in text_units.columns:
        # A relative path resolves against the project root: load_config
        # (set_cwd=True) chdirs into the config file's directory, the same
        # mechanism that resolves relative prompt paths.
        alias_map = json.loads(
            Path(config.extract_graph.filer_alias_file).read_text(encoding="utf-8")
        )
        documents = await reader.documents()
        doc_canonical = {
            doc_id: alias_map[str(title)]
            for doc_id, title in zip(documents["id"], documents["title"], strict=True)
            if str(title) in alias_map
        }
        self_reference_map = {
            str(tu): doc_canonical[doc]
            for tu, doc in zip(text_units["id"], text_units["document_id"], strict=True)
            if doc in doc_canonical
        }
        logger.info(
            "extract_graph: filer_alias_file mapped %d/%d text unit(s) to %d "
            "canonical filer name(s)",
            len(self_reference_map),
            len(text_units),
            len(set(self_reference_map.values())),
        )

    # Cosine fill for the capped phase-2 salience list: embed titles and
    # chunks with the pipeline's configured embedding model (local for this
    # recipe — the completion endpoint is not involved). Only built when the
    # cap is active, so vanilla runs never construct an embedder here.
    embed_texts: Callable[[list[str]], Awaitable[list[list[float]]]] | None = None
    embed_model_id: str | None = None
    if config.extract_graph.two_phase and config.extract_graph.entity_list_max:
        embed_model_config = config.get_embedding_model_config(
            config.embed_text.embedding_model_id
        )
        embedder = create_embedding(embed_model_config)
        embed_model_id = embed_model_config.model

        async def embed_texts_impl(texts: list[str]) -> list[list[float]]:
            response = await embedder.embedding_async(input=texts)
            return [list(v) for v in response.embeddings]

        embed_texts = embed_texts_impl

    (
        entities,
        relationships,
        raw_entities,
        raw_relationships,
        claims,
    ) = await extract_graph(
        text_units=text_units,
        callbacks=context.callbacks,
        extraction_model=extraction_model,
        extraction_prompt=extraction_prompts.extraction_prompt,
        relationship_prompt=extraction_prompts.relationship_prompt,
        two_phase=config.extract_graph.two_phase,
        relationship_passes=config.extract_graph.relationship_passes,
        inline_endpoint_classification=config.extract_graph.inline_endpoint_classification,
        phase1_entities_only=config.extract_graph.phase1_entities_only,
        pass_entity_list=config.extract_graph.pass_entity_list,
        entity_list_max=config.extract_graph.entity_list_max,
        embed_texts=embed_texts,
        embed_model_id=embed_model_id,
        variant=config.extract_graph.variant,
        self_reference_map=self_reference_map,
        stateless_gleanings=config.extract_graph.stateless_gleanings,
        merge_name_variants=config.extract_graph.merge_name_variants,
        entity_types=config.extract_graph.entity_types,
        max_gleanings=config.extract_graph.max_gleanings,
        extraction_num_threads=config.concurrent_requests,
        extraction_async_type=config.async_mode,
        summarization_model=summarization_model,
        max_summary_length=config.summarize_descriptions.max_length,
        max_input_tokens=config.summarize_descriptions.max_input_tokens,
        summarization_prompt=summarize_prompt,
        summarization_num_threads=config.concurrent_requests,
        derive_document_ids=scoped_cfg.enabled,
        scoped_labels=scoped_labels,
        emit_claims=scoped_cfg.emit_claims,
        context_relationships=scoped_cfg.context_relationships,
        derive_scope=scoped_cfg.derive_scope,
    )

    await context.output_table_provider.write_dataframe("entities", entities)
    await context.output_table_provider.write_dataframe("relationships", relationships)

    if claims is not None and len(claims):
        claims = claims.copy()
        claims["id"] = [str(uuid4()) for _ in range(len(claims))]
        claims["human_readable_id"] = range(len(claims))
        claims = claims.loc[:, COVARIATES_FINAL_COLUMNS]
        await context.output_table_provider.write_dataframe("covariates", claims)
        logger.info("scoped_facts: wrote %d scoped claim(s) to covariates", len(claims))

    if config.snapshots.raw_graph:
        await context.output_table_provider.write_dataframe(
            "raw_entities", raw_entities
        )
        await context.output_table_provider.write_dataframe(
            "raw_relationships", raw_relationships
        )

    logger.info("Workflow completed: extract_graph")
    return WorkflowFunctionOutput(
        result={
            "entities": entities,
            "relationships": relationships,
        }
    )


async def extract_graph(
    text_units: pd.DataFrame,
    callbacks: WorkflowCallbacks,
    extraction_model: "LLMCompletion",
    extraction_prompt: str,
    entity_types: list[str],
    max_gleanings: int,
    extraction_num_threads: int,
    extraction_async_type: AsyncType,
    summarization_model: "LLMCompletion",
    max_summary_length: int,
    max_input_tokens: int,
    summarization_prompt: str,
    summarization_num_threads: int,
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
    derive_document_ids: bool = False,
    scoped_labels: dict[str, str] | None = None,
    emit_claims: bool = False,
    context_relationships: int = 5,
    derive_scope: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """All the steps to create the base entity graph.

    Returns (entities, relationships, raw_entities, raw_relationships,
    claims). Claims is None unless scoped_labels is provided, in which
    case summarization runs scope-aware and any merge-time claims come
    back shaped for the covariates table.
    """
    # this returns a graph for each text unit, to be merged later
    extracted_entities, extracted_relationships = await extractor(
        text_units=text_units,
        callbacks=callbacks,
        text_column="text",
        id_column="id",
        model=extraction_model,
        prompt=extraction_prompt,
        entity_types=entity_types,
        max_gleanings=max_gleanings,
        num_threads=extraction_num_threads,
        async_type=extraction_async_type,
        two_phase=two_phase,
        relationship_prompt=relationship_prompt,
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

    if len(extracted_entities) == 0:
        error_msg = "Graph Extraction failed. No entities detected during extraction."
        logger.error(error_msg)
        raise ValueError(error_msg)

    if len(extracted_relationships) == 0:
        error_msg = (
            "Graph Extraction failed. No relationships detected during extraction."
        )
        logger.error(error_msg)
        raise ValueError(error_msg)

    if derive_document_ids:
        if "document_id" in text_units.columns:
            text_unit_to_document = dict(
                zip(text_units["id"], text_units["document_id"], strict=True)
            )
            extracted_entities = _attach_document_ids(
                extracted_entities, text_unit_to_document, "entities"
            )
            extracted_relationships = _attach_document_ids(
                extracted_relationships, text_unit_to_document, "relationships"
            )
        else:
            logger.warning(
                "scoped_facts: text units have no document_id column; "
                "skipping document_ids derivation"
            )

    # copy these as is before any summarization
    raw_entities = extracted_entities.copy()
    raw_relationships = extracted_relationships.copy()

    entities, relationships, claims = await get_summarized_entities_relationships(
        extracted_entities=extracted_entities,
        extracted_relationships=extracted_relationships,
        callbacks=callbacks,
        model=summarization_model,
        max_summary_length=max_summary_length,
        max_input_tokens=max_input_tokens,
        summarization_prompt=summarization_prompt,
        num_threads=summarization_num_threads,
        scoped_labels=scoped_labels,
        emit_claims=emit_claims,
        context_relationships=context_relationships,
        derive_scope=derive_scope,
    )

    return (entities, relationships, raw_entities, raw_relationships, claims)


async def get_summarized_entities_relationships(
    extracted_entities: pd.DataFrame,
    extracted_relationships: pd.DataFrame,
    callbacks: WorkflowCallbacks,
    model: "LLMCompletion",
    max_summary_length: int,
    max_input_tokens: int,
    summarization_prompt: str,
    num_threads: int,
    scoped_labels: dict[str, str] | None = None,
    emit_claims: bool = False,
    context_relationships: int = 5,
    derive_scope: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Summarize the entities and relationships."""
    claims: pd.DataFrame | None = None
    if scoped_labels is not None:
        (
            entity_summaries,
            relationship_summaries,
            claims,
        ) = await summarize_descriptions_scoped(
            entities_df=extracted_entities,
            relationships_df=extracted_relationships,
            callbacks=callbacks,
            model=model,
            max_summary_length=max_summary_length,
            max_input_tokens=max_input_tokens,
            prompt=summarization_prompt,
            num_threads=num_threads,
            text_unit_document_labels=scoped_labels,
            emit_claims=emit_claims,
            context_relationships=context_relationships,
            derive_scope=derive_scope,
        )
    else:
        entity_summaries, relationship_summaries = await summarize_descriptions(
            entities_df=extracted_entities,
            relationships_df=extracted_relationships,
            callbacks=callbacks,
            model=model,
            max_summary_length=max_summary_length,
            max_input_tokens=max_input_tokens,
            prompt=summarization_prompt,
            num_threads=num_threads,
        )

    relationships = extracted_relationships.drop(columns=["description"]).merge(
        relationship_summaries, on=["source", "target"], how="left"
    )

    extracted_entities.drop(columns=["description"], inplace=True)
    entities = extracted_entities.merge(entity_summaries, on="title", how="left")
    return entities, relationships, claims


def _attach_document_ids(
    df: pd.DataFrame,
    text_unit_to_document: dict[str, str],
    kind: str,
) -> pd.DataFrame:
    """Add a document_ids column derived from each row's text_unit_ids.

    Every extraction record carries its source chunk id, so this is a
    deterministic join, not an inference. A text unit id that fails to
    resolve to a document means a record was minted without chunk
    provenance — that invariant violation is surfaced loudly.
    """
    unresolved: set[str] = set()

    def to_documents(text_unit_ids: Any) -> list[str]:
        documents: set[str] = set()
        for tu in text_unit_ids if text_unit_ids is not None else []:
            doc = text_unit_to_document.get(tu)
            if doc is None:
                unresolved.add(tu)
            else:
                documents.add(doc)
        return sorted(documents)

    df = df.copy()
    df[DOCUMENT_IDS] = df["text_unit_ids"].apply(to_documents)
    if unresolved:
        logger.warning(
            "scoped_facts: %d text unit id(s) on %s did not resolve to a "
            "document — records minted without chunk provenance? e.g. %s",
            len(unresolved),
            kind,
            sorted(unresolved)[:5],
        )
    else:
        logger.info(
            "scoped_facts: document_ids derived for %d %s (all text units resolved)",
            len(df),
            kind,
        )
    return df
