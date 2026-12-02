# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Workflow: learned cross-document entity resolution (Phase C)."""

import logging
from uuid import uuid4

import numpy as np
from graphrag_llm.completion import create_completion
from graphrag_llm.embedding import create_embedding

from graphrag.cache.cache_key_creator import cache_key_creator
from graphrag.config.models.graph_rag_config import GraphRagConfig
from graphrag.data_model.data_reader import DataReader
from graphrag.data_model.schemas import COVARIATES_FINAL_COLUMNS
from graphrag.index.operations.resolve_entity_analogs import resolve_entity_analogs
from graphrag.index.operations.summarize_descriptions.scoped_summary_extractor import (
    UNKNOWN_DOCUMENT_LABEL,
    ScopedSummarizeExtractor,
    sanitize_scope_label,
)
from graphrag.index.typing.context import PipelineRunContext
from graphrag.index.typing.workflow import WorkflowFunctionOutput
from graphrag.prompts.index.resolve_entity_analogs import ANALOG_ADJUDICATION_PROMPT
from graphrag.prompts.index.summarize_descriptions import SCOPED_SUMMARIZE_PROMPT

logger = logging.getLogger(__name__)


async def run_workflow(
    config: GraphRagConfig,
    context: PipelineRunContext,
) -> WorkflowFunctionOutput:
    """Resolve differently-named analog entities into identity hubs."""
    logger.info("Workflow started: resolve_entity_analogs")
    cfg = config.resolve_entity_analogs
    if not cfg.enabled:
        logger.info("resolve_entity_analogs disabled; skipping")
        return WorkflowFunctionOutput(result=None)

    reader = DataReader(context.output_table_provider)
    entities = await reader.entities()
    relationships = await reader.relationships()
    documents = await reader.documents()

    if len(entities) < 2 or "document_ids" not in entities.columns:
        logger.warning(
            "resolve_entity_analogs needs document_ids (enable scoped_facts); skipping"
        )
        return WorkflowFunctionOutput(result=None)

    doc_label = {
        doc_id: sanitize_scope_label(title)
        for doc_id, title in zip(documents["id"], documents["title"], strict=True)
    }
    document_labels = set(doc_label.values())

    def dominant_label(doc_ids: object) -> str:
        for d in list(doc_ids) if isinstance(doc_ids, (list, np.ndarray)) else []:
            if d in doc_label:
                return doc_label[d]
        return UNKNOWN_DOCUMENT_LABEL

    entity_doc_labels = [dominant_label(v) for v in entities["document_ids"]]

    # entity-description embeddings (local model — free)
    embed_model = create_embedding(
        config.get_embedding_model_config(config.embed_text.embedding_model_id),
        cache=context.cache.child(config.embed_text.model_instance_name),
        cache_key_creator=cache_key_creator,
    )
    texts = [
        f"{t}: {d}"
        for t, d in zip(
            entities["title"], entities["description"].fillna(""), strict=True
        )
    ]
    embeddings = _embed_all(embed_model, texts)

    # models for adjudication (binary judge) and the scope-aware merge
    completion_model = create_completion(
        config.get_completion_model_config(
            config.summarize_descriptions.completion_model_id
        ),
        cache=context.cache.child("resolve_entity_analogs"),
        cache_key_creator=cache_key_creator,
    )
    scoped_extractor = ScopedSummarizeExtractor(
        model=completion_model,
        summarization_prompt=SCOPED_SUMMARIZE_PROMPT,
        max_summary_length=config.summarize_descriptions.max_length,
        max_input_tokens=config.summarize_descriptions.max_input_tokens,
        emit_claims=config.scoped_facts.emit_claims,
        document_labels=document_labels,
    )

    new_entities, new_relationships, claims, stats = await resolve_entity_analogs(
        entities,
        relationships,
        embeddings,
        entity_doc_labels,
        completion_model=completion_model,
        adjudication_prompt=ANALOG_ADJUDICATION_PROMPT,
        scoped_extractor=scoped_extractor,
        similarity_threshold=cfg.similarity_threshold,
        top_k_candidates=cfg.top_k_candidates,
        same_type_only=cfg.same_type_only,
        cross_document_only=cfg.cross_document_only,
        auto_merge_exact=cfg.auto_merge_exact,
        max_adjudication_pairs=cfg.max_adjudication_pairs,
        max_cluster_size=cfg.max_cluster_size,
        num_threads=config.concurrent_requests,
    )

    await context.output_table_provider.write_dataframe("entities", new_entities)
    await context.output_table_provider.write_dataframe(
        "relationships", new_relationships
    )

    if claims:
        await _append_claims_to_covariates(context, claims)

    logger.info("Workflow completed: resolve_entity_analogs | %s", stats)
    return WorkflowFunctionOutput(result=stats)


def _embed_all(embed_model, texts: list[str], batch: int = 256) -> np.ndarray:
    """Embed all texts with the local model, returning an (n, d) matrix."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch):
        chunk = texts[start : start + batch]
        response = embed_model.embedding(input=chunk)
        vectors.extend(response.embeddings)
    return np.asarray(vectors, dtype=np.float32)


async def _append_claims_to_covariates(context, claims) -> None:
    """Append merge-time scoped claims to the covariates table."""
    import pandas as pd

    rows = [
        {
            "id": str(uuid4()),
            "human_readable_id": i,
            "covariate_type": "scoped_fact",
            "type": claim.scope,
            "description": claim.statement,
            "subject_id": subject,
            "object_id": None,
            "status": "TRUE",
            "start_date": None,
            "end_date": None,
            "source_text": claim.source_text,
            "text_unit_id": ",".join(claim.text_unit_ids),
        }
        for i, (subject, claim) in enumerate(claims)
    ]
    new_df = pd.DataFrame(rows, columns=COVARIATES_FINAL_COLUMNS)
    if await context.output_table_provider.has("covariates"):
        existing = await context.output_table_provider.read_dataframe("covariates")
        start = len(existing)
        new_df["human_readable_id"] = range(start, start + len(new_df))
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df
    await context.output_table_provider.write_dataframe("covariates", combined)
    logger.info(
        "resolve_entity_analogs: wrote %d merge claim(s) to covariates", len(rows)
    )
