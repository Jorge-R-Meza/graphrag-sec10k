# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""A module containing run_workflow method definition."""

import logging
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any, cast
from uuid import uuid4

import numpy as np
import pandas as pd
from graphrag_storage.tables.table import Table

from graphrag.config.models.graph_rag_config import GraphRagConfig
from graphrag.data_model.data_reader import DataReader
from graphrag.data_model.schemas import COMMUNITIES_FINAL_COLUMNS, DOCUMENT_IDS
from graphrag.index.operations.cluster_graph import cluster_graph
from graphrag.index.typing.context import PipelineRunContext
from graphrag.index.typing.workflow import WorkflowFunctionOutput

logger = logging.getLogger(__name__)


async def run_workflow(
    config: GraphRagConfig,
    context: PipelineRunContext,
) -> WorkflowFunctionOutput:
    """All the steps to transform final communities."""
    logger.info("Workflow started: create_communities")
    reader = DataReader(context.output_table_provider)
    relationships = await reader.relationships()

    max_cluster_size = config.cluster_graph.max_cluster_size
    use_lcc = config.cluster_graph.use_lcc
    seed = config.cluster_graph.seed

    text_unit_to_document: dict[str, str] | None = None
    if config.document_scoped_communities.enabled:
        text_units = await reader.text_units()
        text_unit_to_document = dict(
            zip(text_units["id"], text_units["document_id"], strict=True)
        )
        exclude_patterns = config.document_scoped_communities.exclude_documents
        group_pattern = config.document_scoped_communities.group_pattern
        doc_titles: dict[str, str] = {}
        if exclude_patterns or group_pattern:
            documents = await reader.documents()
            doc_titles = dict(zip(documents["id"], documents["title"], strict=True))
        if exclude_patterns:
            excluded_ids = {
                doc_id
                for doc_id, title in doc_titles.items()
                if any(re.search(p, str(title)) for p in exclude_patterns)
            }
            if excluded_ids:
                logger.info(
                    "document-scoped clustering: excluding %d document(s) from "
                    "community formation: %s",
                    len(excluded_ids),
                    [doc_titles[d] for d in excluded_ids],
                )
                text_unit_to_document = {
                    tu: doc
                    for tu, doc in text_unit_to_document.items()
                    if doc not in excluded_ids
                }
        if group_pattern:
            # Partition by scope group instead of document: several documents
            # (e.g. one company's filings across years) share a key, so
            # communities may span them but never cross groups. Unmatched
            # titles pass through re.sub unchanged and stay per-document.
            replacement = config.document_scoped_communities.group_replacement
            text_unit_to_document = {
                tu: re.sub(group_pattern, replacement, str(doc_titles.get(doc, doc)))
                for tu, doc in text_unit_to_document.items()
            }
            groups = sorted(set(text_unit_to_document.values()))
            logger.info(
                "document-scoped clustering: group_pattern partitioned %d "
                "document(s) into %d scope group(s): %s",
                len(doc_titles),
                len(groups),
                groups,
            )

    async with (
        context.output_table_provider.open("entities") as entities_table,
        context.output_table_provider.open("communities") as communities_table,
    ):
        sample_rows = await create_communities(
            communities_table,
            entities_table,
            relationships,
            max_cluster_size=max_cluster_size,
            use_lcc=use_lcc,
            seed=seed,
            text_unit_to_document=text_unit_to_document,
        )

    logger.info("Workflow completed: create_communities")
    return WorkflowFunctionOutput(result=sample_rows)


async def create_communities(
    communities_table: Table,
    entities_table: Table,
    relationships: pd.DataFrame,
    max_cluster_size: int,
    use_lcc: bool,
    seed: int | None = None,
    text_unit_to_document: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Build communities from clustered relationships and stream rows to the table.

    Args
    ----
        communities_table: Table
            Output table to write community rows to.
        entities_table: Table
            Table containing entity rows.
        relationships: pd.DataFrame
            Relationships DataFrame with source, target, weight,
            text_unit_ids columns.
        max_cluster_size: int
            Maximum cluster size for hierarchical Leiden.
        use_lcc: bool
            Whether to restrict to the largest connected component.
        seed: int | None
            Random seed for deterministic clustering.
        text_unit_to_document: dict[str, str] | None
            Text unit id -> partition key mapping. Keys are document ids by
            default, or scope-group labels when group_pattern collapses
            several documents into one group. Each entity is assigned to its
            dominant key and clustering runs per key, so no community ever
            crosses partition keys; a document_ids column (holding the keys)
            is added to the output.

    Returns
    -------
        list[dict[str, Any]]
            Sample of up to 5 community rows for logging.
    """
    title_to_entity_id: dict[str, str] = {}
    entity_text_units: dict[str, list[str]] = {}
    async for row in entities_table:
        title_to_entity_id[row["title"]] = row["id"]
        if text_unit_to_document is not None:
            tu_ids = row.get("text_unit_ids")
            entity_text_units[row["title"]] = list(tu_ids) if tu_ids is not None else []

    node_groups: dict[str, str] | None = None
    if text_unit_to_document is not None:
        node_groups = _dominant_document_groups(
            entity_text_units, text_unit_to_document
        )

    clusters = cluster_graph(
        relationships,
        max_cluster_size,
        use_lcc,
        seed=seed,
        node_groups=node_groups,
    )

    communities = pd.DataFrame(
        clusters, columns=pd.Index(["level", "community", "parent", "title"])
    ).explode("title")
    communities["community"] = communities["community"].astype(int)

    # map each community to its source documents (single-doc by construction)
    community_documents: pd.DataFrame | None = None
    if node_groups is not None:
        community_documents = (
            communities
            .assign(document_id=communities["title"].map(node_groups))
            .dropna(subset=["document_id"])
            .groupby("community")["document_id"]
            .agg(lambda docs: sorted(set(docs)))
            .rename(DOCUMENT_IDS)
            .reset_index()
        )

    # aggregate entity ids for each community
    entity_map = communities[["community", "title"]].copy()
    entity_map["entity_id"] = entity_map["title"].map(title_to_entity_id)
    entity_ids = (
        entity_map
        .dropna(subset=["entity_id"])
        .groupby("community")
        .agg(entity_ids=("entity_id", list))
        .reset_index()
    )

    # aggregate relationship ids per community, limited to
    # intra-community edges (source and target in the same community).
    # Process one hierarchy level at a time to keep intermediate
    # DataFrames small, then concat the grouped results once at the end.
    level_results = []
    for level in communities["level"].unique():
        level_comms = communities[communities["level"] == level]
        with_source = relationships.merge(
            level_comms, left_on="source", right_on="title", how="inner"
        )
        with_both = with_source.merge(
            level_comms, left_on="target", right_on="title", how="inner"
        )
        intra = with_both[with_both["community_x"] == with_both["community_y"]]
        if intra.empty:
            continue
        grouped = (
            intra
            .explode("text_unit_ids")
            .groupby(["community_x", "parent_x"])
            .agg(
                relationship_ids=("id", list),
                text_unit_ids=("text_unit_ids", list),
            )
            .reset_index()
        )
        grouped["level"] = level
        level_results.append(grouped)

    all_grouped = pd.concat(level_results, ignore_index=True).rename(
        columns={
            "community_x": "community",
            "parent_x": "parent",
        }
    )

    # deduplicate the lists
    all_grouped["relationship_ids"] = all_grouped["relationship_ids"].apply(
        lambda x: sorted(set(x))
    )
    all_grouped["text_unit_ids"] = all_grouped["text_unit_ids"].apply(
        lambda x: sorted(set(x))
    )

    # join it all up and add some new fields
    final_communities = all_grouped.merge(entity_ids, on="community", how="inner")
    final_communities["id"] = [str(uuid4()) for _ in range(len(final_communities))]
    final_communities["human_readable_id"] = final_communities["community"]
    final_communities["title"] = "Community " + final_communities["community"].astype(
        str
    )
    final_communities["parent"] = final_communities["parent"].astype(int)
    # collect the children so we have a tree going both ways
    parent_grouped = cast(
        "pd.DataFrame",
        final_communities.groupby("parent").agg(children=("community", "unique")),
    )
    final_communities = final_communities.merge(
        parent_grouped,
        left_on="community",
        right_on="parent",
        how="left",
    )
    # replace NaN children with empty list
    final_communities["children"] = final_communities["children"].apply(
        lambda x: x if isinstance(x, np.ndarray) else []  # type: ignore
    )
    # add fields for incremental update tracking
    final_communities["period"] = datetime.now(timezone.utc).date().isoformat()
    final_communities["size"] = final_communities.loc[:, "entity_ids"].apply(len)

    output_columns = COMMUNITIES_FINAL_COLUMNS
    if community_documents is not None:
        final_communities = final_communities.merge(
            community_documents, on="community", how="left"
        )
        final_communities[DOCUMENT_IDS] = final_communities[DOCUMENT_IDS].apply(
            lambda x: x if isinstance(x, list) else []
        )
        output_columns = [*COMMUNITIES_FINAL_COLUMNS, DOCUMENT_IDS]

    output = final_communities.loc[:, output_columns]
    rows = output.to_dict("records")
    sample_rows: list[dict[str, Any]] = []
    for row in rows:
        row = _sanitize_row(row)
        await communities_table.write(row)
        if len(sample_rows) < 5:
            sample_rows.append(row)
    return sample_rows


def _dominant_document_groups(
    entity_text_units: dict[str, list[str]],
    text_unit_to_document: dict[str, str],
) -> dict[str, str]:
    """Assign each entity to the source document backing most of its text units.

    Ties break to the lexicographically smallest document id for determinism.
    Entities with no resolvable document are omitted; their edges are then
    excluded from clustering, so they join no community.
    """
    groups: dict[str, str] = {}
    unresolved = 0
    for title, text_unit_ids in entity_text_units.items():
        counts = Counter(
            doc
            for tu in text_unit_ids
            if (doc := text_unit_to_document.get(tu)) is not None
        )
        if not counts:
            unresolved += 1
            continue
        groups[title] = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    if unresolved:
        logger.warning(
            "document-scoped clustering: %d entities have no resolvable source "
            "document and will not join any community",
            unresolved,
        )
    return groups


def _sanitize_row(row: dict[str, Any]) -> dict[str, Any]:
    """Convert numpy types to native Python types for table serialization."""
    sanitized = {}
    for key, value in row.items():
        if isinstance(value, np.ndarray):
            sanitized[key] = value.tolist()
        elif isinstance(value, np.integer):
            sanitized[key] = int(value)
        elif isinstance(value, np.floating):
            sanitized[key] = float(value)
        else:
            sanitized[key] = value
    return sanitized
