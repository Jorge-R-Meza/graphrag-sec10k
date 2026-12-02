# Copyright (C) 2026 Microsoft Corporation.
# Licensed under the MIT License

"""Utility functions for graph extraction operations."""

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def filter_orphan_relationships(
    relationships: pd.DataFrame,
    entities: pd.DataFrame,
) -> pd.DataFrame:
    """Remove relationships whose source or target has no entity entry.

    After LLM graph extraction, the model may hallucinate entity
    names in relationships that have no corresponding entity row.
    This function drops those dangling references so downstream
    processing never encounters broken graph edges.

    Parameters
    ----------
    relationships:
        Merged relationship DataFrame with at least ``source``
        and ``target`` columns.
    entities:
        Merged entity DataFrame with at least a ``title`` column.

    Returns
    -------
    pd.DataFrame
        Relationships filtered to only those whose ``source``
        and ``target`` both appear in ``entities["title"]``.
    """
    if relationships.empty or entities.empty:
        return relationships.iloc[0:0].reset_index(drop=True)

    entity_titles = set(entities["title"])
    before_count = len(relationships)
    mask = relationships["source"].isin(entity_titles) & relationships["target"].isin(
        entity_titles
    )
    filtered = relationships[mask].reset_index(drop=True)
    dropped = before_count - len(filtered)
    if dropped > 0:
        logger.warning(
            "Dropped %d relationship(s) referencing non-existent entities.",
            dropped,
        )
    return filtered


def merge_entities(entity_dfs) -> pd.DataFrame:
    """Merge per-chunk entity frames: group on (title, type), aggregate sources."""
    all_entities = pd.concat(entity_dfs, ignore_index=True)
    return (
        all_entities
        .groupby(["title", "type"], sort=False)
        .agg(
            description=("description", list),
            text_unit_ids=("source_id", list),
            frequency=("source_id", "count"),
        )
        .reset_index()
    )


def merge_relationships(relationship_dfs) -> pd.DataFrame:
    """Merge per-chunk relationship frames: group on (source, target), sum weights."""
    all_relationships = pd.concat(relationship_dfs, ignore_index=False)
    return (
        all_relationships
        .groupby(["source", "target"], sort=False)
        .agg(
            description=("description", list),
            text_unit_ids=("source_id", list),
            weight=("weight", "sum"),
        )
        .reset_index()
    )
