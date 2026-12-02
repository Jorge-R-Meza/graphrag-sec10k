# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Apply an alias mapping to merge duplicate entities into canonical nodes."""

import logging
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


def resolve_entity_aliases(
    entities: pd.DataFrame,
    relationships: pd.DataFrame,
    alias_to_canonical: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collapse alias entities into their canonical entity.

    Runs after ``extract_graph`` and before ``finalize_graph``, so it only has
    to touch the entities and relationships frames; downstream artifacts
    (text_units.entity_ids, communities, covariates) have not been built yet,
    and ``finalize_graph`` reassigns entity IDs afterward.

    For each canonical entity, alias rows are absorbed: ``text_unit_ids`` are
    unioned, ``frequency`` is summed, descriptions are concatenated, and the
    list of alias titles is appended to the description so it remains visible
    in the local-search Entities table and in the entity description embedding.

    Relationships have their ``source``/``target`` titles rewritten to the
    canonical title; self-loops created by the rewrite are dropped; and parallel
    edges between the same canonical pair are aggregated (weights summed,
    ``text_unit_ids`` unioned, descriptions concatenated).

    Args
    ----
        entities: extracted entities frame.
        relationships: extracted relationships frame.
        alias_to_canonical: mapping of alias title -> canonical title.

    Returns
    -------
        ``(entities, relationships)`` with the mapping applied. If the mapping
        is empty or no entries are usable, the inputs are returned unchanged.
    """
    if not alias_to_canonical:
        return entities, relationships

    valid = _validate_mapping(alias_to_canonical, entities)
    if not valid:
        return entities, relationships

    canonical_to_aliases: dict[str, list[str]] = {}
    for alias, canonical in valid.items():
        canonical_to_aliases.setdefault(canonical, []).append(alias)

    merged_entities = _merge_entities(entities, valid, canonical_to_aliases)
    merged_relationships = _rewrite_relationships(relationships, valid)
    return merged_entities, merged_relationships


def _validate_mapping(
    alias_to_canonical: dict[str, str], entities: pd.DataFrame
) -> dict[str, str]:
    """Drop mapping entries that reference unknown or self-referential titles."""
    known_titles = set(entities["title"].astype(str))
    valid: dict[str, str] = {}
    for alias, canonical in alias_to_canonical.items():
        if alias == canonical:
            logger.warning("resolve_entity_aliases: skipping self-alias '%s'", alias)
            continue
        if canonical not in known_titles:
            logger.warning(
                "resolve_entity_aliases: canonical title '%s' not found in "
                "entities; skipping alias '%s'",
                canonical,
                alias,
            )
            continue
        if alias not in known_titles:
            logger.warning(
                "resolve_entity_aliases: alias title '%s' not found in "
                "entities; nothing to merge into '%s'",
                alias,
                canonical,
            )
            continue
        valid[alias] = canonical
    return valid


def _merge_entities(
    entities: pd.DataFrame,
    alias_to_canonical: dict[str, str],
    canonical_to_aliases: dict[str, list[str]],
) -> pd.DataFrame:
    """Group alias rows under their canonical row and aggregate fields."""
    original_columns = entities.columns.tolist()
    out = entities.copy()
    out["title"] = out["title"].astype(str)

    out["_is_alias"] = out["title"].isin(alias_to_canonical.keys())
    out = out.sort_values(by="_is_alias", kind="stable", ignore_index=True).drop(
        columns="_is_alias"
    )

    out["title"] = out["title"].map(lambda t: alias_to_canonical.get(t, t))

    agg: dict[str, Any] = {}
    if "id" in out.columns:
        agg["id"] = "first"
    if "human_readable_id" in out.columns:
        agg["human_readable_id"] = "first"
    if "type" in out.columns:
        agg["type"] = "first"
    if "text_unit_ids" in out.columns:
        agg["text_unit_ids"] = _union_series
    if "document_ids" in out.columns:
        agg["document_ids"] = _union_series
    if "frequency" in out.columns:
        agg["frequency"] = "sum"
    if "description" in out.columns:
        agg["description"] = _join_descriptions
    if "degree" in out.columns:
        agg["degree"] = "first"

    if not agg:
        return out[original_columns]

    aggregated = out.groupby("title", as_index=False, sort=False).agg(agg)

    if "description" in aggregated.columns:
        aggregated["description"] = aggregated.apply(
            lambda row: _append_aliases(
                row["description"], canonical_to_aliases.get(row["title"])
            ),
            axis=1,
        )

    return aggregated.loc[:, [c for c in original_columns if c in aggregated.columns]]


def _rewrite_relationships(
    relationships: pd.DataFrame, alias_to_canonical: dict[str, str]
) -> pd.DataFrame:
    """Rewrite source/target titles, drop self-loops, aggregate parallel edges."""
    if relationships.empty:
        return relationships

    original_columns = relationships.columns.tolist()
    out = relationships.copy()
    out["source"] = (
        out["source"].astype(str).map(lambda t: alias_to_canonical.get(t, t))
    )
    out["target"] = (
        out["target"].astype(str).map(lambda t: alias_to_canonical.get(t, t))
    )

    self_loops = out["source"] == out["target"]
    if self_loops.any():
        logger.info(
            "resolve_entity_aliases: dropping %d self-loop edges created by merge",
            int(self_loops.sum()),
        )
        out = out[~self_loops]

    if out.empty:
        return out.reset_index(drop=True)[original_columns]

    agg: dict[str, Any] = {}
    if "id" in out.columns:
        agg["id"] = "first"
    if "human_readable_id" in out.columns:
        agg["human_readable_id"] = "first"
    if "description" in out.columns:
        agg["description"] = _join_descriptions
    if "weight" in out.columns:
        agg["weight"] = "sum"
    if "text_unit_ids" in out.columns:
        agg["text_unit_ids"] = _union_series
    if "document_ids" in out.columns:
        agg["document_ids"] = _union_series
    if "combined_degree" in out.columns:
        agg["combined_degree"] = "sum"

    if not agg:
        return out.reset_index(drop=True)[original_columns]

    aggregated = out.groupby(["source", "target"], as_index=False, sort=False).agg(agg)
    return aggregated.loc[:, [c for c in original_columns if c in aggregated.columns]]


def _append_aliases(description: object, aliases: list[str] | None) -> str:
    """Append an 'Also known as: ...' line so aliases stay visible to the LLM and the embedder."""
    base = str(description or "").strip()
    if not aliases:
        return base
    also_known = "Also known as: " + ", ".join(aliases)
    return f"{base}\n\n{also_known}" if base else also_known


def _join_descriptions(values: pd.Series) -> str:
    """Concatenate non-empty descriptions with blank-line separators."""
    parts: list[str] = []
    seen: set[str] = set()
    for value in values.tolist():
        text = str(value or "").strip()
        if text and text not in seen:
            parts.append(text)
            seen.add(text)
    return "\n\n".join(parts)


def _union_series(values: pd.Series) -> list[str]:
    """Union list-valued cells while preserving first-seen order."""
    seen: dict[str, None] = {}
    for item in values.tolist():
        if item is None:
            continue
        if isinstance(item, list):
            iterable = item
        else:
            try:
                iterable = list(item)
            except TypeError:
                continue
        for v in iterable:
            if v is None:
                continue
            key = str(v)
            if key not in seen:
                seen[key] = None
    return list(seen.keys())
