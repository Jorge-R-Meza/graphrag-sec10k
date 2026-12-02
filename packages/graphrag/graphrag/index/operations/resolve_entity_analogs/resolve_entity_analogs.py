# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Orchestrate learned entity resolution: adjudicate candidates, merge clusters.

A confirmed cluster is merged through the scope-aware summarizer, so the
canonical node gets a general portrait plus scoped claims (one per document's
value) rather than a blended description. The merge is reversible: each merged
member's (title, documents) is recorded in ``attributes.merged_from``.
"""

import asyncio
import logging
import re
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from graphrag.index.operations.resolve_entity_aliases.resolve_entity_aliases import (
    _rewrite_relationships,
    _union_series,
)
from graphrag.index.operations.resolve_entity_analogs.candidates import (
    generate_candidates,
    pick_canonical,
    split_oversized_clusters,
    union_find_clusters,
)
from graphrag.index.operations.summarize_descriptions.scoped_summary_extractor import (
    ScopedClaim,
    ScopedFragment,
    ScopedSummarizeExtractor,
)

if TYPE_CHECKING:
    from graphrag_llm.completion import LLMCompletion
    from graphrag_llm.types import LLMCompletionResponse

logger = logging.getLogger(__name__)

_VERDICT = re.compile(r"\b(SAME|DIFFERENT|UNSURE)\b", re.IGNORECASE)


async def resolve_entity_analogs(
    entities: pd.DataFrame,
    relationships: pd.DataFrame,
    embeddings: np.ndarray,
    entity_doc_labels: list[str],
    *,
    completion_model: "LLMCompletion",
    adjudication_prompt: str,
    scoped_extractor: ScopedSummarizeExtractor,
    similarity_threshold: float,
    top_k_candidates: int,
    same_type_only: bool,
    cross_document_only: bool,
    auto_merge_exact: bool,
    max_adjudication_pairs: int,
    max_cluster_size: int,
    num_threads: int,
) -> tuple[pd.DataFrame, pd.DataFrame, list[tuple[str, ScopedClaim]], dict[str, Any]]:
    """Resolve analog entities.

    Returns (entities, relationships, (subject_title, claim) pairs, stats).
    """
    entities = entities.reset_index(drop=True)
    candidates = generate_candidates(
        entities,
        embeddings,
        auto_merge_exact=auto_merge_exact,
        similarity_threshold=similarity_threshold,
        top_k=top_k_candidates,
        same_type_only=same_type_only,
        cross_document_only=cross_document_only,
        max_adjudication_pairs=max_adjudication_pairs,
    )

    confirmed: set[tuple[int, int]] = {
        (min(a, b), max(a, b)) for a, b in candidates.auto_merge_pairs
    }

    # adjudicate the embedding candidates
    semaphore = asyncio.Semaphore(num_threads)
    titles = entities["title"].tolist()
    descs = (
        entities["description"].tolist()
        if "description" in entities.columns
        else [""] * len(entities)
    )

    async def judge(i: int, j: int, _sim: float) -> tuple[int, int, bool]:
        async with semaphore:
            verdict = await _adjudicate_pair(
                completion_model,
                adjudication_prompt,
                titles[i],
                str(descs[i] or ""),
                entity_doc_labels[i],
                titles[j],
                str(descs[j] or ""),
                entity_doc_labels[j],
            )
        return i, j, verdict

    results = await asyncio.gather(*[
        judge(i, j, sim) for i, j, sim in candidates.adjudication_pairs
    ])
    same_count = 0
    for i, j, is_same in results:
        if is_same:
            confirmed.add((min(i, j), max(i, j)))
            same_count += 1

    clusters = union_find_clusters(sorted(confirmed), len(entities))
    clusters = split_oversized_clusters(clusters, confirmed, max_cluster_size)

    stats = {
        **candidates.census,
        "adjudicated_same": same_count,
        "clusters": len(clusters),
        "entities_merged_away": sum(len(c) - 1 for c in clusters),
    }
    if not clusters:
        logger.info("resolve_entity_analogs: no clusters to merge; stats=%s", stats)
        return entities, relationships, [], stats

    # merge each cluster through the scope-aware summarizer
    alias_to_canonical: dict[str, str] = {}
    merged_rows: dict[int, dict[str, Any]] = {}
    all_claims: list[tuple[str, ScopedClaim]] = []

    async def merge_cluster(cluster: list[int]) -> None:
        canonical = pick_canonical(cluster, entities)
        canonical_title = str(titles[canonical])
        fragments = [
            ScopedFragment(
                text=str(descs[m] or ""),
                label=entity_doc_labels[m],
                text_unit_ids=_as_list(entities.loc[m, "text_unit_ids"]),
            )
            for m in cluster
            if str(descs[m] or "").strip()
        ]
        portrait = str(descs[canonical] or "")
        claims: list[ScopedClaim] = []
        if len(fragments) >= 2:
            result = await scoped_extractor(canonical_title, fragments)
            if result.description.strip():
                portrait = result.description
            claims = result.claims
        row = _merge_entity_row(entities, cluster, canonical, portrait)
        merged_rows[canonical] = row
        for m in cluster:
            if m != canonical:
                alias_to_canonical[str(titles[m])] = canonical_title
        all_claims.extend((canonical_title, c) for c in claims)

    await asyncio.gather(*[merge_cluster(c) for c in clusters])

    # rebuild the entities frame: drop merged-away members, replace canonicals
    merged_away = {m for c in clusters for m in c if m not in merged_rows}
    kept = [
        merged_rows.get(i, entities.loc[i].to_dict())
        for i in range(len(entities))
        if i not in merged_away
    ]
    new_entities = pd.DataFrame(kept, columns=entities.columns.tolist())
    new_relationships = _rewrite_relationships(relationships, alias_to_canonical)

    logger.info("resolve_entity_analogs complete: %s", stats)
    return new_entities, new_relationships, all_claims, stats


async def _adjudicate_pair(
    model: "LLMCompletion",
    prompt: str,
    a_title: str,
    a_desc: str,
    a_docs: str,
    b_title: str,
    b_desc: str,
    b_docs: str,
) -> bool:
    """Return True only on a confident SAME verdict; errors -> not same."""
    try:
        response: LLMCompletionResponse = await model.completion_async(
            messages=prompt.format(
                a_title=a_title,
                a_description=a_desc[:600],
                a_docs=a_docs,
                b_title=b_title,
                b_description=b_desc[:600],
                b_docs=b_docs,
            )
        )  # type: ignore
        content = (response.content or "").strip()
    except Exception:
        logger.exception("analog adjudication failed for %s / %s", a_title, b_title)
        return False
    match = _VERDICT.search(content)
    return bool(match) and match.group(1).upper() == "SAME"


def _as_list(value: object) -> list[str]:
    if isinstance(value, (list, tuple, np.ndarray)):
        return [str(v) for v in value]
    return []


def _merge_entity_row(
    entities: pd.DataFrame,
    cluster: list[int],
    canonical: int,
    portrait: str,
) -> dict[str, Any]:
    """Aggregate a cluster into the canonical row (portrait + provenance union)."""
    row: dict[str, Any] = {str(k): v for k, v in entities.loc[canonical].to_dict().items()}
    members = entities.loc[cluster]
    row["description"] = portrait
    if "text_unit_ids" in entities.columns:
        row["text_unit_ids"] = _union_series(members["text_unit_ids"])
    if "document_ids" in entities.columns:
        row["document_ids"] = _union_series(members["document_ids"])
    if "frequency" in entities.columns:
        row["frequency"] = int(members["frequency"].fillna(0).sum())
    merged_from = [
        {
            "title": str(entities.loc[m, "title"]),
            "documents": _as_list(entities.loc[m, "document_ids"])
            if "document_ids" in entities.columns
            else [],
        }
        for m in cluster
        if m != canonical
    ]
    attrs = row.get("attributes")
    attrs = dict(attrs) if isinstance(attrs, dict) else {}
    attrs["merged_from"] = merged_from
    row["attributes"] = attrs
    return row
