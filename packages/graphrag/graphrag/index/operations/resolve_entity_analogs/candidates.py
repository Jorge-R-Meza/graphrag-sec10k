# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Candidate generation and clustering for entity resolution (no LLM).

Two tiers feed adjudication:
- Tier 0 (deterministic): normalized-title-equal and acronym-with-sourced-
  expansion pairs are auto-merged without an LLM.
- Tier 1 (embedding blocking): top-k nearest neighbours by description
  embedding above a cosine threshold, filtered by type and document, are
  proposed to the adjudicator.
Confirmed pairs are turned into bounded, pairwise-coherent clusters.
"""

import logging
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_ACRONYM = re.compile(r"^[A-Z][A-Z0-9&./-]{1,7}$")


def normalize_title(title: str) -> str:
    """Casefold and strip non-alphanumerics for exact-match blocking."""
    return _NON_ALNUM.sub("", str(title).casefold())


def _docs(value: object) -> set[str]:
    if isinstance(value, (list, tuple, np.ndarray)):
        return {str(v) for v in value}
    return set()


def _is_cross_document(a_docs: set[str], b_docs: set[str]) -> bool:
    """Two entities are a cross-document pair when their doc sets are disjoint."""
    return bool(a_docs) and bool(b_docs) and a_docs.isdisjoint(b_docs)


@dataclass
class CandidateSet:
    """Output of candidate generation."""

    auto_merge_pairs: list[tuple[int, int]] = field(default_factory=list)
    adjudication_pairs: list[tuple[int, int, float]] = field(default_factory=list)
    census: dict[str, int] = field(default_factory=dict)


def deterministic_pairs(entities: pd.DataFrame) -> list[tuple[int, int]]:
    """Tier-0 auto-merge pairs: normalized-title-equal, same type.

    Acronym↔expansion is intentionally NOT auto-merged here — an acronym
    matching another title's initials is only a *candidate*; it is routed to
    adjudication with the rest to avoid a deterministic false merge.
    """
    pairs: list[tuple[int, int]] = []
    by_norm: dict[tuple[str, str], list[int]] = {}
    titles = entities["title"].tolist()
    types = (
        entities["type"].tolist()
        if "type" in entities.columns
        else [""] * len(entities)
    )
    for i, (title, etype) in enumerate(zip(titles, types, strict=True)):
        norm = normalize_title(title)
        if not norm:
            continue
        by_norm.setdefault((norm, str(etype)), []).append(i)
    for members in by_norm.values():
        first = members[0]
        pairs.extend((first, other) for other in members[1:])
    return pairs


def embedding_candidate_pairs(
    entities: pd.DataFrame,
    embeddings: np.ndarray,
    *,
    similarity_threshold: float,
    top_k: int,
    same_type_only: bool,
    cross_document_only: bool,
    exclude: set[tuple[int, int]] | None = None,
) -> list[tuple[int, int, float]]:
    """Tier-1 blocking: top-k neighbours above threshold, filtered.

    embeddings is an (n, d) matrix aligned row-for-row with ``entities``.
    Returns unique (i, j, cosine) with i < j, strongest first.
    """
    n = len(entities)
    if n < 2 or embeddings.shape[0] != n:
        return []
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = embeddings / norms
    types = entities["type"].tolist() if "type" in entities.columns else [""] * n
    docs = (
        [_docs(v) for v in entities["document_ids"]]
        if ("document_ids" in entities.columns)
        else [set()] * n
    )
    exclude = exclude or set()

    seen: set[tuple[int, int]] = set()
    out: list[tuple[int, int, float]] = []
    for i in range(n):
        sims = unit @ unit[i]
        sims[i] = -1.0
        # top-k candidate neighbours for row i
        k = min(top_k, n - 1)
        nbrs = np.argpartition(-sims, k - 1)[:k] if k > 0 else []
        for j in nbrs:
            j = int(j)
            sim = float(sims[j])
            if sim < similarity_threshold:
                continue
            lo, hi = (i, j) if i < j else (j, i)
            if (lo, hi) in seen or (lo, hi) in exclude:
                continue
            if same_type_only and str(types[lo]) != str(types[hi]):
                continue
            if cross_document_only and not _is_cross_document(docs[lo], docs[hi]):
                continue
            seen.add((lo, hi))
            out.append((lo, hi, sim))
    out.sort(key=lambda t: -t[2])
    return out


def generate_candidates(
    entities: pd.DataFrame,
    embeddings: np.ndarray,
    *,
    auto_merge_exact: bool,
    similarity_threshold: float,
    top_k: int,
    same_type_only: bool,
    cross_document_only: bool,
    max_adjudication_pairs: int,
) -> CandidateSet:
    """Run both tiers and cap the adjudication set."""
    auto = deterministic_pairs(entities) if auto_merge_exact else []
    pairs = embedding_candidate_pairs(
        entities,
        embeddings,
        similarity_threshold=similarity_threshold,
        top_k=top_k,
        same_type_only=same_type_only,
        cross_document_only=cross_document_only,
        exclude=set(auto),
    )
    dropped = 0
    if len(pairs) > max_adjudication_pairs:
        dropped = len(pairs) - max_adjudication_pairs
        pairs = pairs[:max_adjudication_pairs]
        logger.warning(
            "resolve_entity_analogs: capped adjudication at %d pairs; dropped %d "
            "lowest-similarity candidates (raise max_adjudication_pairs to include)",
            max_adjudication_pairs,
            dropped,
        )
    census = {
        "entities": len(entities),
        "auto_merge_pairs": len(auto),
        "adjudication_pairs": len(pairs),
        "dropped_over_cap": dropped,
    }
    logger.info("resolve_entity_analogs candidate census: %s", census)
    return CandidateSet(auto_merge_pairs=auto, adjudication_pairs=pairs, census=census)


def union_find_clusters(pairs: list[tuple[int, int]], n: int) -> list[list[int]]:
    """Group confirmed pairs into connected-component clusters."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [g for g in groups.values() if len(g) > 1]


def split_oversized_clusters(
    clusters: list[list[int]],
    confirmed: set[tuple[int, int]],
    max_size: int,
) -> list[list[int]]:
    """Keep clusters coherent and bounded.

    A transitive chain A~B~C can link A and C that were never judged the same.
    Any cluster larger than max_size is reduced to its largest fully-connected
    (every pair confirmed) subset, greedily, so only pairwise-confirmed
    entities merge.
    """
    out: list[list[int]] = []
    for cluster in clusters:
        if len(cluster) <= max_size and _is_clique(cluster, confirmed):
            out.append(cluster)
            continue
        # greedy: seed with the first node, add nodes confirmed against all
        # current members, until max_size
        remaining = sorted(cluster)
        while remaining:
            seed = remaining.pop(0)
            group = [seed]
            for node in list(remaining):
                if len(group) >= max_size:
                    break
                if all(_pair_in(node, m, confirmed) for m in group):
                    group.append(node)
            for node in group[1:]:
                remaining.remove(node)
            if len(group) > 1:
                out.append(group)
    return out


def _pair_in(a: int, b: int, confirmed: set[tuple[int, int]]) -> bool:
    return (min(a, b), max(a, b)) in confirmed


def _is_clique(cluster: list[int], confirmed: set[tuple[int, int]]) -> bool:
    return all(
        _pair_in(cluster[i], cluster[j], confirmed)
        for i in range(len(cluster))
        for j in range(i + 1, len(cluster))
    )


def pick_canonical(cluster: list[int], entities: pd.DataFrame) -> int:
    """Canonical = most document coverage, tie-break longest then smallest index."""
    titles = entities["title"].tolist()
    docs = (
        [_docs(v) for v in entities["document_ids"]]
        if "document_ids" in entities.columns
        else [set()] * len(entities)
    )

    def key(i: int) -> tuple[int, int, int]:
        return (len(docs[i]), len(str(titles[i])), -i)

    return max(cluster, key=key)
