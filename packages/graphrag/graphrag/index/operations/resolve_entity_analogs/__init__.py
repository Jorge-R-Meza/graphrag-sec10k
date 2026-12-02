# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Learned cross-document entity resolution (Phase C).

Bridges differently-named analogs (e.g. corporate "liquidity" and U.S.
government "reserves and liquidity") into one identity hub whose scoped
claims keep the per-document values distinct. Fixes cross-document
retrieval (a resolved node's text units span both docs) and reasoning
(scoped claims) with one merge.
"""

from graphrag.index.operations.resolve_entity_analogs.candidates import (
    CandidateSet,
    embedding_candidate_pairs,
    generate_candidates,
    pick_canonical,
    union_find_clusters,
)
from graphrag.index.operations.resolve_entity_analogs.resolve_entity_analogs import (
    resolve_entity_analogs,
)

__all__ = [
    "CandidateSet",
    "embedding_candidate_pairs",
    "generate_candidates",
    "pick_canonical",
    "resolve_entity_analogs",
    "union_find_clusters",
]
