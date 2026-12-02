# Copyright (C) 2026 Microsoft

"""Tests for Phase C candidate generation and clustering (deterministic core)."""

import numpy as np
import pandas as pd
from graphrag.index.operations.resolve_entity_analogs.candidates import (
    deterministic_pairs,
    embedding_candidate_pairs,
    pick_canonical,
    split_oversized_clusters,
    union_find_clusters,
)


def _entities(rows):
    # rows: (title, type, document_ids)
    return pd.DataFrame(
        [
            {"title": t, "type": ty, "document_ids": d, "text_unit_ids": []}
            for t, ty, d in rows
        ]
    )


class TestDeterministicPairs:
    def test_normalized_title_equal_same_type(self):
        e = _entities([("RFFE", "TERM", ["a"]), ("r.f.f.e.", "TERM", ["b"])])
        assert deterministic_pairs(e) == [(0, 1)]

    def test_different_type_not_merged(self):
        e = _entities([("X", "TERM", ["a"]), ("X", "PERSON", ["b"])])
        assert deterministic_pairs(e) == []


class TestEmbeddingBlocking:
    def test_cross_doc_same_type_above_threshold(self):
        e = _entities([
            ("WAFER SUPPLY", "TERM", ["aapl"]),
            ("WAFER SUPPLY AGREEMENT", "TERM", ["qcom"]),
            ("BANANA", "TERM", ["aapl"]),
        ])
        emb = np.array([[1.0, 0.0], [0.98, 0.199], [0.0, 1.0]], dtype=np.float32)
        pairs = embedding_candidate_pairs(
            e,
            emb,
            similarity_threshold=0.9,
            top_k=2,
            same_type_only=True,
            cross_document_only=True,
        )
        assert [(i, j) for i, j, _ in pairs] == [(0, 1)]

    def test_same_document_excluded_when_cross_only(self):
        e = _entities([("A", "T", ["aapl"]), ("B", "T", ["aapl"])])
        emb = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        pairs = embedding_candidate_pairs(
            e, emb, similarity_threshold=0.5, top_k=1,
            same_type_only=True, cross_document_only=True,
        )
        assert pairs == []

    def test_below_threshold_excluded(self):
        e = _entities([("A", "T", ["aapl"]), ("B", "T", ["qcom"])])
        emb = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        pairs = embedding_candidate_pairs(
            e, emb, similarity_threshold=0.5, top_k=1,
            same_type_only=True, cross_document_only=True,
        )
        assert pairs == []


class TestClustering:
    def test_union_find_connects_components(self):
        clusters = union_find_clusters([(0, 1), (1, 2), (4, 5)], 6)
        sets = sorted(sorted(c) for c in clusters)
        assert sets == [[0, 1, 2], [4, 5]]

    def test_split_oversized_keeps_cliques(self):
        # 0-1-2 fully connected, size cap 4 -> kept whole
        confirmed = {(0, 1), (1, 2), (0, 2)}
        out = split_oversized_clusters([[0, 1, 2]], confirmed, max_size=4)
        assert sorted(out[0]) == [0, 1, 2]

    def test_split_breaks_transitive_chain(self):
        # 0-1-2 chain (0,2 NOT confirmed) -> must not merge all three
        confirmed = {(0, 1), (1, 2)}
        out = split_oversized_clusters([[0, 1, 2]], confirmed, max_size=4)
        # no returned cluster may contain both 0 and 2 (never judged same)
        for c in out:
            assert not (0 in c and 2 in c)

    def test_split_enforces_max_size(self):
        # clique of 5 but cap 3 -> no cluster larger than 3
        members = [0, 1, 2, 3, 4]
        confirmed = {
            (i, j) for i in members for j in members if i < j
        }
        out = split_oversized_clusters([members], confirmed, max_size=3)
        assert all(len(c) <= 3 for c in out)


class TestPickCanonical:
    def test_prefers_most_document_coverage(self):
        e = _entities([
            ("SHORT", "T", ["aapl"]),
            ("BRIDGE", "T", ["aapl", "qcom"]),
        ])
        assert pick_canonical([0, 1], e) == 1

    def test_tie_breaks_longer_title(self):
        e = _entities([("AB", "T", ["aapl"]), ("ABCDE", "T", ["qcom"])])
        assert pick_canonical([0, 1], e) == 1
