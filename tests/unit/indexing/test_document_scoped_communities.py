# Copyright (C) 2026 Microsoft

"""Tests for document-scoped community detection.

These tests cover the node_groups partitioning in cluster_graph, the
dominant-document derivation, and the document_ids column emitted by
create_communities when a text_unit -> document mapping is supplied.
The default (no node_groups / no mapping) paths are pinned by the
existing test_cluster_graph.py and test_create_communities.py suites.
"""

from typing import Any

import pandas as pd
from graphrag.data_model.schemas import COMMUNITIES_FINAL_COLUMNS, DOCUMENT_IDS
from graphrag.index.operations.cluster_graph import (
    Communities,
    cluster_graph,
)
from graphrag.index.workflows.create_communities import (
    _dominant_document_groups,
    create_communities,
)
from graphrag_storage.tables.csv_table import CSVTable
from graphrag_storage.tables.table import Table


class FakeTable(CSVTable):
    """In-memory table that collects written rows for test assertions."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    async def write(self, row: dict[str, Any]) -> None:
        """Append a row to the in-memory store."""
        self.rows.append(row)


class FakeEntitiesTable(Table):
    """In-memory read-only table that supports async iteration."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows
        self._index = 0

    def __aiter__(self):
        """Return an async iterator over the rows."""
        self._index = 0
        return self

    async def __anext__(self) -> dict[str, Any]:
        """Yield the next row or stop."""
        if self._index >= len(self._rows):
            raise StopAsyncIteration
        row = self._rows[self._index]
        self._index += 1
        return row

    async def length(self) -> int:
        """Return number of rows."""
        return len(self._rows)

    async def has(self, row_id: str) -> bool:
        """Check if a row with the given ID exists."""
        return any(r.get("id") == row_id for r in self._rows)

    async def write(self, row: dict[str, Any]) -> None:
        """Not supported for read-only table."""
        raise NotImplementedError

    async def close(self) -> None:
        """No-op."""


def _make_edges(
    rows: list[tuple[str, str, float]],
) -> pd.DataFrame:
    """Build a minimal relationships DataFrame from (source, target, weight)."""
    return pd.DataFrame([{"source": s, "target": t, "weight": w} for s, t, w in rows])


def _bridged_two_triangles() -> pd.DataFrame:
    """Two triangles {A,B,C} and {D,E,F} connected by a C-D bridge edge."""
    return _make_edges([
        ("A", "B", 1.0),
        ("A", "C", 1.0),
        ("B", "C", 1.0),
        ("C", "D", 5.0),
        ("D", "E", 1.0),
        ("D", "F", 1.0),
        ("E", "F", 1.0),
    ])


TWO_DOC_GROUPS = {
    "A": "docA",
    "B": "docA",
    "C": "docA",
    "D": "docB",
    "E": "docB",
    "F": "docB",
}


def _cid_to_nodes(clusters: Communities) -> dict[int, set[str]]:
    """Map community id to its node set (ids are unique across levels)."""
    return {cid: set(nodes) for _, cid, _, nodes in clusters}


# -------------------------------------------------------------------
# cluster_graph with node_groups
# -------------------------------------------------------------------


class TestGroupedClustering:
    """Verify per-group Leiden partitioning in cluster_graph."""

    def test_communities_never_mix_groups(self):
        """Every community's nodes must come from exactly one group."""
        clusters = cluster_graph(
            _bridged_two_triangles(),
            max_cluster_size=10,
            use_lcc=False,
            seed=42,
            node_groups=TWO_DOC_GROUPS,
        )
        assert len(clusters) > 0
        for _, _, _, nodes in clusters:
            groups = {TWO_DOC_GROUPS[n] for n in nodes}
            assert len(groups) == 1, f"Community mixes groups: {nodes}"

    def test_bridged_triangles_split_into_two_communities(self):
        """The strong C-D bridge must not weld the triangles together."""
        clusters = cluster_graph(
            _bridged_two_triangles(),
            max_cluster_size=10,
            use_lcc=False,
            seed=42,
            node_groups=TWO_DOC_GROUPS,
        )
        node_sets = [set(nodes) for _, _, _, nodes in clusters]
        assert {"A", "B", "C"} in node_sets
        assert {"D", "E", "F"} in node_sets

    def test_without_groups_bridge_can_connect(self):
        """Sanity check: ungrouped clustering sees one connected graph
        (LCC keeps everything), unlike the grouped run."""
        clusters = cluster_graph(
            _bridged_two_triangles(),
            max_cluster_size=10,
            use_lcc=True,
            seed=42,
        )
        all_nodes = {n for _, _, _, nodes in clusters for n in nodes}
        assert all_nodes == {"A", "B", "C", "D", "E", "F"}

    def test_community_ids_unique_across_groups(self):
        """Community ids from different groups must never collide."""
        clusters = cluster_graph(
            _bridged_two_triangles(),
            max_cluster_size=10,
            use_lcc=False,
            seed=42,
            node_groups=TWO_DOC_GROUPS,
        )
        cid_groups: dict[int, str] = {}
        for _, cid, _, nodes in clusters:
            group = TWO_DOC_GROUPS[nodes[0]]
            assert cid_groups.get(cid, group) == group, (
                f"Community id {cid} appears in two groups"
            )
            cid_groups[cid] = group

    def test_hierarchy_stays_within_group(self):
        """A group with a deep hierarchy (the real fixture graph) must keep
        parent/child communities in the same group, and must reproduce the
        ungrouped clustering exactly when it is the whole group."""
        fixture = pd.read_parquet("tests/verbs/data/relationships.parquet")
        triangle = _make_edges([
            ("X!", "Y!", 1.0),
            ("X!", "Z!", 1.0),
            ("Y!", "Z!", 1.0),
        ])
        edges = pd.concat(
            [fixture[["source", "target", "weight"]], triangle], ignore_index=True
        )
        fixture_nodes = set(fixture["source"]) | set(fixture["target"])
        groups = dict.fromkeys(fixture_nodes, "docA") | {
            "X!": "docB",
            "Y!": "docB",
            "Z!": "docB",
        }
        clusters = cluster_graph(
            edges,
            max_cluster_size=10,
            use_lcc=True,
            seed=0xDEADBEEF,
            node_groups=groups,
        )

        assert any(level > 0 for level, _, _, _ in clusters), (
            "expected a multi-level hierarchy from the fixture graph"
        )
        cid_to_nodes = _cid_to_nodes(clusters)
        for _, _cid, parent, nodes in clusters:
            group = {groups[n] for n in nodes}
            assert len(group) == 1
            if parent != -1:
                parent_group = {groups[n] for n in cid_to_nodes[parent]}
                assert parent_group == group

        # docA sorts first (offset 0), so its clusters must be identical to
        # an ungrouped run over the fixture graph alone.
        ungrouped = cluster_graph(
            fixture, max_cluster_size=10, use_lcc=True, seed=0xDEADBEEF
        )
        doca_clusters = [c for c in clusters if {groups[n] for n in c[3]} == {"docA"}]
        assert sorted(doca_clusters) == sorted(ungrouped)

    def test_deterministic_same_seed(self):
        """Identical seed should yield identical grouped output."""
        edges = _bridged_two_triangles()
        c1 = cluster_graph(
            edges,
            max_cluster_size=10,
            use_lcc=False,
            seed=123,
            node_groups=TWO_DOC_GROUPS,
        )
        c2 = cluster_graph(
            edges,
            max_cluster_size=10,
            use_lcc=False,
            seed=123,
            node_groups=TWO_DOC_GROUPS,
        )
        assert c1 == c2

    def test_none_groups_matches_default_path(self):
        """node_groups=None must be byte-identical to omitting the param."""
        edges = _bridged_two_triangles()
        default = cluster_graph(edges, max_cluster_size=10, use_lcc=True, seed=42)
        explicit_none = cluster_graph(
            edges, max_cluster_size=10, use_lcc=True, seed=42, node_groups=None
        )
        assert default == explicit_none

    def test_ungrouped_nodes_are_excluded(self):
        """Edges touching a node without a group must be dropped."""
        edges = _make_edges([("A", "B", 1.0), ("A", "C", 1.0), ("B", "C", 1.0)])
        clusters = cluster_graph(
            edges,
            max_cluster_size=10,
            use_lcc=False,
            seed=42,
            node_groups={"A": "docA", "B": "docA"},
        )
        node_sets = [set(nodes) for _, _, _, nodes in clusters]
        assert node_sets == [{"A", "B"}]

    def test_empty_groups_produce_no_communities(self):
        """An empty node_groups mapping excludes every edge."""
        clusters = cluster_graph(
            _bridged_two_triangles(),
            max_cluster_size=10,
            use_lcc=False,
            seed=42,
            node_groups={},
        )
        assert clusters == []

    def test_does_not_mutate_input(self):
        """Grouped clustering should not modify the input DataFrame."""
        edges = _bridged_two_triangles()
        original = edges.copy()
        cluster_graph(
            edges,
            max_cluster_size=10,
            use_lcc=False,
            seed=42,
            node_groups=TWO_DOC_GROUPS,
        )
        pd.testing.assert_frame_equal(edges, original)


# -------------------------------------------------------------------
# Dominant-document derivation
# -------------------------------------------------------------------


class TestDominantDocumentGroups:
    """Verify entity -> dominant source document assignment."""

    def test_majority_wins(self):
        """The document backing most text units is assigned."""
        groups = _dominant_document_groups(
            {"E1": ["t1", "t2", "t3"]},
            {"t1": "docA", "t2": "docB", "t3": "docB"},
        )
        assert groups == {"E1": "docB"}

    def test_tie_breaks_lexicographically(self):
        """A tie resolves to the lexicographically smallest document id."""
        groups = _dominant_document_groups(
            {"E1": ["t1", "t2"]},
            {"t1": "docB", "t2": "docA"},
        )
        assert groups == {"E1": "docA"}

    def test_unmapped_text_units_ignored(self):
        """Text units missing from the mapping don't count."""
        groups = _dominant_document_groups(
            {"E1": ["t1", "tx", "ty"]},
            {"t1": "docA"},
        )
        assert groups == {"E1": "docA"}

    def test_unresolvable_entity_omitted(self):
        """An entity with no resolvable document gets no group."""
        groups = _dominant_document_groups(
            {"E1": ["tx"], "E2": []},
            {"t1": "docA"},
        )
        assert groups == {}


# -------------------------------------------------------------------
# create_communities with document scoping
# -------------------------------------------------------------------


TEXT_UNIT_TO_DOCUMENT = {
    "t1": "docA",
    "t2": "docA",
    "t3": "docB",
    "t4": "docB",
}


def _entity_rows(
    rows: list[tuple[str, str, list[str]]],
) -> list[dict[str, Any]]:
    """Build entity rows from (id, title, text_unit_ids)."""
    return [
        {"id": eid, "title": title, "text_unit_ids": tuids}
        for eid, title, tuids in rows
    ]


def _bridged_relationships() -> pd.DataFrame:
    """Relationships for the bridged two-triangle graph."""
    return pd.DataFrame([
        {
            "id": rid,
            "source": src,
            "target": tgt,
            "weight": w,
            "text_unit_ids": tuids,
            "human_readable_id": i,
        }
        for i, (rid, src, tgt, w, tuids) in enumerate([
            ("r1", "A", "B", 1.0, ["t1"]),
            ("r2", "A", "C", 1.0, ["t1", "t2"]),
            ("r3", "B", "C", 1.0, ["t2"]),
            ("r_cross", "C", "D", 5.0, ["t2", "t3"]),
            ("r4", "D", "E", 1.0, ["t3"]),
            ("r5", "D", "F", 1.0, ["t3", "t4"]),
            ("r6", "E", "F", 1.0, ["t4"]),
        ])
    ])


async def _run_doc_scoped(
    entity_rows: list[dict[str, Any]],
    relationships: pd.DataFrame,
    text_unit_to_document: dict[str, str] | None,
) -> pd.DataFrame:
    """Run create_communities with fake tables and return written rows."""
    communities_table = FakeTable()
    entities_table = FakeEntitiesTable(entity_rows)
    await create_communities(
        communities_table,
        entities_table,
        relationships,
        max_cluster_size=10,
        use_lcc=False,
        seed=42,
        text_unit_to_document=text_unit_to_document,
    )
    return pd.DataFrame(communities_table.rows)


class TestCreateCommunitiesDocScoped:
    """Verify the document_ids column and doc-pure community membership."""

    @staticmethod
    def _default_entities() -> list[dict[str, Any]]:
        return _entity_rows([
            ("e1", "A", ["t1"]),
            ("e2", "B", ["t1", "t2"]),
            ("e3", "C", ["t2"]),
            ("e4", "D", ["t3"]),
            ("e5", "E", ["t3", "t4"]),
            ("e6", "F", ["t4"]),
        ])

    async def test_document_ids_column_appended(self):
        """Doc-scoped output adds document_ids after the standard columns."""
        result = await _run_doc_scoped(
            self._default_entities(), _bridged_relationships(), TEXT_UNIT_TO_DOCUMENT
        )
        assert list(result.columns) == [*COMMUNITIES_FINAL_COLUMNS, DOCUMENT_IDS]

    async def test_without_mapping_columns_unchanged(self):
        """No mapping -> exactly the standard columns (regression guard)."""
        result = await _run_doc_scoped(
            self._default_entities(), _bridged_relationships(), None
        )
        assert list(result.columns) == COMMUNITIES_FINAL_COLUMNS

    async def test_each_community_is_single_document(self):
        """Each community carries exactly one source document."""
        result = await _run_doc_scoped(
            self._default_entities(), _bridged_relationships(), TEXT_UNIT_TO_DOCUMENT
        )
        assert len(result) == 2
        by_doc = {tuple(row[DOCUMENT_IDS]): row for _, row in result.iterrows()}
        assert sorted(by_doc["docA",]["entity_ids"]) == ["e1", "e2", "e3"]
        assert sorted(by_doc["docB",]["entity_ids"]) == ["e4", "e5", "e6"]

    async def test_cross_document_relationship_excluded(self):
        """The bridge edge must not appear in any community."""
        result = await _run_doc_scoped(
            self._default_entities(), _bridged_relationships(), TEXT_UNIT_TO_DOCUMENT
        )
        all_rel_ids = [
            rid for _, row in result.iterrows() for rid in row["relationship_ids"]
        ]
        assert "r_cross" not in all_rel_ids

    async def test_bridge_entity_follows_dominant_document(self):
        """An entity whose text units are mostly in docB joins the docB
        community even if it names-matches docA relationships."""
        entities = _entity_rows([
            ("e1", "A", ["t1"]),
            ("e2", "B", ["t1", "t2"]),
            ("e3", "C", ["t2", "t3", "t4"]),  # dominant: docB (2 vs 1)
            ("e4", "D", ["t3"]),
            ("e5", "E", ["t3", "t4"]),
            ("e6", "F", ["t4"]),
        ])
        result = await _run_doc_scoped(
            entities, _bridged_relationships(), TEXT_UNIT_TO_DOCUMENT
        )
        docb_rows = [
            row for _, row in result.iterrows() if list(row[DOCUMENT_IDS]) == ["docB"]
        ]
        docb_entities = {eid for row in docb_rows for eid in row["entity_ids"]}
        assert "e3" in docb_entities
