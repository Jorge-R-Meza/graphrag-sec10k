# Copyright (C) 2026 Microsoft

"""Tests for scoped_facts phase A: document_ids provenance on entities/relationships.

Covers the merge-time derivation helper, the finalize extra_columns
passthrough, and document_ids preservation through alias resolution.
Flag-off paths (no derivation, no extra columns) are asserted unchanged.
"""

from typing import Any

import pandas as pd
from graphrag.data_model.schemas import (
    ENTITIES_FINAL_COLUMNS,
    RELATIONSHIPS_FINAL_COLUMNS,
)
from graphrag.index.operations.finalize_entities import finalize_entities
from graphrag.index.operations.finalize_relationships import finalize_relationships
from graphrag.index.operations.resolve_entity_aliases import resolve_entity_aliases
from graphrag.index.workflows.extract_graph import _attach_document_ids
from graphrag_storage.tables.table import Table

TU_TO_DOC = {"t1": "docA", "t2": "docA", "t3": "docB", "t4": "docB"}


class FakeRWTable(Table):
    """In-memory table: iterates seeded rows, collects written rows."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows
        self._index = 0
        self.written: list[dict[str, Any]] = []

    def __aiter__(self):
        """Return an async iterator over the seeded rows."""
        self._index = 0
        return self

    async def __anext__(self) -> dict[str, Any]:
        """Yield the next seeded row or stop."""
        if self._index >= len(self._rows):
            raise StopAsyncIteration
        row = dict(self._rows[self._index])
        self._index += 1
        return row

    async def length(self) -> int:
        """Return number of seeded rows."""
        return len(self._rows)

    async def has(self, row_id: str) -> bool:
        """Check if a seeded row with the given ID exists."""
        return any(r.get("id") == row_id for r in self._rows)

    async def write(self, row: dict[str, Any]) -> None:
        """Collect a written row."""
        self.written.append(row)

    async def close(self) -> None:
        """No-op."""


# -------------------------------------------------------------------
# _attach_document_ids (merge-time derivation)
# -------------------------------------------------------------------


class TestAttachDocumentIds:
    """Verify the deterministic text_unit -> document join."""

    def test_sorted_unique_documents(self):
        """Documents are deduplicated and sorted."""
        df = pd.DataFrame([
            {"title": "E1", "text_unit_ids": ["t3", "t1", "t4", "t1"]},
        ])
        result = _attach_document_ids(df, TU_TO_DOC, "entities")
        assert result.iloc[0]["document_ids"] == ["docA", "docB"]

    def test_single_document_entity(self):
        """An entity with text units in one doc gets exactly that doc."""
        df = pd.DataFrame([{"title": "E1", "text_unit_ids": ["t1", "t2"]}])
        result = _attach_document_ids(df, TU_TO_DOC, "entities")
        assert result.iloc[0]["document_ids"] == ["docA"]

    def test_unresolved_text_units_are_skipped_not_fatal(self):
        """Unknown text unit ids don't crash; known ones still resolve."""
        df = pd.DataFrame([
            {"title": "E1", "text_unit_ids": ["t1", "tx-unknown"]},
        ])
        result = _attach_document_ids(df, TU_TO_DOC, "entities")
        assert result.iloc[0]["document_ids"] == ["docA"]

    def test_empty_and_none_text_units(self):
        """Empty or missing text unit lists yield empty document lists."""
        df = pd.DataFrame([
            {"title": "E1", "text_unit_ids": []},
            {"title": "E2", "text_unit_ids": None},
        ])
        result = _attach_document_ids(df, TU_TO_DOC, "entities")
        assert result.iloc[0]["document_ids"] == []
        assert result.iloc[1]["document_ids"] == []

    def test_input_frame_not_mutated(self):
        """The input DataFrame gains no column."""
        df = pd.DataFrame([{"title": "E1", "text_unit_ids": ["t1"]}])
        _attach_document_ids(df, TU_TO_DOC, "entities")
        assert "document_ids" not in df.columns


# -------------------------------------------------------------------
# finalize extra_columns passthrough
# -------------------------------------------------------------------


class TestFinalizeExtraColumns:
    """Verify conditional persistence through the streaming finalize ops."""

    @staticmethod
    def _entity_row() -> dict[str, Any]:
        return {
            "title": "E1",
            "type": "CONCEPT",
            "description": "desc",
            "text_unit_ids": ["t1"],
            "frequency": 1,
            "document_ids": ["docA"],
        }

    async def test_entities_extra_column_persisted(self):
        """With extra_columns, document_ids appears after the final columns."""
        table = FakeRWTable([self._entity_row()])
        await finalize_entities(table, {"E1": 3}, extra_columns=["document_ids"])
        out = table.written[0]
        assert list(out.keys()) == [*ENTITIES_FINAL_COLUMNS, "document_ids"]
        assert out["document_ids"] == ["docA"]
        assert out["degree"] == 3

    async def test_entities_flag_off_unchanged(self):
        """Without extra_columns, output has exactly the final columns."""
        table = FakeRWTable([self._entity_row()])
        await finalize_entities(table, {"E1": 3})
        assert list(table.written[0].keys()) == ENTITIES_FINAL_COLUMNS

    async def test_relationships_extra_column_persisted(self):
        """Relationship rows carry document_ids when requested."""
        row = {
            "source": "E1",
            "target": "E2",
            "description": "d",
            "weight": 1.0,
            "text_unit_ids": ["t1"],
            "document_ids": ["docA"],
        }
        table = FakeRWTable([row])
        await finalize_relationships(
            table, {"E1": 1, "E2": 1}, extra_columns=["document_ids"]
        )
        out = table.written[0]
        assert list(out.keys()) == [*RELATIONSHIPS_FINAL_COLUMNS, "document_ids"]
        assert out["document_ids"] == ["docA"]

    async def test_relationships_flag_off_unchanged(self):
        """Without extra_columns, relationship output is unchanged."""
        row = {
            "source": "E1",
            "target": "E2",
            "description": "d",
            "weight": 1.0,
            "text_unit_ids": ["t1"],
            "document_ids": ["docA"],
        }
        table = FakeRWTable([row])
        await finalize_relationships(table, {"E1": 1, "E2": 1})
        assert list(table.written[0].keys()) == RELATIONSHIPS_FINAL_COLUMNS

    async def test_missing_extra_column_written_as_none(self):
        """Rows lacking the extra column (old index resume) get None, not a crash."""
        row = self._entity_row()
        del row["document_ids"]
        table = FakeRWTable([row])
        await finalize_entities(table, {}, extra_columns=["document_ids"])
        assert table.written[0]["document_ids"] is None


# -------------------------------------------------------------------
# resolve_entity_aliases preservation
# -------------------------------------------------------------------


class TestAliasResolutionPreservesDocumentIds:
    """Verify document_ids survives (and unions) through alias merging."""

    @staticmethod
    def _frames() -> tuple[pd.DataFrame, pd.DataFrame]:
        entities = pd.DataFrame([
            {
                "title": "CANON",
                "type": "CONCEPT",
                "description": "canonical",
                "text_unit_ids": ["t1"],
                "frequency": 1,
                "document_ids": ["docA"],
            },
            {
                "title": "ALIAS",
                "type": "CONCEPT",
                "description": "alias",
                "text_unit_ids": ["t3"],
                "frequency": 1,
                "document_ids": ["docB"],
            },
            {
                "title": "OTHER",
                "type": "CONCEPT",
                "description": "other",
                "text_unit_ids": ["t2"],
                "frequency": 1,
                "document_ids": ["docA"],
            },
        ])
        relationships = pd.DataFrame([
            {
                "source": "ALIAS",
                "target": "OTHER",
                "description": "d1",
                "weight": 1.0,
                "text_unit_ids": ["t3"],
                "document_ids": ["docB"],
            },
            {
                "source": "CANON",
                "target": "OTHER",
                "description": "d2",
                "weight": 1.0,
                "text_unit_ids": ["t1"],
                "document_ids": ["docA"],
            },
        ])
        return entities, relationships

    def test_entity_document_ids_unioned(self):
        """Alias merge unions the two entities' document lists."""
        entities, relationships = self._frames()
        merged_entities, _ = resolve_entity_aliases(
            entities, relationships, {"ALIAS": "CANON"}
        )
        canon = merged_entities[merged_entities["title"] == "CANON"].iloc[0]
        assert sorted(canon["document_ids"]) == ["docA", "docB"]

    def test_relationship_document_ids_unioned(self):
        """Parallel edges collapsed by the rewrite union their documents."""
        entities, relationships = self._frames()
        _, merged_relationships = resolve_entity_aliases(
            entities, relationships, {"ALIAS": "CANON"}
        )
        assert len(merged_relationships) == 1
        edge = merged_relationships.iloc[0]
        assert sorted(edge["document_ids"]) == ["docA", "docB"]

    def test_without_column_behavior_unchanged(self):
        """Frames without document_ids resolve exactly as before."""
        entities, relationships = self._frames()
        entities = entities.drop(columns=["document_ids"])
        relationships = relationships.drop(columns=["document_ids"])
        merged_entities, merged_relationships = resolve_entity_aliases(
            entities, relationships, {"ALIAS": "CANON"}
        )
        assert "document_ids" not in merged_entities.columns
        assert "document_ids" not in merged_relationships.columns
        assert len(merged_entities) == 2
