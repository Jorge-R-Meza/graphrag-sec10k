# Copyright (C) 2026 Microsoft Corporation.
# Licensed under the MIT License

"""Tests for the v4_middle_path orphan-endpoint classifier.

The classifier promotes relationship endpoints that were never declared as
entities to first-class entities by asking the LLM to INFER a type from the
relationship snippets that reference them. v4 hardcoded the type to
TERMINOLOGY; v5 dropped these edges entirely; the middle path threads the
needle by letting the model classify each orphan.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pandas as pd
import pytest
from graphrag.index.operations.extract_graph.strategies.orphan_classify import (
    classify_orphan_endpoints,
    format_orphan_block,
)
from graphrag.index.operations.extract_graph.utils import (
    merge_relationships,
)


def _rel(
    source: str,
    target: str,
    description: str = "linked",
    source_id: str = "tu1",
    weight: float = 1.0,
) -> dict:
    return {
        "source": source,
        "target": target,
        "weight": weight,
        "description": description,
        "source_id": source_id,
    }


def _llm_response(text: str):
    """Build the minimal shape `_classify_orphan_endpoints` reads."""
    return SimpleNamespace(content=text)


class TestFormatOrphanBlock:
    """Tests for the prompt-block formatter."""

    def test_includes_name_and_snippets(self):
        block = format_orphan_block("FOO", ["snippet a", "snippet b"])
        assert block.startswith("FOO\n")
        assert "  - snippet a" in block
        assert "  - snippet b" in block

    def test_deduplicates_repeated_snippets(self):
        block = format_orphan_block("FOO", ["dup", "dup", "other"])
        assert block.count("  - dup") == 1
        assert "  - other" in block

    def test_truncates_at_max_snippets(self):
        block = format_orphan_block("FOO", [f"snip-{i}" for i in range(10)])
        # _MAX_SNIPPETS_PER_ORPHAN is 5
        kept = [line for line in block.splitlines() if line.startswith("  - ")]
        assert len(kept) == 5

    def test_empty_snippets_renders_placeholder(self):
        block = format_orphan_block("FOO", [])
        assert "(no description)" in block


class TestClassifyOrphanEndpoints:
    """Tests for the orphan-endpoint LLM classification helper."""

    @pytest.fixture
    def merged_one_orphan(self):
        relationships = pd.DataFrame([
            _rel("KNOWN", "ORPHAN", description="the orphan is a city"),
        ])
        return merge_relationships([relationships])

    async def test_empty_relationships_short_circuits(self):
        """No relationships → no LLM call, empty result."""
        model = AsyncMock()
        result = await classify_orphan_endpoints(
            relationships=pd.DataFrame(
                columns=["source", "target", "weight", "description", "source_id"]
            ),
            known_titles={"KNOWN"},
            entity_types=["geo"],
            model=model,
        )
        assert result.empty
        model.completion_async.assert_not_called()

    async def test_no_orphans_short_circuits(self, merged_one_orphan):
        """When every endpoint is already known, no LLM call is made."""
        model = AsyncMock()
        result = await classify_orphan_endpoints(
            relationships=merged_one_orphan,
            known_titles={"KNOWN", "ORPHAN"},
            entity_types=["geo"],
            model=model,
        )
        assert result.empty
        model.completion_async.assert_not_called()

    async def test_promotes_orphan_with_inferred_type(self, merged_one_orphan):
        """LLM returns a classified entity → promoted into the entity frame."""
        model = AsyncMock()
        model.completion_async.return_value = _llm_response(
            '("entity"<|>ORPHAN<|>GEO<|>City referenced in known→orphan edge)\n'
            "<|COMPLETE|>"
        )

        result = await classify_orphan_endpoints(
            relationships=merged_one_orphan,
            known_titles={"KNOWN"},
            entity_types=["organization", "geo"],
            model=model,
        )

        assert not result.empty
        assert "ORPHAN" in set(result["title"])
        promoted = result[result["title"] == "ORPHAN"].iloc[0]
        # type is INFERRED by the model, not the v4 hardcoded "TERMINOLOGY"
        assert promoted["type"] == "GEO"
        assert "city" in promoted["description"].lower()
        # source_id matches the chunk that produced the relationship
        assert "tu1" in set(result["source_id"])

    async def test_only_orphans_are_classified(self):
        """Known endpoints are not sent to the LLM, even when they appear on
        edges that also reference orphans."""
        relationships = pd.DataFrame([
            _rel("KNOWN", "ORPHAN_A", description="A is a place"),
            _rel("ORPHAN_B", "KNOWN", description="B is a person"),
        ])
        merged = merge_relationships([relationships])

        model = AsyncMock()
        model.completion_async.return_value = _llm_response(
            '("entity"<|>ORPHAN_A<|>GEO<|>A place)\n'
            "##\n"
            '("entity"<|>ORPHAN_B<|>PERSON<|>A person)\n'
            "<|COMPLETE|>"
        )

        result = await classify_orphan_endpoints(
            relationships=merged,
            known_titles={"KNOWN"},
            entity_types=["geo", "person"],
            model=model,
        )

        assert set(result["title"]) == {"ORPHAN_A", "ORPHAN_B"}
        # The prompt batch contains the orphans but not the known title
        sent_prompt = model.completion_async.call_args.kwargs["messages"][0]["content"]
        assert "ORPHAN_A" in sent_prompt
        assert "ORPHAN_B" in sent_prompt
        assert "KNOWN\n" not in sent_prompt  # not a block header

    async def test_batch_failure_falls_through(self, merged_one_orphan):
        """If the LLM call raises, the orphan stays unclassified — caller's
        downstream orphan filter will drop the edge. The classifier must NOT
        propagate the exception."""
        model = AsyncMock()
        model.completion_async.side_effect = RuntimeError("transient")

        result = await classify_orphan_endpoints(
            relationships=merged_one_orphan,
            known_titles={"KNOWN"},
            entity_types=["geo"],
            model=model,
        )

        assert result.empty

    async def test_unrecognized_classifications_ignored(self, merged_one_orphan):
        """LLM emitting an entity record for a name that wasn't in the batch is
        ignored — we only promote names we actually asked about."""
        model = AsyncMock()
        model.completion_async.return_value = _llm_response(
            '("entity"<|>SOMETHING_ELSE<|>GEO<|>hallucinated)\n<|COMPLETE|>'
        )

        result = await classify_orphan_endpoints(
            relationships=merged_one_orphan,
            known_titles={"KNOWN"},
            entity_types=["geo"],
            model=model,
        )

        assert result.empty
