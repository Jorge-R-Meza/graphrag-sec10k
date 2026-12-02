# Copyright (C) 2026 Microsoft Corporation.
# Licensed under the MIT License

"""Tests for GraphExtractor LLM-output parsing.

Validates _process_result resilience against the two recurring
LLM formatting bugs: mirrored `<placeholder>` brackets around
field values, and dropped `>` on the `<|>` tuple delimiter.
"""

from unittest.mock import AsyncMock, Mock

from graphrag.index.operations.extract_graph.graph_extractor import (
    RECORD_DELIMITER,
    TUPLE_DELIMITER,
    GraphExtractor,
)


def _parse(result: str):
    extractor = GraphExtractor(model=Mock(), prompt="", max_gleanings=0)
    return extractor._process_result(  # noqa: SLF001
        result=result,
        source_id="tu1",
        tuple_delimiter=TUPLE_DELIMITER,
        record_delimiter=RECORD_DELIMITER,
    )


class TestProcessResult:
    """Tests for GraphExtractor._process_result LLM output parsing."""

    def test_well_formed_entity(self):
        """Baseline: a perfectly formatted entity parses correctly."""
        entities, _ = _parse(
            '("entity"<|>NPL<|>FINANCIAL METRIC<|>Non-performing loans)'
        )
        assert len(entities) == 1
        assert entities.iloc[0]["title"] == "NPL"
        assert entities.iloc[0]["type"] == "FINANCIAL METRIC"
        assert entities.iloc[0]["description"] == "Non-performing loans"

    def test_placeholder_brackets_stripped(self):
        """LLM mirrored the prompt placeholder syntax around field values."""
        entities, _ = _parse(
            '("entity"<|><NPL><|><FINANCIAL METRIC><|><Non-performing loans>)'
        )
        assert entities.iloc[0]["title"] == "NPL"
        assert entities.iloc[0]["type"] == "FINANCIAL METRIC"
        assert entities.iloc[0]["description"] == "Non-performing loans"

    def test_malformed_tuple_delimiter_recovered(self):
        """LLM dropped the trailing `>` of `<|>` between name and type.

        Regression: pre-fix this produced an entity title of
        `NPL><|FINANCIAL METRIC` (the type leaked into the name field
        because the `<|` was never recognized as a delimiter).
        """
        entities, _ = _parse(
            '("entity"<|><NPL><|FINANCIAL METRIC<|>Non-performing loans)'
        )
        assert len(entities) == 1
        assert entities.iloc[0]["title"] == "NPL"
        assert entities.iloc[0]["type"] == "FINANCIAL METRIC"
        assert entities.iloc[0]["description"] == "Non-performing loans"

    def test_malformed_delimiter_in_relationship(self):
        """The same recovery applies to relationship records."""
        _, relationships = _parse('("relationship"<|><A><|B<|>related<|>5)')
        assert len(relationships) == 1
        assert relationships.iloc[0]["source"] == "A"
        assert relationships.iloc[0]["target"] == "B"
        assert relationships.iloc[0]["weight"] == 5.0

    def test_complete_marker_not_normalized(self):
        """`<|COMPLETE|>` must survive the malformed-delimiter recovery."""
        result = '("entity"<|>NPL<|>FINANCIAL METRIC<|>desc)\n##\n<|COMPLETE|>'
        entities, _ = _parse(result)
        assert len(entities) == 1
        assert entities.iloc[0]["title"] == "NPL"

    def test_multiple_records_split_on_record_delimiter(self):
        """Multiple records separated by `##` all parse independently."""
        result = (
            '("entity"<|>A<|>TYPE<|>desc-a)\n'
            "##\n"
            '("entity"<|>B<|>TYPE<|>desc-b)\n'
            "##\n"
            '("relationship"<|>A<|>B<|>connects<|>7)'
        )
        entities, relationships = _parse(result)
        assert len(entities) == 2
        assert set(entities["title"]) == {"A", "B"}
        assert len(relationships) == 1
        assert relationships.iloc[0]["weight"] == 7.0


def _parse_with_vocab(result: str):
    extractor = GraphExtractor(model=Mock(), prompt="", max_gleanings=0)
    return extractor._process_result(  # noqa: SLF001
        result=result,
        source_id="tu1",
        tuple_delimiter=TUPLE_DELIMITER,
        record_delimiter=RECORD_DELIMITER,
        entity_types=["organization", "geo", "event", "technology", "regulation"],
    )


class TestReverseParsing:
    """Reverse parsing: reconstruct records by anchoring on the known type
    vocabulary instead of trusting the delimiters the model emitted."""

    def test_type_canonicalized_against_vocab(self):
        """Delimiter debris around a known type resolves to the canonical type."""
        entities, _ = _parse_with_vocab('("entity"<|>ACME<|><ORGANIZATION<|>desc)')
        assert entities.iloc[0]["type"] == "ORGANIZATION"

    def test_merged_type_and_description_salvaged(self):
        """A bare `|` merged type and description; both are recovered."""
        entities, _ = _parse_with_vocab(
            '("entity"<|>AI DEMAND<|>TECHNOLOGY|Technology driving change)'
        )
        assert len(entities) == 1
        assert entities.iloc[0]["type"] == "TECHNOLOGY"
        assert entities.iloc[0]["description"] == "Technology driving change"

    def test_template_placeholder_field_realigned(self):
        """A literal `NAME` field copied from the format spec is dropped so the
        real fields shift back into their slots."""
        entities, _ = _parse_with_vocab(
            '("entity"<|NAME<|>TAX AUDITS<|>event<|Issues arising from audits)'
        )
        assert len(entities) == 1
        assert entities.iloc[0]["title"] == "TAX AUDITS"
        assert entities.iloc[0]["type"] == "EVENT"
        assert entities.iloc[0]["description"] == "Issues arising from audits"

    def test_pure_template_record_dropped(self):
        """A record that is nothing but the copied format spec is discarded."""
        entities, _ = _parse_with_vocab('("entity"<|>NAME<|>TYPE<|>DESCRIPTION)')
        assert len(entities) == 0

    def test_swapped_name_and_type_restored(self):
        """Name and type emitted in reverse order are swapped back."""
        entities, _ = _parse_with_vocab(
            '("entity"<|>REGULATION<|>PILLAR TWO<|>Global minimum tax framework)'
        )
        assert len(entities) == 1
        assert entities.iloc[0]["title"] == "PILLAR TWO"
        assert entities.iloc[0]["type"] == "REGULATION"

    def test_glued_records_resplit(self):
        """Records glued by a missing `##` are re-split on the record opener."""
        entities, _ = _parse_with_vocab(
            '("entity"<|>SINGAPORE<|>GEO<|>Country)'
            '<|COMPLETE|>("ENTITY"<|>PILLAR TWO<|>regulation<|>Tax framework)'
        )
        assert len(entities) == 2
        assert set(entities["title"]) == {"SINGAPORE", "PILLAR TWO"}
        assert set(entities["type"]) == {"GEO", "REGULATION"}

    def test_pipe_quoted_format_recovered(self):
        """A response that abandons `<|>` for `"|"`-separated quoted fields."""
        entities, _ = _parse_with_vocab(
            '("entity"|"THE COMPANY"|"organization"|"the filer")'
        )
        assert len(entities) == 1
        assert entities.iloc[0]["title"] == "THE COMPANY"
        assert entities.iloc[0]["type"] == "ORGANIZATION"

    def test_unknown_clean_type_preserved(self):
        """A clean type outside the vocabulary is kept — it is not exhaustive."""
        entities, _ = _parse_with_vocab('("entity"<|>EURO<|>currency<|>desc)')
        assert entities.iloc[0]["type"] == "CURRENCY"

    def test_lone_type_coincidence_not_filtered(self):
        """A single field that merely equals a placeholder word is untouched."""
        entities, _ = _parse_with_vocab('("entity"<|>A<|>TYPE<|>desc-a)')
        assert len(entities) == 1
        assert entities.iloc[0]["title"] == "A"
        assert entities.iloc[0]["type"] == "TYPE"


class TestStatelessGleaning:
    """Tests for the stateless-gleaning mode (fresh call per gleaning pass)."""

    @staticmethod
    def _model(responses: list[str]) -> Mock:
        model = Mock()
        model.completion_async = AsyncMock(
            side_effect=[Mock(content=r) for r in responses]
        )
        return model

    @staticmethod
    def _sent_prompt(model: Mock, call_index: int) -> str:
        messages = model.completion_async.call_args_list[call_index].kwargs["messages"]
        assert len(messages) == 1, "gleaning call must be a fresh single message"
        return messages[0]["content"]

    async def test_gleaning_is_fresh_call_with_found_list(self):
        """Pass 2 re-sends the base prompt plus the found-so-far lists."""
        model = self._model([
            '("entity"<|>APPLE<|>ORGANIZATION<|>customer)\n##\n'
            '("relationship"<|>APPLE<|>SKYWORKS<|>customer of<|>9)',
            '("entity"<|>SKYWORKS<|>ORGANIZATION<|>filer)',
        ])
        extractor = GraphExtractor(
            model=model,
            prompt="BASE {input_text}",
            max_gleanings=1,
            stateless_gleanings=True,
        )
        entities, relationships = await extractor(
            "some text", entity_types=["organization"], source_id="tu1"
        )
        assert model.completion_async.await_count == 2
        second = self._sent_prompt(model, 1)
        assert second.startswith("BASE some text")
        assert "Entities found so far:" in second
        assert "- APPLE" in second
        assert "- APPLE -> SKYWORKS" in second
        # records from BOTH passes survive parsing
        assert set(entities["title"]) == {"APPLE", "SKYWORKS"}
        assert len(relationships) == 1

    async def test_converged_pass_stops_early(self):
        """A pass that re-emits only known records ends the gleaning loop."""
        first = '("entity"<|>APPLE<|>ORGANIZATION<|>customer)'
        model = self._model([first, first, first, first])
        extractor = GraphExtractor(
            model=model,
            prompt="{input_text}",
            max_gleanings=3,
            stateless_gleanings=True,
        )
        await extractor("text", entity_types=["organization"], source_id="tu1")
        # initial call + one gleaning that added nothing -> stop
        assert model.completion_async.await_count == 2

    async def test_empty_first_pass_skips_gleaning(self):
        """No parseable records after call 1 -> no gleaning call is made."""
        model = self._model(["<|COMPLETE|>"])
        extractor = GraphExtractor(
            model=model,
            prompt="{input_text}",
            max_gleanings=2,
            stateless_gleanings=True,
        )
        await extractor("text", entity_types=["organization"], source_id="tu1")
        assert model.completion_async.await_count == 1

    async def test_each_pass_grows_the_found_list(self):
        """Pass 3's prompt lists what passes 1 AND 2 found."""
        model = self._model([
            '("entity"<|>A<|>ORGANIZATION<|>a)',
            '("entity"<|>B<|>ORGANIZATION<|>b)',
            '("entity"<|>C<|>ORGANIZATION<|>c)',
        ])
        extractor = GraphExtractor(
            model=model,
            prompt="{input_text}",
            max_gleanings=2,
            stateless_gleanings=True,
        )
        entities, _ = await extractor(
            "text", entity_types=["organization"], source_id="tu1"
        )
        assert model.completion_async.await_count == 3
        third = self._sent_prompt(model, 2)
        assert "- A" in third
        assert "- B" in third
        assert set(entities["title"]) == {"A", "B", "C"}

    async def test_default_mode_still_conversational(self):
        """Without the flag, gleaning continues the chat as before."""
        model = self._model([
            '("entity"<|>A<|>ORGANIZATION<|>a)',
            '("entity"<|>B<|>ORGANIZATION<|>b)',
        ])
        extractor = GraphExtractor(model=model, prompt="{input_text}", max_gleanings=1)
        await extractor("text", entity_types=["organization"], source_id="tu1")
        assert model.completion_async.await_count == 2
        # NOTE: the builder mutates its list after the call, so the recorded
        # args show the post-call state; the chat-history prefix is what
        # distinguishes conversational mode from stateless single-message calls.
        messages = model.completion_async.call_args_list[1].kwargs["messages"]
        assert [m["role"] for m in messages[:3]] == ["user", "assistant", "user"]
