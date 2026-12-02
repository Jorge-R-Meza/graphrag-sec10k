# Copyright (C) 2026 Microsoft Corporation.
# Licensed under the MIT License

"""Gleaning in BOTH phases of two-phase extraction, conversational and stateless.

Drives ``extract_graph_two_phase`` with a scripted model: phase-1 prompts get
entity records, phase-2 prompts get relationship records, and every gleaning
continuation (chat continuation or stateless addendum) gets one new record so
the extra pass is observable in the call count.
"""

from unittest.mock import AsyncMock, Mock

import pandas as pd
import pytest
from graphrag.callbacks.noop_workflow_callbacks import NoopWorkflowCallbacks
from graphrag.config.enums import AsyncType
from graphrag.index.operations.extract_graph.strategies.stateless_gleaning import (
    format_found_so_far,
    found_so_far,
    predicate_label,
)
from graphrag.index.operations.extract_graph.strategies.two_phase import (
    _format_entity_reference,
    _select_entity_reference,
    extract_graph_two_phase,
)
from graphrag.index.utils.pickle_checkpoints import configure_checkpoints
from graphrag.prompts.index.extract_graph import (
    ENTITY_CONTINUE_PROMPT,
    RELATIONSHIP_CONTINUE_PROMPT,
    STATELESS_GLEANING_ADDENDUM,
)

ADDENDUM_MARK = STATELESS_GLEANING_ADDENDUM.splitlines()[
    3
]  # "-Previous extraction pass (INCOMPLETE)-"
# phase 1 finds both edge endpoints up front; the gleaning adds a third entity
ENT1 = '("entity"<|>APPLE<|>organization<|>a)\n##\n("entity"<|>SKYWORKS<|>organization<|>b)'
ENT2 = '("entity"<|>TSMC<|>organization<|>c)'
REL1 = '("relationship"<|>APPLE<|>SKYWORKS<|>[CUSTOMER_OF] apple buys<|>9)'
REL2 = '("relationship"<|>SKYWORKS<|>TSMC<|>[SUPPLIER_OF] tsmc fabs<|>8)'


class ScriptedModel:
    """Answers by what the prompt is: entity pass, relationship pass, or a gleaning."""

    def __init__(self) -> None:
        self.calls: list[list[dict]] = []
        self.completion_async = AsyncMock(side_effect=self._answer)

    async def _answer(self, messages, **_kw):
        self.calls.append(messages)
        base = messages[0][
            "content"
        ]  # the pass's prompt, in chat and fresh-call modes alike
        gleaning = len(messages) > 1 or ADDENDUM_MARK in base
        if base.startswith("REL"):
            return Mock(content=REL2 if gleaning else REL1)
        return Mock(content=ENT2 if gleaning else ENT1)


@pytest.fixture(autouse=True)
def _no_checkpoints(tmp_path):
    """Keep the per-chunk pickle checkpoints out of these runs — and restore the
    process-wide default afterwards so the checkpoint tests are unaffected."""
    configure_checkpoints(False, str(tmp_path))
    yield
    configure_checkpoints(True, None)


async def _run(model: ScriptedModel, **kw) -> tuple[pd.DataFrame, pd.DataFrame]:
    chunks = pd.DataFrame({"id": ["c1"], "text": ["Apple buys from Skyworks."]})
    return await extract_graph_two_phase(
        text_units=chunks,
        callbacks=NoopWorkflowCallbacks(),
        text_column="text",
        id_column="id",
        model=model,  # type: ignore[arg-type]
        entity_prompt="ENT {entity_types} {input_text}",
        relationship_prompt="REL {entity_list} {input_text}",
        entity_types=["organization"],
        num_threads=1,
        async_type=AsyncType.AsyncIO,
        relationship_passes=2,
        inline_endpoint_classification=False,
        phase1_entities_only=True,
        pass_entity_list=True,
        variant="v5",
        **kw,
    )


def _phase_calls(model: ScriptedModel) -> tuple[list[list[dict]], list[list[dict]]]:
    ent = [m for m in model.calls if m[0]["content"].startswith("ENT")]
    rel = [m for m in model.calls if m[0]["content"].startswith("REL")]
    return ent, rel


class TestTwoPhaseGleaning:
    async def test_no_gleaning_is_one_call_per_phase(self):
        model = ScriptedModel()
        entities, relationships = await _run(model, max_gleanings=0)
        ent, rel = _phase_calls(model)
        # phase 1 once; phase 2 pass 1 once; pass 2 skipped (entity list unchanged)
        assert len(ent) == 1
        assert len(rel) == 1
        assert set(entities["title"]) == {"APPLE", "SKYWORKS"}
        assert len(relationships) == 1

    async def test_conversational_gleaning_runs_in_both_phases(self):
        model = ScriptedModel()
        entities, relationships = await _run(
            model, max_gleanings=1, stateless_gleanings=False
        )
        ent, rel = _phase_calls(model)
        assert len(ent) == 2, "phase 1: initial + one gleaning continuation"
        assert len(rel) == 2, "phase 2: initial + one gleaning continuation"

        # the continuation turns carry the phase-specific prompts (the chat
        # builder appends the assistant reply after the call, so look at the
        # user turns rather than the last message)
        def user_turns(messages):
            return [m["content"] for m in messages if m["role"] == "user"]

        assert ENTITY_CONTINUE_PROMPT in user_turns(ent[1])
        assert RELATIONSHIP_CONTINUE_PROMPT in user_turns(rel[1])
        assert [m["role"] for m in rel[1][:3]] == ["user", "assistant", "user"]
        # both gleanings contributed records
        assert set(entities["title"]) == {"APPLE", "SKYWORKS", "TSMC"}
        assert len(relationships) == 2

    async def test_stateless_gleaning_runs_in_both_phases(self):
        model = ScriptedModel()
        entities, relationships = await _run(
            model, max_gleanings=1, stateless_gleanings=True
        )
        ent, rel = _phase_calls(model)
        assert len(ent) == 2
        assert len(rel) == 2
        # every gleaning is a FRESH single-message call carrying the found-so-far list
        for glean in (ent[1], rel[1]):
            assert len(glean) == 1
            assert ADDENDUM_MARK in glean[0]["content"]
        assert "Entities found so far:" in ent[1][0]["content"]
        # the relationship prompt uses predicate labels, so the list shows them
        assert "Relationships found so far (source -> target [" in rel[1][0]["content"]
        assert "- APPLE -> SKYWORKS [CUSTOMER_OF]" in rel[1][0]["content"]
        # the relationship gleaning still carries the known-entity list
        assert "- APPLE" in rel[1][0]["content"]
        assert set(entities["title"]) == {"APPLE", "SKYWORKS", "TSMC"}
        assert len(relationships) == 2

    async def test_more_gleanings_mean_more_relationship_passes(self):
        model = ScriptedModel()
        await _run(model, max_gleanings=2, stateless_gleanings=True)
        _, rel = _phase_calls(model)
        # initial + 2 gleanings (the second re-emits REL2, converges, but is still sent)
        assert len(rel) == 3


class TestFoundSoFarLabels:
    def test_label_is_read_with_or_without_the_opening_bracket(self):
        # the record parser strips the opening bracket from the description
        assert predicate_label("[CUSTOMER_OF] apple buys") == "CUSTOMER_OF"
        assert predicate_label("CUSTOMER_OF] apple buys") == "CUSTOMER_OF"
        assert predicate_label("Apple buys from Skyworks") is None
        assert predicate_label("Apple [CUSTOMER_OF] buys") is None

    def test_one_line_per_pair_with_every_label_sorted(self):
        results = (
            '("relationship"<|>QORVO<|>SKYWORKS<|>[PARTY_TO] merger agreement<|>9)\n##\n'
            '("relationship"<|>QORVO<|>SKYWORKS<|>[COMPETITOR_OF] rf rivals<|>7)\n##\n'
            '("relationship"<|>QORVO<|>SKYWORKS<|>[PARTY_TO] termination fee<|>8)\n##\n'
            '("relationship"<|>APPLE<|>SKYWORKS<|>[CUSTOMER_OF] apple buys<|>9)'
        )
        entities, pairs = found_so_far(results, ["organization"])
        assert entities == set()
        assert pairs == {
            ("QORVO", "SKYWORKS"): frozenset({"PARTY_TO", "COMPETITOR_OF"}),
            ("APPLE", "SKYWORKS"): frozenset({"CUSTOMER_OF"}),
        }
        text = format_found_so_far(entities, pairs)
        assert text.splitlines()[1:] == [
            "- APPLE -> SKYWORKS [CUSTOMER_OF]",
            "- QORVO -> SKYWORKS [COMPETITOR_OF, PARTY_TO]",
        ]
        assert "only for a relationship type that is not in its brackets" in text

    def test_unlabelled_prompt_keeps_the_endpoint_only_list(self):
        results = '("relationship"<|>APPLE<|>SKYWORKS<|>Apple buys from Skyworks<|>9)'
        entities, pairs = found_so_far(results, ["organization"])
        assert pairs == {("APPLE", "SKYWORKS"): frozenset()}
        assert format_found_so_far(entities, pairs) == (
            "Relationships found so far (source -> target):\n- APPLE -> SKYWORKS"
        )

    def test_new_label_on_a_found_pair_counts_as_progress(self):
        first = '("relationship"<|>QORVO<|>SKYWORKS<|>[PARTY_TO] merger agreement<|>9)'
        second = '("relationship"<|>QORVO<|>SKYWORKS<|>[COMPETITOR_OF] rf rivals<|>7)'
        _, before = found_so_far(first, ["organization"])
        _, after = found_so_far(first + "\n##\n" + second, ["organization"])
        assert before != after


class TestEntityReferenceFormatting:
    def test_title_typed_two_ways_renders_one_bullet(self):
        # entities merge on (title, type), so a type-unstable title arrives
        # here as two rows — the reference must not show it twice
        entities = pd.DataFrame({
            "title": ["APPLE", "APPLE", "FOUNDRY PARTNER"],
            "type": ["organization", "term", "organization"],
        })
        assert _format_entity_reference(entities) == "- APPLE\n- FOUNDRY PARTNER"

    def test_capped_selection_keeps_chunk_titles_and_fills_by_frequency(self):
        entities = pd.DataFrame({
            "title": ["FOUNDRY PARTNER", "MODEM CHIP", "RARE TERM", "COMMON TERM"],
            "type": ["organization", "product", "term", "term"],
            "frequency": [50, 2, 1, 40],
        })
        ref = _select_entity_reference(entities, "the Modem Chip is shipped", 3)
        # the chunk's own title (MODEM CHIP) is always kept; the fill takes the
        # highest-frequency titles document-wide; RARE TERM falls off
        assert ref == "- COMMON TERM\n- FOUNDRY PARTNER\n- MODEM CHIP"

    def test_capped_selection_matches_full_list_when_under_cap(self):
        entities = pd.DataFrame({
            "title": ["ALPHA CO", "BETA CO"],
            "type": ["term", "term"],
            "frequency": [1, 1],
        })
        assert _select_entity_reference(
            entities, "nothing relevant", 10
        ) == _format_entity_reference(entities)

    def test_cosine_fill_outranks_frequency_when_vectors_given(self):
        import numpy as np

        entities = pd.DataFrame({
            "title": ["MODEM CHIP", "RARE RELEVANT TERM", "COMMON TERM"],
            "type": ["product", "term", "term"],
            "frequency": [2, 1, 40],
        })
        # chunk aligned with the rare term, orthogonal to the common one
        title_vecs = {
            "MODEM CHIP": np.array([0.0, 1.0]),
            "RARE RELEVANT TERM": np.array([1.0, 0.0]),
            "COMMON TERM": np.array([0.0, 1.0]),
        }
        ref = _select_entity_reference(
            entities,
            "the Modem Chip is shipped",
            2,
            title_vecs=title_vecs,
            chunk_vec=np.array([1.0, 0.0]),
        )
        # frequency fill would pick COMMON TERM; cosine picks the relevant one
        assert ref == "- MODEM CHIP\n- RARE RELEVANT TERM"

    def test_cosine_fill_unscored_titles_rank_last(self):
        import numpy as np

        entities = pd.DataFrame({
            "title": ["ALPHA", "BETA"],
            "type": ["term", "term"],
            "frequency": [1, 99],
        })
        ref = _select_entity_reference(
            entities,
            "no verbatim matches in this text",
            1,
            title_vecs={"ALPHA": np.array([1.0, 0.0])},  # BETA has no vector
            chunk_vec=np.array([1.0, 0.0]),
        )
        assert ref == "- ALPHA"

    async def test_cosine_fill_wires_through_two_phase(self):
        async def stub_embed(texts: list[str]) -> list[list[float]]:  # noqa: RUF029 -- signature must match the async embed contract
            return [[1.0, 0.0] for _ in texts]

        model = ScriptedModel()
        _, relationships = await _run(
            model,
            max_gleanings=0,
            entity_list_max=1,
            embed_texts=stub_embed,
            embed_model_id="stub-embedder",
        )
        _, rel = _phase_calls(model)
        assert "- APPLE" in rel[0][0]["content"]
        assert len(relationships) == 1

    async def test_entity_list_max_flows_into_the_relationship_prompt(self):
        model = ScriptedModel()
        _, relationships = await _run(model, max_gleanings=0, entity_list_max=1)
        _, rel = _phase_calls(model)
        # both endpoints occur verbatim in the chunk text, so the per-chunk
        # selection keeps them even though the fill budget is exhausted
        assert "- APPLE" in rel[0][0]["content"]
        assert "- SKYWORKS" in rel[0][0]["content"]
        assert len(relationships) == 1
