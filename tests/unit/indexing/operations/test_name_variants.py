# Copyright (C) 2026 Microsoft Corporation.
# Licensed under the MIT License

"""Tests for name-variant folding (extract_graph.merge_name_variants).

Covers the name key, the choice of representative spelling, type
unification, the fold over raw per-chunk records, and the two-phase
extraction path end to end: with the flag on, two spellings of one name
reach the cross-chunk merge as a single entity carrying both chunks'
descriptions.
"""

from unittest.mock import Mock

import pandas as pd
import pytest
from graphrag.callbacks.noop_workflow_callbacks import NoopWorkflowCallbacks
from graphrag.config.enums import AsyncType
from graphrag.index.operations.extract_graph.extract_graph import extract_graph
from graphrag.index.operations.extract_graph.strategies.name_variants import (
    build_representatives,
    fold_name_variants,
    name_key,
    strip_legal_suffixes,
    unify_types,
)
from graphrag.index.utils.pickle_checkpoints import configure_checkpoints


def _entities(rows: list[tuple[str, str, str]], source_id: str = "c1") -> pd.DataFrame:
    return pd.DataFrame({
        "title": [r[0] for r in rows],
        "type": [r[1] for r in rows],
        "description": [r[2] for r in rows],
        "source_id": source_id,
    })


def _relationships(rows: list[tuple[str, str]], source_id: str = "c1") -> pd.DataFrame:
    return pd.DataFrame({
        "source": [r[0] for r in rows],
        "target": [r[1] for r in rows],
        "description": "linked",
        "source_id": source_id,
        "weight": 1.0,
    })


class TestNameKey:
    @pytest.mark.parametrize(
        ("a", "b"),
        [
            ("GLOBAL FOUNDRIES", "GLOBALFOUNDRIES"),
            ("GlobalFoundries Inc.", "GLOBALFOUNDRIES"),
            ("/QUALCOMM", "QUALCOMM INCORPORATED"),
            ("SAMSUNG ELECTRONICS CO., LTD.", "Samsung Electronics"),
            ("WI-FI 7", "WIFI 7"),
            ("STATS CHIPPAC PTE. LTD.", "STATS ChipPAC"),
        ],
    )
    def test_spelling_variants_share_a_key(self, a, b):
        assert name_key(a) == name_key(b)

    @pytest.mark.parametrize(
        ("a", "b"),
        [
            ("$1.5 BILLION", "$15 BILLION"),
            ("10%", "$10"),
            ("APPLE TV+", "APPLE TV"),
            ("CISCO", "CIS"),  # "CO" is only a suffix as a separate word
            ("COSTCO", "COST"),
            ("QORVO", "QUALCOMM"),
        ],
    )
    def test_different_names_keep_different_keys(self, a, b):
        assert name_key(a) != name_key(b)

    def test_a_bare_suffix_is_not_stripped_to_nothing(self):
        assert strip_legal_suffixes("COMPANY") == "COMPANY"
        assert name_key("COMPANY") == "COMPANY"


class TestRepresentative:
    def test_most_used_spelling_wins(self):
        mapping = build_representatives(
            [_entities([("GLOBAL FOUNDRIES", "ORG", "a")])],
            [
                _relationships([
                    ("GLOBALFOUNDRIES", "CIRRUS LOGIC"),
                    ("GLOBALFOUNDRIES", "QUALCOMM"),
                ])
            ],
        )
        assert mapping == {"GLOBAL FOUNDRIES": "GLOBALFOUNDRIES"}

    def test_ties_go_to_the_cleaner_spelling(self):
        mapping = build_representatives(
            [_entities([("/QUALCOMM", "ORG", "a"), ("QUALCOMM", "ORG", "b")])], []
        )
        assert mapping == {"/QUALCOMM": "QUALCOMM"}

    def test_stray_opening_punctuation_loses_even_when_more_frequent(self):
        mapping = build_representatives(
            [
                _entities([
                    ("(U.K. GDPR)", "REGULATION", "a"),
                    ("(U.K. GDPR)", "REGULATION", "b"),
                    ("U.K. GDPR", "REGULATION", "c"),
                    ("$1.5 BILLION", "FINANCIAL METRIC", "d"),
                ])
            ],
            [],
        )
        assert mapping == {"(U.K. GDPR)": "U.K. GDPR"}

    def test_preferred_name_wins_over_frequency(self):
        frames = [
            _entities([
                ("QUALCOMM INC", "ORG", "a"),
                ("QUALCOMM INC", "ORG", "b"),
                ("QUALCOMM", "ORG", "c"),
            ])
        ]
        assert build_representatives(frames, []) == {"QUALCOMM": "QUALCOMM INC"}
        assert build_representatives(frames, [], preferred={"QUALCOMM"}) == {
            "QUALCOMM INC": "QUALCOMM"
        }

    def test_short_keys_are_left_alone(self):
        assert (
            build_representatives(
                [_entities([("5G", "TECH", "a"), ("5-G", "TECH", "b")])], []
            )
            == {}
        )


class TestUnifyTypes:
    def test_placeholder_type_loses_to_a_real_one(self):
        frame = _entities([
            ("TSMC", "UNKNOWN", "a"),
            ("TSMC", "UNKNOWN", "b"),
            ("TSMC", "ORGANIZATION", "c"),
            ("APPLE", "ORGANIZATION", "d"),
        ])
        unified, mixed = unify_types(frame)
        assert set(unified.loc[unified["title"] == "TSMC", "type"]) == {"ORGANIZATION"}
        assert mixed == {"TSMC": ["UNKNOWN", "ORGANIZATION"]}
        # the input frame is not modified
        assert list(frame["type"])[:2] == ["UNKNOWN", "UNKNOWN"]

    def test_majority_type_wins_and_ties_go_to_first_seen(self):
        frame = _entities([
            ("WI-FI", "PRODUCT", "a"),
            ("WI-FI", "TECHNOLOGY", "b"),
            ("WI-FI", "TECHNOLOGY", "c"),
            ("RFFE", "PRODUCT", "d"),
            ("RFFE", "TECHNOLOGY", "e"),
        ])
        unified, _ = unify_types(frame)
        types = dict(zip(unified["title"], unified["type"], strict=True))
        assert types == {"WI-FI": "TECHNOLOGY", "RFFE": "PRODUCT"}


class TestFold:
    def test_variants_reach_the_merge_as_one_entity(self):
        chunk1 = _entities([("GLOBALFOUNDRIES", "ORGANIZATION", "a foundry")], "c1")
        chunk2 = _entities([("GLOBAL FOUNDRIES", "UNKNOWN", "wafer supplier")], "c2")
        rel1 = _relationships([("CIRRUS LOGIC", "GLOBALFOUNDRIES")], "c1")
        rel2 = _relationships(
            [("QUALCOMM", "GLOBAL FOUNDRIES"), ("GLOBAL FOUNDRIES", "GLOBALFOUNDRIES")],
            "c2",
        )
        entities, relationships, report = fold_name_variants(
            [chunk1, chunk2], [rel1, rel2]
        )
        merged = pd.concat(entities)
        assert set(merged["title"]) == {"GLOBALFOUNDRIES"}
        assert set(merged["type"]) == {"ORGANIZATION"}
        assert sorted(merged["source_id"]) == ["c1", "c2"]
        edges = pd.concat(relationships)
        assert set(zip(edges["source"], edges["target"], strict=True)) == {
            ("CIRRUS LOGIC", "GLOBALFOUNDRIES"),
            ("QUALCOMM", "GLOBALFOUNDRIES"),
        }
        assert report.groups == {"GLOBALFOUNDRIES": ["GLOBAL FOUNDRIES"]}
        assert report.self_loops_dropped == 1
        assert report.types_unified == {"GLOBALFOUNDRIES": ["ORGANIZATION", "UNKNOWN"]}
        # raw records keep the model's spelling
        assert list(chunk2["title"]) == ["GLOBAL FOUNDRIES"]
        assert list(rel2["target"]) == ["GLOBAL FOUNDRIES", "GLOBALFOUNDRIES"]

    def test_nothing_to_fold_is_a_no_op(self):
        chunk = _entities([("APPLE", "ORGANIZATION", "a")])
        rel = _relationships([("APPLE", "TSMC")])
        entities, relationships, report = fold_name_variants([chunk], [rel])
        assert pd.concat(entities).equals(chunk)
        assert relationships[0] is rel
        assert report.variants_renamed == 0


PHASE1 = {
    "alpha": '("entity"<|>GLOBALFOUNDRIES<|>ORG<|>a foundry)',
    "beta": '("entity"<|>GLOBAL FOUNDRIES<|>ORG<|>wafer supplier)'
    '\n##\n("entity"<|>QUALCOMM<|>ORG<|>chip designer)',
}
PHASE2 = {
    "alpha": '("relationship"<|>GLOBALFOUNDRIES<|>QUALCOMM<|>supplies<|>5)',
    "beta": '("relationship"<|>QUALCOMM<|>GLOBAL FOUNDRIES<|>buys from<|>5)',
}
TEXT_UNITS = pd.DataFrame({"id": ["tu1", "tu2"], "text": ["alpha", "beta"]})


def _model():
    model = Mock()
    prompts: list[str] = []

    async def completion_async(messages, **kwargs):  # noqa: RUF029 -- awaitable mock
        text = messages[0]["content"]
        prompts.append(text)
        table = PHASE1 if text.startswith("P1") else PHASE2
        chunk = "alpha" if text.rstrip().endswith("alpha") else "beta"
        return Mock(content=table[chunk])

    model.completion_async = completion_async
    return model, prompts


async def _run(merge_name_variants: bool):
    configure_checkpoints(False, None)
    try:
        model, prompts = _model()
        entities, relationships = await extract_graph(
            text_units=TEXT_UNITS,
            callbacks=NoopWorkflowCallbacks(),
            text_column="text",
            id_column="id",
            model=model,
            prompt="P1 {input_text}",
            entity_types=["org"],
            max_gleanings=0,
            num_threads=2,
            async_type=AsyncType.AsyncIO,
            two_phase=True,
            relationship_prompt="P2 {entity_list} {input_text}",
            relationship_passes=1,
            phase1_entities_only=True,
            merge_name_variants=merge_name_variants,
        )
    finally:
        configure_checkpoints(True, None)
    return entities, relationships, prompts


class TestTwoPhaseExtraction:
    async def test_off_keeps_exact_title_merging(self):
        entities, relationships, _ = await _run(merge_name_variants=False)
        assert set(entities["title"]) == {
            "GLOBALFOUNDRIES",
            "GLOBAL FOUNDRIES",
            "QUALCOMM",
        }
        assert len(relationships) == 2

    async def test_on_merges_variants_before_the_cross_chunk_merge(self):
        entities, relationships, prompts = await _run(merge_name_variants=True)
        assert set(entities["title"]) == {"GLOBALFOUNDRIES", "QUALCOMM"}
        merged = entities.set_index("title").loc["GLOBALFOUNDRIES"]
        # one row, holding both chunks' descriptions for the summarizer
        assert sorted(merged["description"]) == ["a foundry", "wafer supplier"]
        assert sorted(merged["text_unit_ids"]) == ["tu1", "tu2"]
        assert merged["frequency"] == 2
        # both directions survive, each on the merged node
        assert set(
            zip(relationships["source"], relationships["target"], strict=True)
        ) == {
            ("GLOBALFOUNDRIES", "QUALCOMM"),
            ("QUALCOMM", "GLOBALFOUNDRIES"),
        }
        # the relationship pass is prompted with one spelling, not two
        phase2 = [p for p in prompts if p.startswith("P2")]
        assert phase2
        assert all("GLOBAL FOUNDRIES" not in p for p in phase2)
        assert all("- GLOBALFOUNDRIES" in p for p in phase2)
