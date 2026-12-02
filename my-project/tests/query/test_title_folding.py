"""Query-time alias folding in query.loaders (no index, no model)."""

import pandas as pd
import pytest
from query.loaders import (
    _build_representatives,
    canonical_title,
    clear_title_folding,
    fold_key,
)


@pytest.fixture(autouse=True)
def _clean_table():
    clear_title_folding()
    yield
    clear_title_folding()


def _load(titles: list[str], edges: list[tuple[str, str]]) -> int:
    entities = pd.DataFrame({"title": titles})
    relationships = pd.DataFrame(edges, columns=["source", "target"])
    return _build_representatives(entities, relationships)


def test_before_a_graph_is_loaded_only_suffixes_are_stripped():
    assert canonical_title("SAMSUNG ELECTRONICS CO., LTD.") == "SAMSUNG ELECTRONICS"
    assert canonical_title("GLOBAL FOUNDRIES") == "GLOBAL FOUNDRIES"


def test_fold_key_ignores_spacing_hyphens_and_stray_punctuation():
    key = fold_key("GLOBALFOUNDRIES")
    for variant in ("GLOBAL FOUNDRIES", "GLOBALFOUNDRIES INC", "/GLOBALFOUNDRIES", "`GlobalFoundries`", "{GLOBAL-FOUNDRIES}"):
        assert fold_key(variant) == key


def test_fold_key_keeps_what_changes_a_figure():
    assert fold_key("$1.5 BILLION") != fold_key("$15 BILLION")
    assert fold_key("$10") != fold_key("10%")
    assert fold_key("APPLE TV+") != fold_key("APPLE TV")
    assert fold_key("3,050.0 MILLION") == fold_key("3050.0 MILLION")


def test_variants_fold_onto_the_spelling_with_the_most_edges():
    groups = _load(
        ["GLOBAL FOUNDRIES", "GLOBALFOUNDRIES", "GLOBALFOUNDRIES INC", "QUALCOMM", "/QUALCOMM", "CIRRUS LOGIC"],
        [
            ("GLOBAL FOUNDRIES", "QUALCOMM"),
            ("GLOBALFOUNDRIES", "CIRRUS LOGIC"),
            ("CIRRUS LOGIC", "GLOBALFOUNDRIES"),
            ("GLOBALFOUNDRIES INC", "CIRRUS LOGIC"),
            ("/QUALCOMM", "CIRRUS LOGIC"),
        ],
    )
    assert groups == 2
    for variant in ("GLOBAL FOUNDRIES", "GLOBALFOUNDRIES INC", "GLOBALFOUNDRIES", "Global Foundries"):
        assert canonical_title(variant) == "GLOBALFOUNDRIES"
    # equal edge counts: the spelling without stray punctuation wins
    assert canonical_title("/QUALCOMM") == "QUALCOMM"
    assert canonical_title("CIRRUS LOGIC") == "CIRRUS LOGIC"


def test_pte_ltd_folds_with_the_one_word_spelling():
    _load(["STATS CHIPPAC PTE. LTD.", "STATSCHIPPAC"], [("STATSCHIPPAC", "QUALCOMM"), ("STATSCHIPPAC", "X")])
    assert canonical_title("STATS CHIPPAC PTE. LTD.") == "STATSCHIPPAC"


def test_very_short_keys_are_not_folded():
    _load(["A.I", "AI", "A-I"], [])
    assert canonical_title("A.I") == "A.I"
    assert canonical_title("A-I") == "A-I"
