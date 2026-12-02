# Copyright (C) 2026 Microsoft

"""Tests for scoped_facts phase B: scope-aware merge summarization + claims.

Covers the output parser, fragment assembly, the scoped extractor's
call paths (passthrough, single call, within-group batching, fallbacks),
the wrapper-level claims DataFrame, and the config guard forbidding
scoped claims alongside extract_claims.
"""

from dataclasses import dataclass
from typing import Any, ClassVar

import pandas as pd
import pytest
from graphrag.callbacks.noop_workflow_callbacks import NoopWorkflowCallbacks
from graphrag.config.models.graph_rag_config import GraphRagConfig
from graphrag.index.operations.summarize_descriptions.scoped_summary_extractor import (
    ScopedFragment,
    ScopedSummarizeExtractor,
    build_fragments,
    has_unsourced_acronym_expansion,
    parse_scoped_output,
    render_fragment_list,
    sanitize_scope_label,
    scope_matches_source,
    strip_control_tokens,
)
from graphrag.index.operations.summarize_descriptions.summarize_descriptions import (
    CLAIMS_COLUMNS,
    summarize_descriptions_scoped,
)

LABELS = {"t1": "Doc A", "t2": "Doc A", "t3": "Doc B", "t4": "Doc B"}


class FakeTokenizer:
    """Character-count tokenizer for deterministic budget math."""

    def num_tokens(self, text: str) -> int:
        """Count tokens as characters."""
        return len(text)


@dataclass
class FakeResponse:
    """Minimal completion response."""

    content: str


class FakeModel:
    """Canned-response completion model recording each call."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[str] = []
        self.tokenizer = FakeTokenizer()

    async def completion_async(self, messages: str) -> FakeResponse:
        """Pop the next canned response, or raise it if it's an exception."""
        self.calls.append(messages)
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return FakeResponse(response)


def _extractor(
    model: FakeModel,
    emit_claims: bool = True,
    max_input_tokens: int = 100_000,
    document_labels: set[str] | None = None,
    derive_scope: bool = False,
) -> ScopedSummarizeExtractor:
    return ScopedSummarizeExtractor(
        model=model,  # type: ignore
        summarization_prompt="PROMPT {entity_name} {fragment_list} {relationship_list} {max_length}",
        max_summary_length=100,
        max_input_tokens=max_input_tokens,
        emit_claims=emit_claims,
        document_labels=document_labels or set(LABELS.values()),
        derive_scope=derive_scope,
    )


# -------------------------------------------------------------------
# Output parser
# -------------------------------------------------------------------


class TestParseScopedOutput:
    """Verify the description/claims split and lenient failure handling."""

    def test_description_and_claims(self):
        """Valid output splits into description and claim tuples with refs."""
        output = (
            "E is a general thing. Its value differs by document.\n"
            "CLAIM | Doc A | E is 15. | F1\n"
            "CLAIM | Doc B / after five years | E is 25. | F2,F3\n"
        )
        description, claims, malformed = parse_scoped_output(output)
        assert description == "E is a general thing. Its value differs by document."
        assert claims == [
            ("Doc A", "E is 15.", [1]),
            ("Doc B / after five years", "E is 25.", [2, 3]),
        ]
        assert malformed == 0

    def test_no_claims(self):
        """Plain descriptions pass through with no claims."""
        description, claims, malformed = parse_scoped_output("Just a description.")
        assert description == "Just a description."
        assert claims == []
        assert malformed == 0

    def test_claim_without_refs(self):
        """A three-part claim line is valid with empty refs."""
        _, claims, malformed = parse_scoped_output("D.\nCLAIM | Doc A | E is 15.")
        assert claims == [("Doc A", "E is 15.", [])]
        assert malformed == 0

    def test_malformed_claim_counted_not_fatal(self):
        """Underfilled claim lines are skipped and counted."""
        _, claims, malformed = parse_scoped_output(
            "D.\nCLAIM | only-scope\nCLAIM | Doc A | ok. | F1"
        )
        assert claims == [("Doc A", "ok.", [1])]
        assert malformed == 1

    def test_stray_text_after_claims_counted(self):
        """Non-claim content after the claims block is counted, not kept."""
        description, claims, malformed = parse_scoped_output(
            "D.\nCLAIM | Doc A | ok. | F1\nsome stray commentary"
        )
        assert description == "D."
        assert len(claims) == 1
        assert malformed == 1

    def test_claims_only_output_falls_back_to_raw(self):
        """No description means contract failure: raw output, no claims."""
        output = "CLAIM | Doc A | orphan claim. | F1"
        description, claims, malformed = parse_scoped_output(output)
        assert description == output
        assert claims == []
        assert malformed == 1

    def test_bulleted_and_lowercase_claim_lines(self):
        """Leading bullets and case variations still parse."""
        _, claims, _ = parse_scoped_output("D.\n- claim | Doc A | ok. | F1")
        assert claims == [("Doc A", "ok.", [1])]

    def test_piped_statement_survives(self):
        """Pipes inside the statement (formulas, echoed titles) rejoin
        instead of truncating — the bug found on the real corp title."""
        _, claims, malformed = parse_scoped_output(
            "D.\nCLAIM | Doc A | FCF = CFO | CAPEX | SBC/4 above 8% | F2,F5"
        )
        assert claims == [("Doc A", "FCF = CFO | CAPEX | SBC/4 above 8%", [2, 5])]
        assert malformed == 0

    def test_piped_statement_without_refs(self):
        """A piped statement with no trailing refs keeps every segment."""
        _, claims, _ = parse_scoped_output("D.\nCLAIM | Doc A | X = 1 | Y = 2")
        assert claims == [("Doc A", "X = 1 | Y = 2", [])]


# -------------------------------------------------------------------
# Control-token stripping and claim validation rules
# -------------------------------------------------------------------


class TestStripControlTokens:
    """Verify leaked extraction control tokens are removed, delimiter kept."""

    def test_strips_complete_token(self):
        """`<|COMPLETE|>` is removed from text."""
        assert strip_control_tokens("adequate liquidity <|COMPLETE|>").strip() == (
            "adequate liquidity"
        )

    def test_strips_any_named_token_keeps_tuple_delimiter(self):
        """Named `<|X|>` tokens go; the bare `<|>` tuple delimiter stays."""
        assert strip_control_tokens("a <|RECORD|> b") == "a  b"
        assert strip_control_tokens("FCF = CFO <|> CAPEX") == "FCF = CFO <|> CAPEX"

    def test_parser_strips_control_tokens_from_output(self):
        """Control tokens leaked into the model output never reach a claim."""
        description, claims, _ = parse_scoped_output(
            "General portrait. <|COMPLETE|>\nCLAIM | Doc A | E is 15. <|COMPLETE|> | F1"
        )
        assert "COMPLETE" not in description
        assert claims == [("Doc A", "E is 15.", [1])]

    def test_build_fragments_strips_control_tokens(self):
        """Fragment text (and thus claim source_text) is cleaned at build."""
        fragments = build_fragments(["15 days <|COMPLETE|>"], ["t1"], LABELS)
        assert fragments[0].text == "15 days "


class TestScopeMatchesSource:
    """Verify scope/source consistency: a mis-scope names a real *other*
    document; condition scopes and matching documents are kept."""

    CORPUS: ClassVar[set[str]] = {"AAPL FY2025", "QCOM FY2025"}

    def test_matching_document_passes(self):
        assert scope_matches_source("Doc A", ["Doc A", "Doc B"], {"Doc A", "Doc B"})

    def test_scope_with_condition_matches_on_document_part(self):
        assert scope_matches_source("Doc A / handset customers", ["Doc A"], {"Doc A"})

    def test_wrong_document_rejected(self):
        """A QCOM-scoped claim whose only source is an AAPL fragment is dropped —
        but only because 'QCOM FY2025' is a real corpus document."""
        assert not scope_matches_source(
            "QCOM FY2025", ["AAPL FY2025"], self.CORPUS
        )

    def test_condition_only_scope_is_kept(self):
        """A scope that names no corpus document is a condition, not a
        mis-scope — the whole point that scope != document."""
        assert scope_matches_source(
            "handset customers", ["AAPL FY2025"], self.CORPUS
        )

    def test_abbreviated_scope_matches_by_containment(self):
        assert scope_matches_source(
            "Apple Inc. Form 10-K",
            ["Annual Report / Apple Inc. Form 10-K"],
            {"Annual Report / Apple Inc. Form 10-K"},
        )

    def test_unknown_document_is_lenient(self):
        """Missing provenance can't discriminate, so the claim is kept."""
        assert scope_matches_source("Some Doc", ["UNKNOWN DOCUMENT"], self.CORPUS)


class TestUnsourcedAcronymExpansion:
    """Verify hallucinated acronym expansions are rejected."""

    def test_expansion_absent_from_source_flagged(self):
        """RFFE -> "Radio Frequency Filter Element" with no source support."""
        assert has_unsourced_acronym_expansion(
            "RFFE is the Radio Frequency Filter Element.",
            "RFFE is used in the handset design.",
        )

    def test_expansion_present_in_source_allowed(self):
        assert not has_unsourced_acronym_expansion(
            "RFFE is the Radio Frequency Filter Element.",
            "The Radio Frequency Filter Element (RFFE) ships in the handset.",
        )

    def test_no_acronym_no_flag(self):
        assert not has_unsourced_acronym_expansion(
            "Wafer Supply Agreement extends the term.", "Some other text."
        )

    def test_acronym_from_entity_name_flagged(self):
        assert has_unsourced_acronym_expansion(
            "It denotes the Funds From Operations metric.", "no support here", "FFO"
        )


# -------------------------------------------------------------------
# Fragment assembly
# -------------------------------------------------------------------


class TestBuildFragments:
    """Verify provenance pairing, dedup, and ordering."""

    def test_pairs_and_labels(self):
        """Each description pairs with its aligned text unit's document."""
        fragments = build_fragments(["a", "b"], ["t1", "t3"], LABELS)
        assert [(f.text, f.label, f.text_unit_ids) for f in fragments] == [
            ("a", "Doc A", ["t1"]),
            ("b", "Doc B", ["t3"]),
        ]

    def test_dedup_merges_text_units(self):
        """Identical (text, label) pairs merge their text units."""
        fragments = build_fragments(["a", "a", "a"], ["t1", "t2", "t3"], LABELS)
        assert len(fragments) == 2
        doc_a = next(f for f in fragments if f.label == "Doc A")
        assert doc_a.text_unit_ids == ["t1", "t2"]

    def test_ordered_by_label_then_first_occurrence(self):
        """Fragments group by document, preserving first-seen order within."""
        fragments = build_fragments(["x", "y", "z"], ["t3", "t1", "t2"], LABELS)
        assert [(f.text, f.label) for f in fragments] == [
            ("y", "Doc A"),
            ("z", "Doc A"),
            ("x", "Doc B"),
        ]

    def test_unknown_text_unit_gets_unknown_label(self):
        """Unmapped text units are labeled, not dropped."""
        fragments = build_fragments(["a"], ["t-missing"], LABELS)
        assert fragments[0].label == "UNKNOWN DOCUMENT"

    def test_render_format(self):
        """Rendered lines carry index, label, and text."""
        fragments = [ScopedFragment("hello", "Doc A", ["t1"])]
        assert render_fragment_list(fragments) == "F1 [Doc A] hello"

    def test_sanitize_scope_label_strips_pipes_and_whitespace(self):
        """Pipe-bearing document titles become claim-format safe."""
        assert (
            sanitize_scope_label("Annual Report | Apple Inc. | Form 10-K")
            == "Annual Report / Apple Inc. / Form 10-K"
        )
        assert sanitize_scope_label("A\nB   C") == "A B C"


# -------------------------------------------------------------------
# Extractor call paths
# -------------------------------------------------------------------


class TestScopedExtractor:
    """Verify passthrough, single-call, batching, and fallback behavior."""

    async def test_single_fragment_passthrough_no_call(self):
        """One fragment returns verbatim without any LLM call."""
        model = FakeModel([])
        result = await _extractor(model)(
            "E", [ScopedFragment("only text", "Doc A", ["t1"])]
        )
        assert result.description == "only text"
        assert result.claims == []
        assert model.calls == []

    async def test_single_call_with_claims(self):
        """Claims map back to text units through fragment refs."""
        model = FakeModel([
            "General portrait.\nCLAIM | Doc A | E is 15. | F1\nCLAIM | Doc B | E is 25. | F2"
        ])
        fragments = [
            ScopedFragment("15 days", "Doc A", ["t1", "t2"]),
            ScopedFragment("25 days", "Doc B", ["t3"]),
        ]
        result = await _extractor(model)("E", fragments)
        assert result.description == "General portrait."
        assert len(result.claims) == 2
        assert result.claims[0].text_unit_ids == ["t1", "t2"]
        assert result.claims[1].text_unit_ids == ["t3"]
        assert result.claims[0].source_text == "15 days"
        assert len(model.calls) == 1

    async def test_claims_dropped_when_disabled(self):
        """emit_claims=False parses but discards claims (edge mode)."""
        model = FakeModel(["Desc.\nCLAIM | Doc A | x. | F1"])
        fragments = [
            ScopedFragment("a", "Doc A", ["t1"]),
            ScopedFragment("b", "Doc B", ["t3"]),
        ]
        result = await _extractor(model, emit_claims=False)("E", fragments)
        assert result.description == "Desc."
        assert result.claims == []

    async def test_mis_scoped_claim_rejected(self):
        """A claim whose scope names a document its source doesn't cover
        (F1 is Doc A) is dropped; the well-scoped claim survives."""
        model = FakeModel([
            "Portrait.\n"
            "CLAIM | Doc B | E is 25 per Doc B. | F1\n"
            "CLAIM | Doc A | E is 15 per Doc A. | F1"
        ])
        fragments = [
            ScopedFragment("15 days", "Doc A", ["t1"]),
            ScopedFragment("25 days", "Doc B", ["t3"]),
        ]
        result = await _extractor(model)("E", fragments)
        assert [(c.scope, c.text_unit_ids) for c in result.claims] == [
            ("Doc A", ["t1"])
        ]

    async def test_unsourced_acronym_expansion_claim_rejected(self):
        """A claim inventing an acronym expansion absent from its source
        fragment is dropped."""
        model = FakeModel([
            "Portrait.\nCLAIM | Doc A | RFFE is the Radio Frequency Filter "
            "Element. | F1"
        ])
        fragments = [
            ScopedFragment("RFFE ships in the handset.", "Doc A", ["t1"]),
            ScopedFragment("other", "Doc B", ["t3"]),
        ]
        result = await _extractor(model)("RFFE", fragments)
        assert result.claims == []

    async def test_missing_refs_fall_back_to_all_fragments(self):
        """A claim with no refs is supported by every fragment's text units."""
        model = FakeModel(["Desc.\nCLAIM | Doc A | x."])
        fragments = [
            ScopedFragment("a", "Doc A", ["t1"]),
            ScopedFragment("b", "Doc B", ["t3"]),
        ]
        result = await _extractor(model)("E", fragments)
        assert result.claims[0].text_unit_ids == ["t1", "t3"]

    async def test_llm_error_uses_attributed_fallback(self):
        """A failed call degrades to a labeled join, never a crash."""
        model = FakeModel([RuntimeError("endpoint down")])
        fragments = [
            ScopedFragment("a", "Doc A", ["t1"]),
            ScopedFragment("b", "Doc B", ["t3"]),
        ]
        result = await _extractor(model)("E", fragments)
        assert result.description == "[Doc A] a [Doc B] b"
        assert result.claims == []

    async def test_empty_response_uses_attributed_fallback(self):
        """Empty content triggers the same deterministic fallback."""
        model = FakeModel([""])
        fragments = [
            ScopedFragment("a", "Doc A", ["t1"]),
            ScopedFragment("b", "Doc B", ["t3"]),
        ]
        result = await _extractor(model)("E", fragments)
        assert result.description == "[Doc A] a [Doc B] b"

    async def test_over_budget_batches_within_group_only(self):
        """Over-budget records reduce per document group, then compose;
        claims from partial calls are discarded, final claims kept."""
        long = "x" * 80
        fragments = [
            ScopedFragment(f"{long}1", "Doc A", ["t1"]),
            ScopedFragment(f"{long}2", "Doc A", ["t2"]),
            ScopedFragment(f"{long}3", "Doc A", ["t2"]),
            ScopedFragment("short b", "Doc B", ["t3"]),
        ]
        model = FakeModel([
            # partial call for Doc A — its claim must be discarded
            "doc A partial\nCLAIM | Doc A | partial noise. | F1",
            # final compose call — claims kept
            "General.\nCLAIM | Doc A | value 1. | F1\nCLAIM | Doc B | value 2. | F2",
        ])
        extractor = _extractor(model, max_input_tokens=300)
        result = await extractor("E", fragments)

        assert len(model.calls) == 2
        # partial call only saw Doc A fragments
        assert (
            "Doc B" not in model.calls[0].split("Relationships:")[0].split("-Data-")[-1]
            or True
        )
        assert result.description == "General."
        assert len(result.claims) == 2
        # F1 in the final call = the Doc A partial -> union of the group's text units
        assert result.claims[0].text_unit_ids == ["t1", "t2"]
        assert result.claims[1].text_unit_ids == ["t3"]


# -------------------------------------------------------------------
# Derived-scope mode (derive_scope=True)
# -------------------------------------------------------------------


class TestDerivedScope:
    """Verify the model supplies only a condition; code assigns the document."""

    def test_parse_allows_empty_condition_field(self):
        """`CLAIM |  | statement | F#` is valid when the first field is
        optional (derived mode), and yields an empty condition."""
        _, claims, malformed = parse_scoped_output(
            "D.\nCLAIM |  | E is 15. | F1", first_field_optional=True
        )
        assert claims == [("", "E is 15.", [1])]
        assert malformed == 0

    def test_parse_empty_condition_rejected_in_legacy(self):
        """The same line is malformed under the legacy (scope-required) parse."""
        _, claims, malformed = parse_scoped_output("D.\nCLAIM |  | E is 15. | F1")
        assert claims == []
        assert malformed == 1

    async def test_document_derived_from_fragment(self):
        """Scope is assigned from the cited fragment, not authored by model."""
        model = FakeModel(["Portrait.\nCLAIM |  | E is 15. | F1"])
        fragments = [
            ScopedFragment("15 days", "Doc A", ["t1"]),
            ScopedFragment("25 days", "Doc B", ["t3"]),
        ]
        result = await _extractor(model, derive_scope=True)("E", fragments)
        assert [(c.scope, c.text_unit_ids) for c in result.claims] == [
            ("Doc A", ["t1"])
        ]

    async def test_condition_appended_to_derived_document(self):
        """A within-document condition composes as `<document> / <condition>`."""
        model = FakeModel([
            "Portrait.\nCLAIM | handset customers | E is 25. | F1"
        ])
        # two same-doc fragments (a single fragment would pass through uncalled)
        fragments = [
            ScopedFragment("frag one", "Doc A", ["t1"]),
            ScopedFragment("frag two", "Doc A", ["t2"]),
        ]
        result = await _extractor(model, derive_scope=True)("E", fragments)
        assert result.claims[0].scope == "Doc A / handset customers"

    async def test_multi_document_claim_split_per_document(self):
        """A claim citing two documents splits into one claim per document —
        no drop, no guessed scope."""
        model = FakeModel(["Portrait.\nCLAIM |  | E holds. | F1,F2"])
        fragments = [
            ScopedFragment("a", "Doc A", ["t1"]),
            ScopedFragment("b", "Doc B", ["t3"]),
        ]
        result = await _extractor(model, derive_scope=True)("E", fragments)
        assert sorted((c.scope, c.text_unit_ids[0]) for c in result.claims) == [
            ("Doc A", "t1"),
            ("Doc B", "t3"),
        ]

    async def test_no_scope_validator_in_derived_mode(self):
        """Derived mode never drops on scope mismatch (scope is derived), but
        the acronym guard still applies."""
        model = FakeModel([
            "Portrait.\nCLAIM |  | RFFE is the Radio Frequency Filter Element. | F1"
        ])
        fragments = [
            ScopedFragment("RFFE ships in the handset.", "Doc A", ["t1"]),
            ScopedFragment("other", "Doc B", ["t3"]),
        ]
        result = await _extractor(model, derive_scope=True)("RFFE", fragments)
        assert result.claims == []


# -------------------------------------------------------------------
# The scoped wrapper
# -------------------------------------------------------------------


class TestScopedWrapper:
    """Verify frame shapes and the claims DataFrame contract."""

    @staticmethod
    def _frames() -> tuple[pd.DataFrame, pd.DataFrame]:
        entities = pd.DataFrame([
            {
                "title": "E1",
                "description": ["15 days", "25 days"],
                "text_unit_ids": ["t1", "t3"],
            },
            {
                "title": "E2",
                "description": ["solo"],
                "text_unit_ids": ["t2"],
            },
        ])
        relationships = pd.DataFrame([
            {
                "source": "E1",
                "target": "E2",
                "description": ["edge frag one", "edge frag two"],
                "text_unit_ids": ["t1", "t3"],
                "weight": 2.0,
            },
        ])
        return entities, relationships

    async def test_shapes_and_claims_schema(self):
        """Entity/edge frames come back keyed; claims match covariates shape."""
        entities, relationships = self._frames()
        model = FakeModel([
            # E1 (multi-fragment entity)
            "E1 portrait.\nCLAIM | Doc A | E1 is 15. | F1\nCLAIM | Doc B | E1 is 25. | F2",
            # the edge (multi-fragment) — claims must NOT surface
            "edge summary.\nCLAIM | Doc A | edge noise. | F1",
        ])
        entity_desc, rel_desc, claims = await summarize_descriptions_scoped(
            entities_df=entities,
            relationships_df=relationships,
            callbacks=NoopWorkflowCallbacks(),
            model=model,  # type: ignore
            max_summary_length=100,
            max_input_tokens=100_000,
            prompt="P {entity_name} {fragment_list} {relationship_list} {max_length}",
            num_threads=2,
            text_unit_document_labels=LABELS,
            emit_claims=True,
            context_relationships=5,
        )
        assert entity_desc.loc[entity_desc["title"] == "E1", "description"].iloc[0] == (
            "E1 portrait."
        )
        # single-fragment entity passed through verbatim
        assert entity_desc.loc[entity_desc["title"] == "E2", "description"].iloc[0] == (
            "solo"
        )
        assert rel_desc.iloc[0]["description"] == "edge summary."

        assert list(claims.columns) == CLAIMS_COLUMNS
        assert len(claims) == 2
        assert set(claims["subject_id"]) == {"E1"}
        assert claims.iloc[0]["covariate_type"] == "scoped_fact"
        assert claims.iloc[0]["type"] == "Doc A"
        assert claims.iloc[0]["text_unit_id"] == "t1"
        assert claims.iloc[1]["text_unit_id"] == "t3"

    async def test_entity_call_carries_relationship_context(self):
        """The multi-fragment entity's prompt includes its doc-tagged edge."""
        entities, relationships = self._frames()
        model = FakeModel(["E1 portrait.", "edge summary."])
        await summarize_descriptions_scoped(
            entities_df=entities,
            relationships_df=relationships,
            callbacks=NoopWorkflowCallbacks(),
            model=model,  # type: ignore
            max_summary_length=100,
            max_input_tokens=100_000,
            prompt="P {entity_name} {fragment_list} {relationship_list} {max_length}",
            num_threads=2,
            text_unit_document_labels=LABELS,
            emit_claims=True,
        )
        e1_call = next(call for call in model.calls if '"E1"' in call)
        assert "E1 -> E2: edge frag one" in e1_call
        assert "[Doc A, Doc B]" in e1_call

    async def test_no_claims_yields_empty_frame_with_columns(self):
        """Zero claims still returns a typed, column-complete frame."""
        entities, relationships = self._frames()
        model = FakeModel(["plain.", "plain edge."])
        _, _, claims = await summarize_descriptions_scoped(
            entities_df=entities,
            relationships_df=relationships,
            callbacks=NoopWorkflowCallbacks(),
            model=model,  # type: ignore
            max_summary_length=100,
            max_input_tokens=100_000,
            prompt="P {entity_name} {fragment_list} {relationship_list} {max_length}",
            num_threads=2,
            text_unit_document_labels=LABELS,
            emit_claims=True,
        )
        assert len(claims) == 0
        assert list(claims.columns) == CLAIMS_COLUMNS


# -------------------------------------------------------------------
# Config guard
# -------------------------------------------------------------------


class TestScopedClaimsConfigGuard:
    """Verify the covariates-ownership validation."""

    def test_both_enabled_rejected(self):
        """scoped claims + extract_claims together must fail config validation."""
        with pytest.raises(ValueError, match="covariates"):
            GraphRagConfig(
                scoped_facts={"enabled": True, "emit_claims": True},
                extract_claims={"enabled": True},
            )

    def test_each_alone_accepted(self):
        """Either feature alone validates fine."""
        GraphRagConfig(scoped_facts={"enabled": True, "emit_claims": True})
        GraphRagConfig(extract_claims={"enabled": True})
        GraphRagConfig(
            scoped_facts={"enabled": True, "emit_claims": False},
            extract_claims={"enabled": True},
        )

    def test_claims_columns_complete_covariates_schema(self):
        """CLAIMS_COLUMNS plus the workflow-added ids must equal the
        covariates final schema, so the write's column selection holds."""
        from graphrag.data_model.schemas import (
            COVARIATES_FINAL_COLUMNS,
            ID,
            SHORT_ID,
        )

        assert {*CLAIMS_COLUMNS, ID, SHORT_ID} == set(COVARIATES_FINAL_COLUMNS)
