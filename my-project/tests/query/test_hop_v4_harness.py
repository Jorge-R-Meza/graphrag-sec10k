"""Unit tests for hop v4 harness behavior: ticker resolution, SPLITS ranking,
role self-scope stripping, pinned trail, stall/out-of-steps gating, and ANSWER parsing.

    uv run --no-sync pytest my-project/tests/query/test_hop_v4_harness.py
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
from query.hop import v4


def _mock_traverse(
    monkeypatch,
    replies: list[str],
    *,
    entities: pd.DataFrame | None = None,
    adj: dict | None = None,
    desc: dict | None = None,
    edge_sources: dict | None = None,
    chunks: dict | None = None,
    chunk_doc: dict | None = None,
    edge_predicates: dict | None = None,
) -> list[str]:
    prompts: list[str] = []
    queue = list(replies)

    async def completion_async(messages, **kwargs):  # noqa: RUF029 -- awaitable mock
        prompts.append(messages[0]["content"])
        return Mock(content=queue.pop(0))

    import graphrag_llm.completion as completion_mod

    monkeypatch.setattr(
        completion_mod,
        "create_completion",
        lambda _cfg: SimpleNamespace(completion_async=completion_async),
    )
    monkeypatch.setattr(
        v4,
        "get_config",
        lambda: SimpleNamespace(
            get_completion_model_config=lambda _name: SimpleNamespace(call_args={})
        ),
    )
    if entities is None:
        entities = pd.DataFrame({
            "id": ["e1", "e2", "e3"],
            "title": ["APPLE", "CIRRUS LOGIC", "TSMC"],
            "type": ["ORGANIZATION", "ORGANIZATION", "ORGANIZATION"],
        })
    if adj is None:
        adj = {
            "APPLE": [
                (
                    "CIRRUS LOGIC",
                    "Apple accounts for 91% of Cirrus Logic net sales",
                    5.0,
                ),
                ("TSMC", "TSMC supplies Apple", 2.0),
            ],
            "CIRRUS LOGIC": [
                ("APPLE", "Apple accounts for 91% of Cirrus Logic net sales", 5.0),
            ],
            "TSMC": [("APPLE", "TSMC supplies Apple", 2.0)],
        }
    if desc is None:
        desc = {
            "APPLE": "Consumer electronics filer",
            "CIRRUS LOGIC": "Mixed-signal semiconductor filer",
            "TSMC": "Wafer foundry",
        }
    if edge_sources is None:
        edge_sources = {frozenset(("CIRRUS LOGIC", "APPLE")): ["c1"]}
    if chunks is None:
        chunks = {
            "c1": "Apple Inc. represented approximately 91 percent of Cirrus Logic total net sales."
        }
    if chunk_doc is None:
        chunk_doc = {"c1": "CRUS_10k_2026.txt"}
    if edge_predicates is None:
        edge_predicates = {
            frozenset(("CIRRUS LOGIC", "APPLE")): {
                "CUSTOMER_OF": [
                    (
                        "Apple accounted for approximately 91 percent of net sales",
                        "CRUS FY2026",
                    )
                ]
            }
        }

    monkeypatch.setattr(
        v4,
        "load_graph",
        lambda: (
            entities,
            adj,
            desc,
            edge_sources,
            chunks,
            chunk_doc,
            edge_predicates,
        ),
    )
    monkeypatch.setattr(v4, "load_entity_store", lambda _cfg: (object(), None))
    monkeypatch.setattr(v4, "seed_entities", lambda *a, **k: [("CIRRUS LOGIC", 1)])
    return prompts


def test_resolve_maps_filer_tickers_and_handles_empty():
    desc = {
        "APPLE": "a",
        "BROADCOM": "b",
        "CIRRUS LOGIC": "c",
        "QUALCOMM": "q",
        "QORVO": "qr",
        "SKYWORKS SOLUTIONS": "s",
    }
    assert v4.resolve("QCOM", desc) == "QUALCOMM"
    assert v4.resolve("crus", desc) == "CIRRUS LOGIC"
    assert v4.resolve("AVGO", desc) == "BROADCOM"
    assert v4.resolve("AAPL", desc) == "APPLE"
    assert v4.resolve("QRVO", desc) == "QORVO"
    assert v4.resolve("SWKS", desc) == "SKYWORKS SOLUTIONS"
    assert v4.resolve("", desc) is None
    assert v4.resolve("   ", desc) is None
    assert v4.resolve("NONEXISTENT_ENTITY", desc) is None


def test_edges_and_read_resolve_tickers_and_report_unknown_entities(monkeypatch):
    rubric = json.dumps({
        "slots": ["customer share"],
        "candidates": ["CRUS"],
        "opening_query": "",
    })
    replies = [
        rubric,
        "THOUGHT: check CRUS customers\nCOVERAGE: 1=no\nACTION: EDGES CRUS | CUSTOMER_OF",
        "THOUGHT: verify source chunk\nCOVERAGE: 1=no\nACTION: READ CRUS | AAPL",
        "THOUGHT: test unknown entity error\nCOVERAGE: 1=no\nACTION: EDGES BOGUSCO | CUSTOMER_OF",
        "THOUGHT: test unknown read error\nCOVERAGE: 1=no\nACTION: READ BOGUSCO | AAPL",
        "THOUGHT: done\nCOVERAGE: 1=yes\nACTION: ANSWER Cirrus Logic gets 91% of net sales from Apple.",
    ]
    _mock_traverse(monkeypatch, replies)
    result = asyncio.run(v4.traverse("What is Cirrus Logic's largest customer?"))
    calls = result["trace"]["calls"]

    # EDGES CRUS | CUSTOMER_OF resolves CRUS -> CIRRUS LOGIC
    assert "EDGES CIRRUS LOGIC | type CUSTOMER_OF" in calls[1]["observation"]
    assert "91 percent" in calls[1]["observation"]

    # READ CRUS | AAPL resolves both tickers
    assert "READ CIRRUS LOGIC | APPLE" in calls[2]["observation"]
    assert "CRUS_10k_2026.txt" in calls[2]["observation"]

    # Unknown entities report unknown entity instead of misleading syntax error
    assert 'unknown entity "BOGUSCO"' in calls[3]["observation"]
    assert "use EDGES" not in calls[3]["observation"]
    assert 'unknown entity "BOGUSCO"' in calls[4]["observation"]


def test_splits_prefers_quantified_figures_over_years_and_supports_filter():
    cmap = {
        frozenset(("APPLE", "GREATER CHINA")): {
            "REVENUE_SPLIT": [
                (
                    "Greater China net sales decreased during 2025 compared to 2024 primarily "
                    "due to lower net sales of iPhone, partially offset by higher net sales of Mac",
                    "AAPL FY2025",
                ),
                (
                    "Greater China net sales were $64,377 million in 2025",
                    "AAPL FY2025",
                ),
            ]
        },
        frozenset(("QORVO", "CHINA")): {
            "REVENUE_SPLIT": [
                (
                    "Approximately 13% of international sales were to China",
                    "QRVO FY2026",
                )
            ]
        },
    }
    # Add >15 extra dummy counterparts for AAPL to verify truncation hint
    for i in range(16):
        cmap[frozenset(("APPLE", f"PRODUCT_{i}"))] = {
            "REVENUE_SPLIT": [
                (f"Product {i} net sales were $100 million", "AAPL FY2025")
            ]
        }

    filtered = v4.observe_splits("* | China", cmap)
    assert "$64,377 million" in filtered
    assert "13%" in filtered
    assert (
        'SPLITS CRUS (CIRRUS LOGIC): NO quantified revenue-split disclosures matching "China"'
        in filtered
    )

    unfiltered = v4.observe_splits("AAPL", cmap)
    assert "filter with SPLITS AAPL | <term>" in unfiltered


def test_roles_index_strips_self_scopes_filters_predicates_and_tags_filers():
    entities = pd.DataFrame({
        "id": ["1", "2", "3", "4", "5", "6", "7"],
        "title": [
            "BROADCOM",
            "TEXAS INSTRUMENTS",
            "COMPETITOR_OF",
            "GOOGLE",
            "APPLE",
            "SKYWORKS SOLUTIONS",
            "QUALCOMM",
        ],
        "type": ["ORGANIZATION"] * 7,
    })
    edge_predicates = {
        frozenset(("BROADCOM", "QUALCOMM")): {
            "COMPETITOR_OF": [
                ("Broadcom competes with Qualcomm", "AVGO FY2025"),
                ("Qualcomm competes with Broadcom", "QCOM FY2025"),
            ]
        },
        frozenset(("BROADCOM", "QORVO")): {
            "COMPETITOR_OF": [("Qorvo competes with Broadcom", "QRVO FY2026")]
        },
        frozenset(("BROADCOM", "SKYWORKS SOLUTIONS")): {
            "COMPETITOR_OF": [("Skyworks competes with Broadcom", "SWKS FY2025")]
        },
        frozenset(("TEXAS INSTRUMENTS", "QUALCOMM")): {
            "COMPETITOR_OF": [
                ("TI is a competitor", "CRUS FY2026"),
                ("TI is a competitor", "QCOM FY2025"),
                ("TI is a competitor", "QRVO FY2026"),
                ("TI is a competitor", "SWKS FY2025"),
            ]
        },
        frozenset(("COMPETITOR_OF", "APPLE")): {
            "COMPETITOR_OF": [("bad extraction", "AAPL FY2025"), ("bad", "QCOM FY2025")]
        },
        frozenset(("GOOGLE", "SKYWORKS SOLUTIONS")): {
            "CUSTOMER_OF": [("Google is a key customer", "SWKS FY2025")]
        },
        frozenset(("GOOGLE", "APPLE")): {
            "PARTNER_OF": [("Apple licensing partnership with Google", "AAPL FY2025")]
        },
    }

    roles = v4.build_roles_index(edge_predicates, entities)
    # AVGO's own scope is stripped from BROADCOM, leaving 3 other filers (not 4)
    assert roles["COMPETITOR_OF"]["BROADCOM"] == {
        "QCOM FY2025",
        "QRVO FY2026",
        "SWKS FY2025",
    }
    # Predicate name extracted as an entity is excluded
    assert "COMPETITOR_OF" not in roles["COMPETITOR_OF"]
    # APPLE's self-scope is stripped from PARTNER_OF, so APPLE is not in PARTNER_OF
    assert "APPLE" not in roles.get("PARTNER_OF", {})

    shared = v4.observe_shared("COMPETITOR_OF", roles)
    assert "TEXAS INSTRUMENTS (4):" in shared
    assert "BROADCOM [FILER] (3):" in shared

    # Pipe separator in ROLES works as intersection, not silently CUSTOMER_OF only
    inter = v4.observe_roles("CUSTOMER_OF | PARTNER_OF", roles)
    assert "ROLES CUSTOMER_OF & PARTNER_OF: 1 entit(y/ies)" in inter
    assert "GOOGLE:" in inter


def test_pinned_trail_and_opening_query_repeat_guard(monkeypatch):
    monkeypatch.setattr(v4, "TRAIL_WINDOW", 2)
    rubric = json.dumps({
        "slots": ["s1", "s2"],
        "candidates": ["CRUS"],
        "opening_query": "ROLES CUSTOMER_OF",
    })
    replies = [
        rubric,
        "THOUGHT: s1\nCOVERAGE: 1=no 2=no\nACTION: SEARCH apple",
        "THOUGHT: s2\nCOVERAGE: 1=no 2=no\nACTION: VISIT APPLE",
        "THOUGHT: s3\nCOVERAGE: 1=no 2=no\nACTION: VISIT TSMC",
        "THOUGHT: retry opening query\nCOVERAGE: 1=no 2=no\nACTION: ROLES CUSTOMER_OF",
        "THOUGHT: done\nCOVERAGE: 1=yes 2=yes\nACTION: ANSWER Apple is 91% of Cirrus Logic.",
    ]
    prompts = _mock_traverse(monkeypatch, replies)
    result = asyncio.run(v4.traverse("Customer concentration?"))
    calls = result["trace"]["calls"]

    # Even on step 4 (with TRAIL_WINDOW=2), [seed] and [opening query] remain pinned
    step4_prompt = prompts[4]
    assert "[seed] OBSERVATION:" in step4_prompt
    assert "[opening query: ROLES CUSTOMER_OF]" in step4_prompt

    # Re-running the opening query is caught as REPEATED
    assert any(n.startswith("REPEATED") for n in calls[4]["notes"])
    assert "You already ran `ROLES CUSTOMER_OF`" in calls[4]["observation"]
    # Step 2 should NOT have triggered premature STALLED
    assert not any(n.startswith("STALLED") for n in calls[2]["notes"])
    # Step 3 SHOULD trigger STALLED (2 steps without gain and step >= 3)
    assert any(n.startswith("STALLED") for n in calls[3]["notes"])


def test_out_of_steps_recovers_via_finalize(monkeypatch):
    monkeypatch.setattr(v4, "MAX_STEPS", 3)
    rubric = json.dumps({
        "slots": ["s1"],
        "candidates": ["CRUS"],
        "opening_query": "",
    })
    replies = [
        rubric,
        "THOUGHT: check\nCOVERAGE: 1=no\nACTION: EDGES CRUS | CUSTOMER_OF",
        "THOUGHT: visit\nCOVERAGE: 1=no\nACTION: VISIT APPLE",
        "THOUGHT: still looking\nCOVERAGE: 1=no\nACTION: VISIT TSMC",
        "Cirrus Logic discloses Apple at 91% of net sales.",
    ]
    _mock_traverse(monkeypatch, replies)
    result = asyncio.run(v4.traverse("Customer concentration?"))

    assert result["answer"] == "Cirrus Logic discloses Apple at 91% of net sales."
    assert result["steps"] == 3
    calls = result["trace"]["calls"]
    assert [c["phase"] for c in calls] == [
        "rubric",
        "select",
        "select",
        "select",
        "finalize",
    ]
    # Final step must not get conflicting STALLED + OUT OF STEPS prompts
    assert any(n.startswith("OUT OF STEPS") for n in calls[3]["notes"])
    assert not any(n.startswith("STALLED") for n in calls[3]["notes"])


def test_answer_slicing_ignores_uppercase_answer_in_thought(monkeypatch):
    rubric = json.dumps({
        "slots": ["s1"],
        "candidates": ["CRUS"],
        "opening_query": "",
    })
    replies = [
        rubric,
        (
            "THOUGHT: I have enough evidence to ANSWER this directly.\n"
            "COVERAGE: 1=yes\n"
            "ACTION: ANSWER Apple is 91% of Cirrus Logic net sales."
        ),
    ]
    _mock_traverse(monkeypatch, replies)
    result = asyncio.run(v4.traverse("Customer concentration?"))
    assert result["answer"] == "Apple is 91% of Cirrus Logic net sales."


def test_seed_entities_resolves_candidates_directly_and_keeps_similarity_order():
    desc = {
        "QUALCOMM": "Wireless chip maker",
        "LOW_SIM_HUB": "Generic hub",
        "HIGH_SIM_TARGET": "Specific relevant target",
    }
    adj = {
        "QUALCOMM": [("X", "d", 1.0)] * 5,
        "LOW_SIM_HUB": [("X", "d", 1.0)] * 200,
        "HIGH_SIM_TARGET": [("X", "d", 1.0)] * 2,
    }
    id2title = {"1": "LOW_SIM_HUB", "2": "HIGH_SIM_TARGET"}

    class FakeStore:
        def similarity_search_by_text(self, query, text_embedder, k):
            return [
                SimpleNamespace(document=SimpleNamespace(id="2"), score=0.92),
                SimpleNamespace(document=SimpleNamespace(id="1"), score=0.41),
            ]

    seeds = v4.seed_entities(
        ["QCOM"],
        "some question",
        FakeStore(),
        None,
        id2title,
        adj,
        desc,
    )
    # Direct ticker match comes first, then higher-similarity vector hit ahead of noisy hub
    assert [name for name, _ in seeds] == [
        "QUALCOMM",
        "HIGH_SIM_TARGET",
        "LOW_SIM_HUB",
    ]
