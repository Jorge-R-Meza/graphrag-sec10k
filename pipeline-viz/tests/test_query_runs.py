"""Query-runs view: the loaders and the pure helpers of the two views.

No index, no model and no streamlit session: run folders are written to a
temporary directory and the helpers are driven on synthetic records.

    cd pipeline-viz && .venv/bin/python tests/test_query_runs.py

(also collected by pytest, when the environment has it).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

VIZ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VIZ_ROOT))

from pipeline_viz.loaders import (  # noqa: E402
    list_query_runs,
    load_query_run,
    query_run_signature,
)
from pipeline_viz.views import hop_steps  # noqa: E402
from pipeline_viz.views.query_runs import context_frames, find_hits  # noqa: E402


# --------------------------------------------------------------------------- #
# Stock search records (context tables)
# --------------------------------------------------------------------------- #
def _record(number: int, status: str = "ok", **over) -> dict:
    rec = {
        "id": f"q{number:03d}",
        "number": number,
        "asked_at": "2026-10-03T14:00:00+00:00",
        "seconds": 12.0,
        "method": "local",
        "status": status,
        "error": None if status == "ok" else "boom",
        "question": f"question {number}",
        "answer": "TSMC is the foundry [Data: Sources (S1)]",
        "context_summary": {
            "entities": {"rows": 2, "in_context": 1},
            "sources": {"rows": 1, "in_context": 1},
        },
        "context": {
            "entities": [
                {"id": "E1", "entity": "TSMC", "in_context": False},
                {"id": "E2", "entity": "APPLE", "in_context": True},
            ],
            "sources": [{"id": "S1", "text": "Apple relies on outsourcing partners"}],
            "reports": [],
        },
        "extra": {"suite question": f"PQ{number}", "expected answer": "TSMC"},
    }
    rec.update(over)
    return rec


def _run(
    index_dir: Path, name: str, records: list[dict], method: str = "local"
) -> Path:
    d = index_dir / "query_runs" / name
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"label": "session", "method": method}))
    for rec in records:
        (d / f"{rec['id']}.json").write_text(json.dumps(rec))
    return d


def test_list_and_load_runs(tmp_path):
    index_dir = tmp_path / "output"
    assert list_query_runs(index_dir) == []
    older = _run(index_dir, "20261001-090000_session", [_record(1)])
    newer = _run(
        index_dir, "20261003-140000_session", [_record(2, status="error"), _record(1)]
    )
    (index_dir / "query_runs" / "not-a-run").mkdir()  # no run.json: ignored
    assert list_query_runs(index_dir) == [newer, older]

    run = load_query_run(newer)
    assert run.meta["label"] == "session"
    assert [r["id"] for r in run.records] == ["q001", "q002"]  # by number
    assert run.ok == 1
    table = run.overview()
    assert list(table["id"]) == ["q001", "q002"]
    assert table.iloc[0]["entities"] == "1/2"  # 1 of 2 rows fit the prompt
    assert table.iloc[0]["sources"] == 1


def test_context_frames_and_find_hits():
    frames = context_frames(_record(1))
    assert list(frames) == ["entities", "sources"]  # prompt order, empty dropped
    # rows that reached the prompt sort first
    assert frames["entities"]["in_context"].tolist() == [True, False]
    assert find_hits(frames, ["tsmc", "nope"])["entities"]["id"].tolist() == ["E1"]
    assert find_hits(frames, ["outsourcing"])["sources"]["id"].tolist() == ["S1"]
    assert find_hits(frames, ["absent"]) == {}
    assert find_hits(frames, [" "]) == {}


def test_query_run_signature_changes_with_the_folder(tmp_path):
    run_dir = _run(tmp_path / "output", "20261003-140000_session", [_record(1)])
    before = query_run_signature(run_dir)
    assert [name for name, _, _ in before] == ["q001.json", "run.json"]
    (run_dir / "q002.json").write_text(json.dumps(_record(2)))
    after = query_run_signature(run_dir)
    assert after != before
    assert len(after) == 3


# --------------------------------------------------------------------------- #
# Rubric engine (hop v4) records
# --------------------------------------------------------------------------- #
SLOTS = ["the foundry that supplies the filer", "the filer that discloses it"]


def _ledger(*filled: int) -> list[dict]:
    return [
        {
            "n": i,
            "text": slot,
            "status": "filled" if i in filled else "open",
            "quotes": [],
        }
        for i, slot in enumerate(SLOTS, 1)
    ]


def _step(step: int, verb: str, arg: str, obs: str | None, ledger, notes=()) -> dict:
    prompt = f"SYSTEM...\nQUESTION: who supplies Apple?\nStep {step}/14."
    action = {"verb": verb, "arg": arg}
    if verb == "ANSWER":
        action["conclusion"] = "TSMC supplies Apple."
    return {
        "phase": "select",
        "step": step,
        "prompt": prompt,
        "prompt_chars": len(prompt),
        "parts": {
            "header": 10,
            "ledger": 5,
            "observations": len(prompt) - 30,
            "progress": 15,
        },
        "reply": f"THOUGHT: t{step}\nACTION: {verb} {arg}",
        "reply_chars": 30,
        "seconds": 1.5,
        "parsed": {"thought": f"t{step}", "coverage": {}},
        "thought": f"t{step}",
        "action": action,
        "observation": obs,
        "notes": list(notes),
        "ledger_after": ledger,
    }


def _hop_v4_record() -> dict:
    rubric_prompt = (
        "A question will be answered from SEC 10-K filings... who supplies Apple?"
    )
    return {
        "id": "q001",
        "number": 1,
        "seconds": 41.0,
        "method": "hop_v4",
        "status": "ok",
        "question": "Who supplies Apple?",
        "answer": "TSMC supplies Apple.",
        "context": {
            "seed": {
                "seeds": [{"entity": "APPLE", "edges": 240}],
                "candidates": [{"candidate": "Apple"}],
            },
            "seed_text": "EVIDENCE RUBRIC ...\nSUGGESTED SEEDS ...\n  APPLE (240 edges)",
            "opening_query": {
                "query": "ROLES SUPPLIER_OF",
                "observation": "ROLES SUPPLIER_OF: FOXCONN, PEGATRON",
            },
        },
        "extra": {
            "steps": 3,
            "calls": 4,
            "max_steps": 14,
            "outcome": "answered",
            "forced_answer": False,
        },
        "reasoning_trace": {
            "engine": "hop_v4",
            "max_steps": 14,
            "calls": [
                {
                    "phase": "rubric",
                    "step": None,
                    "prompt": rubric_prompt,
                    "prompt_chars": len(rubric_prompt),
                    "reply": '{"slots": [...]}',
                    "reply_chars": 16,
                    "seconds": 2.0,
                    "parsed": {
                        "slots": SLOTS,
                        "candidates": ["Apple"],
                        "opening_query": "ROLES SUPPLIER_OF",
                    },
                },
                _step(
                    1,
                    "VISIT",
                    "APPLE",
                    "APPLE — 240 edges\n  -> TSMC [SUPPLIER_OF] manufactures Apple's chips",
                    _ledger(),
                ),
                _step(
                    2,
                    "VISIT",
                    "APPLE",
                    "You already ran `VISIT APPLE`.",
                    _ledger(2),
                    [
                        "REPEATED action: the engine returned a reminder instead of running it"
                    ],
                ),
                _step(3, "ANSWER", "", None, _ledger(1, 2)),
            ],
            "trail": [],
        },
    }


def test_hop_v4_is_a_rubric_engine():
    rec = _hop_v4_record()
    assert hop_steps.is_hop(rec)
    assert hop_steps.has_call_log(rec)
    assert hop_steps.engine_of(rec) == "hop_v4"
    assert hop_steps.is_rubric_engine(rec)
    calls = hop_steps.calls_of(rec)
    assert [hop_steps.call_label(c) for c in calls] == [
        "rubric",
        "step 1",
        "step 2",
        "step 3",
    ]
    # the engine name alone is not needed: a rubric call marks the family too
    del rec["reasoning_trace"]["engine"]
    rec["method"] = "hop"
    assert hop_steps.is_rubric_engine(rec)


def test_hop_v4_slots_filled_per_step():
    calls = hop_steps.calls_of(_hop_v4_record())
    assert hop_steps.ledger_diff(None, calls[1]["ledger_after"]) == set()
    assert hop_steps.ledger_diff(
        calls[1]["ledger_after"], calls[2]["ledger_after"]
    ) == {2}
    assert hop_steps.ledger_diff(
        calls[2]["ledger_after"], calls[3]["ledger_after"]
    ) == {1}
    table = hop_steps.parts_table(calls)
    assert list(table["call"]) == ["rubric", "step 1", "step 2", "step 3"]
    assert table.iloc[1]["observations"] == calls[1]["parts"]["observations"]
    assert hop_steps._action_text(calls[1]["action"]) == "VISIT APPLE"


def test_hop_v4_find_in_context_classifies_the_miss():
    rec = _hop_v4_record()
    rows = hop_steps.search_rows(rec)
    # the seed and the opening query are observations too: the trail shows them
    assert set(rows[rows["where"] == "observation"]["at"]) == {
        "seed",
        "opening query",
        "step 1",
        "step 2",
    }
    assert (rows["where"] == "prompt").sum() == 4

    # shown to the model in an observation -> reasoning
    hits = hop_steps.find_hits(rows, ["TSMC"])
    kind, sentence = hop_steps.classify(hits, rec)
    assert kind == "reasoning"
    assert "step 1" in sentence
    # surfaced by the opening query, before any step
    kind, sentence = hop_steps.classify(hop_steps.find_hits(rows, ["pegatron"]), rec)
    assert kind == "reasoning"
    assert "opening query" in sentence
    # only in the question text of a prompt
    kind, _ = hop_steps.classify(hop_steps.find_hits(rows, ["who supplies"]), rec)
    assert kind == "prompt-only"
    # never surfaced by any action
    kind, sentence = hop_steps.classify(hop_steps.find_hits(rows, ["samsung"]), rec)
    assert kind == "traversal"
    assert "traversal miss" in sentence


def test_hop_v4_overview_and_strip_prompts(tmp_path):
    rec = _hop_v4_record()
    run_dir = _run(tmp_path / "output", "20261201-100000_hop-v4", [rec], "hop_v4")
    table = load_query_run(run_dir).overview()
    assert list(table.columns) == [
        "id",
        "status",
        "s",
        "method",
        "steps",
        "calls",
        "outcome",
        "forced",
        "question",
    ]
    assert table.iloc[0]["outcome"] == "answered"
    assert table.iloc[0]["steps"] == 3

    slim = hop_steps.strip_prompts(rec)
    assert all(c["prompt"].startswith("<") for c in slim["reasoning_trace"]["calls"])
    # the record itself keeps its prompts
    assert rec["reasoning_trace"]["calls"][0]["prompt"].startswith("A question")


def test_hop_v4_finalize_call_is_labelled_and_searchable():
    rec = _hop_v4_record()
    prompt = "The exploration is finished. Write the final answer now. TRAIL ..."
    rec["reasoning_trace"]["calls"].append({
        "phase": "finalize",
        "step": None,
        "prompt": prompt,
        "prompt_chars": len(prompt),
        "reply": "TSMC supplies Apple.",
        "reply_chars": 20,
        "seconds": 1.0,
        "parsed": None,
        "notes": [],
    })
    calls = hop_steps.calls_of(rec)
    assert hop_steps.call_label(calls[-1]) == "finalize"
    table = hop_steps.parts_table(calls)
    assert list(table["call"])[-1] == "finalize"
    rows = hop_steps.search_rows(rec)
    assert (rows["where"] == "prompt").sum() == 5
    assert "finalize" in set(rows[rows["where"] == "prompt"]["at"])


# --------------------------------------------------------------------------- #
# Pool engines (an evidence pool and quotes pinned into a ledger) and
# trail-only records
# --------------------------------------------------------------------------- #
POOL_TEXT = (
    "EVIDENCE POOL\n"
    '  CHUNK d5a0e7ff in §12 Risk Factors [pp. 20–21] <- find "foundry"; vector\n'
    '    "We rely on a limited number of foundries for our wafers."\n'
    "  CHUNK edca661d in §3 Customers [p. 6] <- entity APPLE\n"
    '    "Apple accounted for 67% of net revenue."\n'
)
POOL_LEDGER = [
    {
        "n": 1,
        "text": "the largest customer",
        "status": "found",
        "quotes": [
            {
                "chunk_id": "edca661d0000",
                "section": "§3 Customers",
                "pages": "p. 6",
                "text": "Apple accounted for 67% of net revenue.",
            }
        ],
    },
    {"n": 2, "text": "the foundry", "status": "open", "quotes": []},
]


def _pool_record() -> dict:
    return {
        "id": "q002",
        "method": "hop_v7",
        "status": "ok",
        "question": "Who is the largest customer?",
        "answer": "Apple.",
        "context": {"pool_text": POOL_TEXT, "ledger": POOL_LEDGER},
        "extra": {"steps": 1, "calls": 1},
        "reasoning_trace": {
            "trail": [
                "[seed] OBSERVATION:\nseed text",
                "[step 1] THOUGHT: pin the customer line\n"
                "PINNED slot 1 <- CHUNK edca661d\n"
                "PIN REJECTED slot 2: anchor not found\n"
                "ACTION: LOOKUP foundry\n"
                "OBSERVATION:\nLOOKUP foundry: 1 chunk mentions it",
            ],
            "replies": ['{"thought": "pin"}', '{"final": true}'],
        },
    }


def test_pool_engine_is_not_a_rubric_engine():
    rec = _pool_record()
    assert hop_steps.is_hop(rec)
    assert not hop_steps.has_call_log(rec)
    assert not hop_steps.is_rubric_engine(rec)


def test_steps_from_trail_fallback():
    calls = hop_steps.calls_of(_pool_record())
    assert [c["phase"] for c in calls] == ["seed", "select", "finalize/verify"]
    seed, step, final = calls
    assert seed["observation"] == "seed text"
    assert step["step"] == 1
    assert step["thought"] == "pin the customer line"
    assert step["action"] == {"verb": "LOOKUP", "arg": "foundry", "page": None}
    assert step["observation"] == "LOOKUP foundry: 1 chunk mentions it"
    assert len(step["notes"]) == 2
    assert step["notes"][1].startswith("PIN REJECTED")
    assert step["reply"] == '{"thought": "pin"}'
    assert step["prompt"] is None  # a trail-only record has no prompts
    assert final["reply"] == '{"final": true}'


def test_pool_chunks_and_ledger_quotes():
    chunks = hop_steps.pool_chunks(POOL_TEXT)
    assert [c["chunk"] for c in chunks] == ["d5a0e7ff", "edca661d"]
    assert chunks[0]["where"] == "in §12 Risk Factors [pp. 20–21]"
    assert chunks[0]["sources"] == 'find "foundry"; vector'
    assert chunks[1]["passages"] == ["Apple accounted for 67% of net revenue."]
    quotes = hop_steps.ledger_quotes(POOL_LEDGER)
    assert quotes == [
        {
            "slot": 1,
            "slot_text": "the largest customer",
            "chunk": "edca661d",
            "section": "§3 Customers",
            "pages": "p. 6",
            "text": "Apple accounted for 67% of net revenue.",
        }
    ]


def test_pool_engine_find_in_context_classifies_the_miss():
    rec = _pool_record()
    rows = hop_steps.search_rows(rec)
    assert set(rows["where"]) == {"pool", "observation", "ledger quote"}
    # pinned into the ledger -> reasoning
    kind, _ = hop_steps.classify(hop_steps.find_hits(rows, ["67%"]), rec)
    assert kind == "reasoning"
    # in the pool but never pinned -> selection
    kind, sentence = hop_steps.classify(hop_steps.find_hits(rows, ["wafers"]), rec)
    assert kind == "selection"
    assert "pool" in sentence
    # nowhere -> harvest
    kind, _ = hop_steps.classify(hop_steps.find_hits(rows, ["samsung"]), rec)
    assert kind == "harvest"


if __name__ == "__main__":
    import inspect
    import tempfile

    tests = [
        fn
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    for fn in tests:
        if "tmp_path" in inspect.signature(fn).parameters:
            with tempfile.TemporaryDirectory() as tmp:
                fn(Path(tmp))
        else:
            fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(tests)} query-run checks passed")
