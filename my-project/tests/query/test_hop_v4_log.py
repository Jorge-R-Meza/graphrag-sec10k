"""hop v4's call log: what traverse() records and what log_result() writes.

The model, the graph and the entity store are faked, so this runs without an
index or an endpoint.

    uv run --no-sync pytest my-project/tests/query
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from query import loaders
from query.hop import v4

RUBRIC_REPLY = json.dumps({
    "slots": ["which company supplies the filer", "which filer discloses it"],
    "candidates": ["Apple"],
    "opening_query": "",
})
STEP_REPLIES = [
    "THOUGHT: look for the filer first\nCOVERAGE: 1=no 2=no\nACTION: SEARCH apple",
    "THOUGHT: try that again\nCOVERAGE: 1=no 2=yes\nACTION: SEARCH apple",
    "THOUGHT: enough\nCOVERAGE: 1=yes 2=yes\nACTION: ANSWER TSMC supplies Apple.",
]


def _fake_engine(monkeypatch, replies: list[str]) -> list[str]:
    """Point traverse() at a scripted model and a two-node graph; returns the
    list the prompts are appended to."""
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
    entities = pd.DataFrame({
        "id": ["e1", "e2"],
        "title": ["APPLE", "TSMC"],
        "type": ["ORGANIZATION", "ORGANIZATION"],
    })
    adj = {
        "APPLE": [("TSMC", "TSMC manufactures Apple's chips", 1.0)],
        "TSMC": [("APPLE", "TSMC manufactures Apple's chips", 1.0)],
    }
    desc = {"APPLE": "a filer", "TSMC": "a foundry"}
    monkeypatch.setattr(v4, "load_graph", lambda: (entities, adj, desc, {}, {}, {}, {}))
    monkeypatch.setattr(v4, "load_entity_store", lambda _cfg: (object(), None))
    monkeypatch.setattr(v4, "seed_entities", lambda *a, **k: [("APPLE", 1)])
    return prompts


def test_traverse_records_every_call(monkeypatch):
    prompts = _fake_engine(monkeypatch, [RUBRIC_REPLY, *STEP_REPLIES])
    result = asyncio.run(v4.traverse("Who supplies Apple?"))

    assert result["answer"] == "TSMC supplies Apple."
    assert result["steps"] == 3
    trace = result["trace"]
    assert trace["engine"] == "hop_v4"
    assert trace["max_steps"] == v4.MAX_STEPS
    calls = trace["calls"]
    assert [c["phase"] for c in calls] == ["rubric", "select", "select", "select"]

    rubric = calls[0]
    assert rubric["prompt"] == prompts[0]
    assert rubric["parsed"]["slots"] == [
        "which company supplies the filer",
        "which filer discloses it",
    ]
    assert rubric["parsed"]["candidates"] == ["Apple"]

    first, repeat, last = calls[1:]
    # the prompt is logged exactly as sent, and its blocks account for all of it
    assert first["prompt"] == prompts[1]
    assert sum(first["parts"].values()) == first["prompt_chars"] == len(prompts[1])
    assert first["reply"] == STEP_REPLIES[0]
    assert first["action"] == {"verb": "SEARCH", "arg": "apple"}
    assert first["observation"].startswith('SEARCH "apple": 1 match')
    assert first["parsed"]["coverage"] == {"1": False, "2": False}
    assert [s["status"] for s in first["ledger_after"]] == ["open", "open"]

    # a repeated action is refused, and the log says so
    assert any(n.startswith("REPEATED") for n in repeat["notes"])
    assert repeat["observation"].startswith("You already ran `SEARCH apple`")
    assert [s["status"] for s in repeat["ledger_after"]] == ["open", "filled"]
    # the trail grows: the second step's prompt shows the first step's observation
    assert 'SEARCH "apple": 1 match' in repeat["prompt"]
    assert repeat["parts"]["observations"] > first["parts"]["observations"]

    assert last["action"]["verb"] == "ANSWER"
    assert last["action"]["conclusion"] == "TSMC supplies Apple."
    assert last["observation"] is None
    assert [s["status"] for s in last["ledger_after"]] == ["filled", "filled"]

    assert result["context"]["seed"]["seeds"] == [{"entity": "APPLE", "edges": 1}]
    assert "EVIDENCE RUBRIC" in result["context"]["seed_text"]


def test_unparseable_and_out_of_steps(monkeypatch):
    monkeypatch.setattr(v4, "MAX_STEPS", 2)
    _fake_engine(
        monkeypatch,
        [
            RUBRIC_REPLY,
            "I am not sure what to do.",
            "THOUGHT: x\nACTION: VISIT APPLE",
            "",  # finalize fallback also returns nothing -> out of steps (None)
        ],
    )
    result = asyncio.run(v4.traverse("Who supplies Apple?"))
    assert result["answer"] is None
    calls = result["trace"]["calls"]
    assert [c["phase"] for c in calls] == ["rubric", "select", "select", "finalize"]
    assert calls[1]["parsed"] is None
    assert any(n.startswith("UNPARSEABLE") for n in calls[1]["notes"])
    assert any(n.startswith("OUT OF STEPS") for n in calls[2]["notes"])
    assert not any(n.startswith("STALLED") for n in calls[2]["notes"])
    assert calls[2]["action"] == {"verb": "VISIT", "arg": "APPLE"}


ECHO_STEP = (
    "THOUGHT: TSMC is the foundry and Apple discloses it\n"
    "COVERAGE: 1=yes 2=yes\n"
    "ACTION: ANSWER the question, citing what the trail showed."
)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "the question, citing what the trail showed.",
        "answer the question, citing what the trail showed",
        "The question citing what the trail showed",
        "<final answer>",
        "the question",
        "the question, citing what the trail showed (see above)",
    ],
)
def test_placeholder_answers_are_recognised(text):
    assert v4.is_placeholder_answer(text)


@pytest.mark.parametrize(
    "text",
    [
        "TSMC supplies Apple.",
        "TEXAS INSTRUMENTS; CRUS, QCOM, QRVO, and SWKS",
        "No filer quantifies it.",
        "The question, citing what the trail showed, is answered by GlobalFoundries: "
        "Cirrus Logic and Qualcomm both name it and Cirrus signed the agreement.",
    ],
)
def test_real_answers_are_not_placeholders(text):
    assert not v4.is_placeholder_answer(text)


def test_menu_echo_before_a_real_answer_is_dropped(monkeypatch):
    echo_then_answer = (
        "THOUGHT: done\nCOVERAGE: 1=yes 2=yes\n"
        "ACTION: ANSWER the question, citing what the trail showed.\n\n"
        "ANSWER: TSMC supplies Apple.\nApple discloses it."
    )
    _fake_engine(monkeypatch, [RUBRIC_REPLY, echo_then_answer])
    result = asyncio.run(v4.traverse("Who supplies Apple?"))
    # no second call: the answer was there, only the echoed line goes
    assert result["answer"] == "TSMC supplies Apple.\nApple discloses it."
    calls = result["trace"]["calls"]
    assert [c["phase"] for c in calls] == ["rubric", "select"]
    assert any(n.startswith("MENU ECHO") for n in calls[1]["notes"])
    assert calls[1]["reply"] == echo_then_answer  # the raw reply is kept as sent

    assert v4.strip_menu_echo("TSMC supplies Apple.\nApple discloses it.") == (
        "TSMC supplies Apple.\nApple discloses it.",
        False,
    )
    assert v4.strip_menu_echo("the question, citing what the trail showed.") == (
        "the question, citing what the trail showed.",
        False,
    )


def test_placeholder_answer_is_asked_for_separately(monkeypatch, tmp_path):
    prompts = _fake_engine(
        monkeypatch, [RUBRIC_REPLY, ECHO_STEP, "ANSWER: TSMC supplies Apple."]
    )
    question = "Who supplies Apple?"
    result = asyncio.run(v4.traverse(question))

    # the menu wording is not the answer; the finalize reply is
    assert result["answer"] == "TSMC supplies Apple."
    assert result["steps"] == 1
    calls = result["trace"]["calls"]
    assert [c["phase"] for c in calls] == ["rubric", "select", "finalize"]
    step, final = calls[1:]
    assert step["action"]["conclusion"] == "the question, citing what the trail showed."
    assert any(n.startswith("PLACEHOLDER answer") for n in step["notes"])
    # the finalize prompt carries the question, the rubric, the trail and the thought
    assert final["prompt"] == prompts[2]
    assert f"QUESTION: {question}" in final["prompt"]
    assert "which company supplies the filer" in final["prompt"]
    assert "SUGGESTED SEEDS" in final["prompt"]
    assert "TSMC is the foundry and Apple discloses it" in final["prompt"]
    assert final["reply"] == "ANSWER: TSMC supplies Apple."
    assert final["notes"] == []

    monkeypatch.setattr(loaders, "OUTPUT_DIR", tmp_path / "output")
    rec = json.loads(
        v4.log_result(v4.start_run("hop-v4"), question, result).read_text(
            encoding="utf-8"
        )
    )
    assert rec["answer"] == "TSMC supplies Apple."
    assert rec["extra"]["outcome"] == "answered"
    assert rec["extra"]["answer_asked_separately"] is True
    assert rec["extra"]["calls"] == 3


def test_empty_answer_is_asked_for_once_then_reported(monkeypatch, tmp_path):
    # a bare ACTION: ANSWER used to crash the engine; now it asks once, and a
    # second non-answer ends the run with an empty answer, logged as such
    _fake_engine(
        monkeypatch,
        [
            RUBRIC_REPLY,
            "THOUGHT: done\nACTION: ANSWER",
            "the question, citing what the trail showed.",
        ],
    )
    result = asyncio.run(v4.traverse("Who supplies Apple?"))
    assert result["answer"] == ""
    assert result["steps"] == 1
    calls = result["trace"]["calls"]
    assert [c["phase"] for c in calls] == ["rubric", "select", "finalize"]
    assert calls[2]["notes"] == ["the reply was again not an answer"]

    monkeypatch.setattr(loaders, "OUTPUT_DIR", tmp_path / "output")
    rec = json.loads(
        v4.log_result(v4.start_run("hop-v4"), "Who supplies Apple?", result).read_text(
            encoding="utf-8"
        )
    )
    assert rec["extra"]["outcome"] == "empty answer"


def test_log_result_writes_the_record(monkeypatch, tmp_path):
    _fake_engine(monkeypatch, [RUBRIC_REPLY, *STEP_REPLIES])
    monkeypatch.setattr(loaders, "OUTPUT_DIR", tmp_path / "output")
    question = "Who supplies Apple?"
    result = asyncio.run(v4.traverse(question))

    run = v4.start_run("hop-v4", {"suite": "unit"})
    path = v4.log_result(run, question, result, seconds=12.34)

    assert path.parent.parent == tmp_path / "output" / "query_runs"
    meta = json.loads((path.parent / "run.json").read_text(encoding="utf-8"))
    assert meta["method"] == "hop_v4"
    assert meta["max_steps"] == v4.MAX_STEPS
    assert meta["suite"] == "unit"

    rec = json.loads(path.read_text(encoding="utf-8"))
    assert rec["id"] == "q001"
    assert rec["method"] == "hop_v4"
    assert rec["status"] == "ok"
    assert rec["seconds"] == 12.3
    assert rec["answer"] == "TSMC supplies Apple."
    assert rec["extra"]["outcome"] == "answered"
    assert rec["extra"]["steps"] == 3
    assert rec["extra"]["calls"] == 4
    assert rec["extra"]["forced_answer"] is False
    assert rec["extra"]["answer_asked_separately"] is False
    assert rec["reasoning_trace"]["engine"] == "hop_v4"
    assert len(rec["reasoning_trace"]["calls"]) == 4
    assert rec["context"]["seed"]["seeds"] == [{"entity": "APPLE", "edges": 1}]


@pytest.mark.parametrize(
    ("result", "error", "outcome", "status"),
    [
        ({"answer": None, "steps": 14}, None, "out of steps", "ok"),
        ({"answer": "  ", "steps": 2}, None, "empty answer", "ok"),
        (None, "RuntimeError: endpoint down", "error", "error"),
    ],
)
def test_log_result_outcomes(monkeypatch, tmp_path, result, error, outcome, status):
    monkeypatch.setattr(loaders, "OUTPUT_DIR", tmp_path / "output")
    run = v4.start_run("hop-v4")
    rec = json.loads(
        v4.log_result(run, "a question", result, error=error).read_text(
            encoding="utf-8"
        )
    )
    assert rec["extra"]["outcome"] == outcome
    assert rec["status"] == status
    assert rec["reasoning_trace"] is None


def test_expected_answer_reads_the_gold_section(monkeypatch, tmp_path):
    gold = tmp_path / "gold.md"
    gold.write_text(
        "# suite\n\n## PQ1 [FIRST]\n**Question one?**\n\nGold: **ALPHA**\n| a | b |\n\n"
        "## PQ2 [SECOND]\n**Question two?**\n\nGold: **BETA**\nTrap: none\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(v4, "GOLD_FILE", gold)
    monkeypatch.setattr(v4, "PRED_QUESTIONS", ["Question one?", "Question two?"])
    assert v4.expected_answer("Question one?") == "Gold: **ALPHA**\n| a | b |"
    assert v4.expected_answer("Question two?").startswith("Gold: **BETA**")
    assert v4.expected_answer("not in the suite") is None
