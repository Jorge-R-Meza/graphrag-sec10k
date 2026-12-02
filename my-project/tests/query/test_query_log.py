"""query_log: run folder layout, per-question files, index.md, Capture hooks.

Runs without an index or an endpoint (tmp_path only).

    uv run --no-sync pytest my-project/tests/query
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # my-project/

from query import query_log


def _context() -> dict:
    return {
        "entities": pd.DataFrame({
            "id": ["E1", "E2", "E3"],
            "entity": ["APPLE", "TSMC", "FOXCONN"],
            "number_of_relationships": np.array([3, 1, 0]),
            "in_context": [True, True, False],
        }),
        "sources": pd.DataFrame({
            "id": ["S9"],
            "text": ["Apple relies on outsourcing partners…"],
            "pages": [float("nan")],
            "chunk_ids": [np.array(["a", "b"])],
        }),
        "reports": pd.DataFrame(),
    }


def test_start_writes_run_json_and_index(tmp_path: Path):
    index_dir = tmp_path / "output"
    index_dir.mkdir()
    (index_dir / "build_manifest.json").write_text(
        json.dumps({"built_at": "2026-10-01", "git_sha": "abc1234", "other": 1})
    )
    run = query_log.QueryRun.start(
        index_dir, "hop-v4-batch", method="local", meta={"suite": "pred"}
    )
    assert run.path.parent == index_dir / "query_runs"
    assert run.path.name.endswith("_hop-v4-batch")
    data = json.loads((run.path / "run.json").read_text())
    assert data["method"] == "local"
    assert data["suite"] == "pred"
    assert data["index_build"] == {"built_at": "2026-10-01", "git_sha": "abc1234"}
    assert data["questions_logged"] == 0
    assert (run.path / "index.md").read_text().startswith("# Query run ")


def test_record_writes_question_file_and_updates_index(tmp_path: Path):
    run = query_log.QueryRun.start(tmp_path / "output", "session", method="local")
    path = run.record(
        "Who assembles the iPhone?",
        answer="TSMC and Foxconn [Data: Entities (E2)]",
        context=_context(),
        seconds=12.34,
        answer_formatted="TSMC and Foxconn [Data: Entities (E2)]\n\nfootnotes",
        extra={"suite_position": 2},
    )
    assert path == run.path / "q001.json"
    data = json.loads(path.read_text())
    assert data["status"] == "ok"
    assert data["error"] is None
    assert data["number"] == 1
    assert data["seconds"] == 12.3
    assert data["context_summary"] == {
        "entities": {"rows": 3, "in_context": 2},
        "sources": {"rows": 1, "in_context": 1},
        "reports": {"rows": 0, "in_context": 0},
    }
    entities = data["context"]["entities"]
    assert entities[0]["number_of_relationships"] == 3  # numpy -> int
    assert data["context"]["sources"][0]["pages"] is None  # NaN -> null
    assert data["context"]["sources"][0]["chunk_ids"] == ["a", "b"]
    assert data["map"] is None
    assert data["reasoning_trace"] is None
    assert data["extra"] == {"suite_position": 2}

    # error record, explicit number (suite position) -> own file, index row
    err = run.record("Broken?", number=7, error="ValueError: boom", seconds=0.2)
    assert err.name == "q007.json"
    index_md = (run.path / "index.md").read_text()
    assert "questions: 2 (ok 1, error 1)" in index_md
    assert "| id | status | s | entities | sources | reports | question |" in index_md
    assert "| q001 | ok | 12 | 2/3 | 1 | 0 | Who assembles the iPhone? |" in index_md
    assert "| q007 | error | 0 |  |  |  | Broken? |" in index_md
    assert json.loads((run.path / "run.json").read_text())["questions_logged"] == 2
    # a later unnumbered record continues after the highest number
    assert run.record("Next?").name == "q008.json"


def test_capture_hooks_and_global_payload(tmp_path: Path):
    capture = query_log.Capture()
    capture.on_context({"reports": pd.DataFrame({"id": [1, 2]})})
    capture.on_map_response_start(["batch one text", "batch two text"])

    class _Out:
        def __init__(self, response):
            self.response = response

    capture.on_map_response_end([
        _Out([{"answer": "point a", "score": 90}]),
        _Out([]),
    ])
    capture.on_reduce_response_start("----Analyst 1----\npoint a")

    run = query_log.QueryRun.start(tmp_path / "output", "session", method="global")
    data = json.loads(
        run.record("Themes?", answer="A.", capture=capture, seconds=3).read_text()
    )
    assert data["context_summary"] == {"reports": {"rows": 2, "in_context": 2}}
    assert data["map"]["contexts"] == ["batch one text", "batch two text"]
    assert data["map"]["responses"] == [[{"answer": "point a", "score": 90}], []]
    assert data["reduce_context"].startswith("----Analyst 1----")


def test_same_second_runs_get_distinct_folders(tmp_path: Path):
    a = query_log.QueryRun.start(tmp_path / "output", "x")
    b = query_log.QueryRun.start(tmp_path / "output", "x")
    assert a.path != b.path
    assert query_log.list_runs(tmp_path / "output") == sorted([a.path, b.path])
    assert query_log.list_runs(tmp_path / "nothing") == []


def test_location_is_repo_relative(tmp_path: Path):
    index_dir = tmp_path / "my-project-2" / "output"
    run = query_log.QueryRun.start(index_dir, "hop-v4-batch")
    assert run.location.startswith("my-project-2/output/query_runs/")
