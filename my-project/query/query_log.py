"""Per-question query logs: the question, the context the model saw, the answer.

Every query surface that wants a durable record of what it asked and what the
model was shown writes through here, so a miss can be classified without
rerunning anything:

- **retrieval failure** — the fact is not in ``context`` (nothing to reason
  over); look at the index / the retrieval knobs;
- **reasoning failure** — the fact is in ``context`` and the answer still
  misses or distorts it; look at the prompt / the model.

Layout — one folder per run, under the index that was queried::

    <index_dir>/query_runs/<YYYYMMDD-HHMMSS>_<label>/
        run.json     run-level metadata: index, method, config, build + repo git sha
        index.md     one row per question (status, seconds, context sizes, question)
        q001.json    one file per question — see ``QueryRun.record``
        q002.json

A batch over a question suite is one run (``label`` names it, for example
``hop-v4-batch``); the file number is the question's 1-based position in the
suite, so ``q005.json`` is the fifth question. A single question, or an
interactive session, is its own run, numbered in the order asked.

Each ``qNNN.json`` holds, in reading order: the question, status / error,
the raw model answer (and ``answer_formatted`` — footnotes + citation report
— when the caller produced one), ``context_summary`` (rows per table),
``context`` (the retrieved tables as records; local search includes the
Sources text), and for global search the per-batch map ``contexts`` and
``responses`` plus the reduce context. ``reasoning_trace`` holds a hop
engine's step log (every model call with its prompt, reply and observation;
see ``query/hop/v4.py``) and is ``null`` for the stock search methods.

Local search caveat: the public API exposes the retrieved *records*, not the
rendered prompt string. The records are what the prompt was rendered from,
after token-limit trimming; when a table carries an ``in_context`` column,
rows with ``in_context: false`` were candidates that did not fit.
"""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from graphrag.callbacks.noop_query_callbacks import NoopQueryCallbacks

RUNS_DIRNAME = "query_runs"
QUESTION_PREVIEW_CHARS = 90
# Table order in index.md: the local-search context tables first, in the
# order the prompt renders them, then anything else a method adds.
PREFERRED_TABLES = ("entities", "relationships", "sources", "reports", "claims")


class Capture(NoopQueryCallbacks):
    """Query callbacks that keep what the engines hand out.

    Pass one instance in ``callbacks=[...]`` to the public API call, then give
    it to ``QueryRun.record(capture=...)``. Local search fills ``context``
    only; global search also fills the map / reduce fields.
    """

    def __init__(self) -> None:
        self.context: dict[str, Any] = {}
        self.map_contexts: list[str] = []
        self.map_responses: list[Any] = []
        self.reduce_context: Any = None

    def on_context(self, context: Any) -> None:
        if isinstance(context, dict):
            self.context = context

    def on_map_response_start(self, map_response_contexts: list[str]) -> None:
        self.map_contexts = list(map_response_contexts)

    def on_map_response_end(self, map_response_outputs: list[Any]) -> None:
        # Each output is a SearchResult whose .response is the batch's key
        # points (list of {answer, score}) — the intermediate "reasoning" the
        # reducer sees. Keep just that, not the engine objects.
        self.map_responses = [
            getattr(output, "response", output) for output in map_response_outputs
        ]

    def on_reduce_response_start(self, reduce_response_context: Any) -> None:
        self.reduce_context = reduce_response_context


def _scalar(value: Any) -> Any:
    """One cell to a JSON-friendly value (NaN -> None, numpy -> python)."""
    if value is None:
        return None
    if isinstance(value, float):
        return None if math.isnan(value) else value
    if hasattr(value, "tolist"):  # numpy scalar or array
        return value.tolist()
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return value.item()
        except (ValueError, TypeError, AttributeError):
            return value
    return value


def jsonable(value: Any) -> Any:
    """Recursively convert context payloads (DataFrames, numpy) to JSON types."""
    if isinstance(value, pd.DataFrame):
        return [
            {str(k): _scalar(v) for k, v in row.items()}
            for row in value.to_dict(orient="records")
        ]
    if isinstance(value, pd.Series):
        return [_scalar(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    return _scalar(value)


def context_summary(context: Any) -> dict[str, dict[str, int]]:
    """``{table: {"rows": n, "in_context": m}}`` for every table in the context."""
    if not isinstance(context, dict):
        return {}
    summary: dict[str, dict[str, int]] = {}
    for name, value in context.items():
        if isinstance(value, pd.DataFrame):
            rows = len(value)
            if "in_context" in value.columns:
                in_context = int(value["in_context"].fillna(True).astype(bool).sum())
            else:
                in_context = rows
        else:
            try:
                rows = in_context = len(value)
            except TypeError:
                rows = in_context = 1
        summary[str(name)] = {"rows": rows, "in_context": in_context}
    return summary


def _git_sha(cwd: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _build_info(index_dir: Path) -> dict[str, Any] | None:
    manifest = index_dir / "build_manifest.json"
    if not manifest.is_file():
        return None
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return {key: data.get(key) for key in ("built_at", "git_sha") if key in data}


def _now() -> datetime:
    return datetime.now().astimezone()


def _md_cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


@dataclass
class QueryRun:
    """One folder of question logs. Create with ``QueryRun.start``."""

    path: Path
    label: str
    index_dir: Path
    started_at: datetime
    method: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    _rows: dict[int, dict[str, Any]] = field(default_factory=dict, repr=False)

    @classmethod
    def start(
        cls,
        index_dir: Path | str,
        label: str,
        *,
        method: str | None = None,
        meta: dict[str, Any] | None = None,
        runs_root: Path | str | None = None,
    ) -> QueryRun:
        """Create ``<index_dir>/query_runs/<timestamp>_<label>/`` and its run.json.

        ``runs_root`` overrides the parent of the run folder (tests, or an
        index directory that must stay pristine).
        """
        index_dir = Path(index_dir).resolve()
        started = _now()
        root = Path(runs_root) if runs_root is not None else index_dir / RUNS_DIRNAME
        safe_label = "".join(c if c.isalnum() or c in "-_." else "-" for c in label)
        stamp = started.strftime("%Y%m%d-%H%M%S")
        path = root / f"{stamp}_{safe_label}"
        suffix = 1
        while path.exists():  # two runs in the same second
            suffix += 1
            path = root / f"{stamp}_{safe_label}-{suffix}"
        path.mkdir(parents=True)
        run = cls(
            path=path,
            label=label,
            index_dir=index_dir,
            started_at=started,
            method=method,
            meta=dict(meta or {}),
        )
        run._write_run_json()
        run._write_index_md()
        return run

    @property
    def location(self) -> str:
        """``my-project/output/query_runs/20261003-141522_hop-v4``."""
        parts = self.path.parts
        try:
            start = max(i for i, p in enumerate(parts) if p.startswith("my-project"))
        except ValueError:
            return str(self.path)
        return "/".join(parts[start:])

    def _write_run_json(self) -> None:
        payload = {
            "label": self.label,
            "started_at": self.started_at.isoformat(timespec="seconds"),
            "index_dir": str(self.index_dir),
            "workspace": self.index_dir.parent.name,
            "method": self.method,
            "index_build": _build_info(self.index_dir),
            "repo_git_sha": _git_sha(self.index_dir),
            "questions_logged": len(self._rows),
            **jsonable(self.meta),
        }
        (self.path / "run.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )

    def record(
        self,
        question: str,
        *,
        method: str | None = None,
        answer: Any = "",
        context: Any = None,
        capture: Capture | None = None,
        seconds: float | None = None,
        error: str | None = None,
        answer_formatted: str | None = None,
        number: int | None = None,
        reasoning_trace: Any = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """Write one ``qNNN.json`` and refresh index.md; returns the file path.

        ``number`` fixes the file number (a batch: the question's position in
        the suite); without it questions are numbered in the order recorded. ``context``
        defaults to ``capture.context``.
        """
        if number is None:
            number = max(self._rows, default=0) + 1
        if context is None and capture is not None:
            context = capture.context
        method = method or self.method
        answer_text = answer if isinstance(answer, str) else str(answer or "")
        status = "error" if error else "ok"
        payload: dict[str, Any] = {
            "id": f"q{number:03d}",
            "number": number,
            "asked_at": _now().isoformat(timespec="seconds"),
            "seconds": None if seconds is None else round(seconds, 1),
            "method": method,
            "status": status,
            "error": error,
            "question": question,
            "answer": answer_text,
            "answer_formatted": answer_formatted,
            "context_summary": context_summary(context),
            "context": jsonable(context) if context is not None else {},
            "map": None,
            "reduce_context": None,
            "reasoning_trace": jsonable(reasoning_trace)
            if reasoning_trace is not None
            else None,
            "extra": jsonable(extra or {}),
        }
        if capture is not None and (capture.map_contexts or capture.map_responses):
            payload["map"] = {
                "contexts": list(capture.map_contexts),
                "responses": jsonable(capture.map_responses),
            }
            payload["reduce_context"] = jsonable(capture.reduce_context)
        target = self.path / f"{payload['id']}.json"
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        self._rows[number] = {
            "id": payload["id"],
            "status": status,
            "seconds": payload["seconds"],
            "method": method,
            "summary": payload["context_summary"],
            "question": question,
        }
        self._write_run_json()
        self._write_index_md()
        return target

    def _table_names(self) -> list[str]:
        seen: set[str] = set()
        for row in self._rows.values():
            seen.update(row["summary"])
        ordered = [name for name in PREFERRED_TABLES if name in seen]
        ordered += sorted(seen - set(PREFERRED_TABLES))
        return ordered

    def _write_index_md(self) -> None:
        rows = [self._rows[n] for n in sorted(self._rows)]
        ok = sum(1 for r in rows if r["status"] == "ok")
        build = _build_info(self.index_dir) or {}
        built = ", ".join(f"{k} {v}" for k, v in build.items() if v) or "no manifest"
        methods = sorted({r["method"] for r in rows if r["method"]})
        method = ", ".join(methods) if methods else (self.method or "?")
        lines = [
            f"# Query run {self.path.name}",
            "",
            f"- index: `{self.index_dir}` ({built})",
            f"- method: {method}",
            f"- started: {self.started_at.isoformat(timespec='seconds')}",
            f"- questions: {len(rows)} (ok {ok}, error {len(rows) - ok})",
        ]
        for key, value in self.meta.items():
            lines.append(f"- {key}: {value}")
        lines += [
            "",
            "How to read: each `qNNN.json` holds the question, the model's answer and",
            "the context tables the model was shown (`context.*`; rows with",
            "`in_context: false` were retrieved but trimmed by the token limit).",
            "Retrieval failure: the fact is not in `context`. Reasoning failure: it is,",
            "and the answer still misses it. Global search also stores the per-batch",
            "map contexts and key points under `map`.",
            "",
        ]
        tables = self._table_names()
        header = ["id", "status", "s", *tables, "question"]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        for row in rows:
            counts = []
            for name in tables:
                cell = row["summary"].get(name)
                if cell is None:
                    counts.append("")
                elif cell["in_context"] != cell["rows"]:
                    counts.append(f"{cell['in_context']}/{cell['rows']}")
                else:
                    counts.append(str(cell["rows"]))
            seconds = "" if row["seconds"] is None else f"{row['seconds']:.0f}"
            question = _md_cell(row["question"])
            if len(question) > QUESTION_PREVIEW_CHARS:
                question = question[: QUESTION_PREVIEW_CHARS - 1] + "…"
            lines.append(
                "| "
                + " | ".join([row["id"], row["status"], seconds, *counts, question])
                + " |"
            )
        (self.path / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def list_runs(index_dir: Path | str) -> list[Path]:
    """Run folders under ``<index_dir>/query_runs``, oldest first."""
    root = Path(index_dir) / RUNS_DIRNAME
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir())
