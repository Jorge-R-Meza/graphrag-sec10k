"""Query-runs view: the per-question logs of a hop batch, a single hop
question or a hop-UI session, read from <index>/query_runs/<run>/
(my-project/query/query_log.py).

Per question: the question and its expected answer when the suite has one,
the model's answer, and the context tables the model was shown — exactly the rows that
were rendered into the prompt — with a "find in context" box that counts
which rows mention a term. That is the retrieval-vs-reasoning check: a fact
with zero hits never reached the model (retrieval); a fact with hits that the
answer still misses is a reasoning miss.

A hop-engine record (method ``hop_vN``) renders through ``hop_steps`` instead
of the context tables: the phases, one panel per model call (prompt, reply,
pins, observation, ledger after the step) and a find-in-context over the pool,
the observations, the ledger quotes and the prompts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import streamlit as st

from pipeline_viz.views import hop_steps

if TYPE_CHECKING:
    from pathlib import Path

    from pipeline_viz.loaders import IndexData, QueryRunData

# Tables in the order the local-search prompt renders them; others follow.
TABLE_ORDER = ("entities", "relationships", "sources", "reports", "claims")
# Fields of a record's ``extra`` worth showing next to the question (a suite
# run copies the question's gold answer there); the rest lands in a table.
SHEET_FIELDS = ("suite question", "expected answer", "comments")
PREVIEW = 80


def render(ix: IndexData, runs: list[Path], load_run) -> None:
    st.subheader("Query runs")
    if not runs:
        st.info(
            "No query runs for this index.\n\n"
            "They are written by `my-project/query/query_log.py` whenever a "
            "question runs through the hop engine (`python -m query.hop.v4`, "
            "its `--batch`, or `hop_ui.py`):\n\n"
            f"`{ix.root}/query_runs/<timestamp>_<label>/` with `run.json`, "
            "`index.md` and one `qNNN.json` per question."
        )
        return

    labels = {str(p): _run_label(p, load_run) for p in runs}
    pick = st.selectbox(
        "run (newest first)", [str(p) for p in runs], format_func=labels.get
    )
    run: QueryRunData = load_run(pick)
    _run_header(run)

    if not run.records:
        st.warning("This run has no question records yet.")
        return

    st.markdown(
        "**Questions** — rows per context table (`k/n` = k of n fit the prompt)"
    )
    st.dataframe(run.overview(), hide_index=True, width="stretch")

    options = list(range(len(run.records)))
    q_pick = st.selectbox(
        "question",
        options,
        format_func=lambda i: _question_label(run.records[i]),
    )
    _question(run.records[q_pick])


# --------------------------------------------------------------------------- #
# Run level
# --------------------------------------------------------------------------- #
def _run_label(p: Path, load_run) -> str:
    run: QueryRunData = load_run(str(p))
    n = len(run.records)
    method = run.meta.get("method") or "?"
    status = f"{n} q" if n == run.ok else f"{n} q, {n - run.ok} error"
    return f"{p.name} · {method} · {status}"


def _run_header(run: QueryRunData) -> None:
    meta = run.meta
    build = meta.get("index_build") or {}
    bits = [
        f"started {meta.get('started_at', '?')}",
        f"method {meta.get('method') or '?'}",
    ]
    if meta.get("config"):
        bits.append(f"config {meta['config']}")
    if build.get("git_sha"):
        bits.append(f"index built at git {build['git_sha']}")
    if meta.get("repo_git_sha"):
        bits.append(f"queried at git {meta['repo_git_sha']}")
    st.caption(" · ".join(bits))
    if meta.get("suite"):
        st.caption(f"suite: {meta['suite']}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Questions", len(run.records))
    c2.metric("Answered", run.ok)
    c3.metric("Errors", len(run.records) - run.ok)
    with st.expander("run.json", expanded=False):
        st.json(meta)


# --------------------------------------------------------------------------- #
# Question level
# --------------------------------------------------------------------------- #
def _question_label(rec: dict) -> str:
    mark = "✓" if rec.get("status") == "ok" else "✗"
    secs = rec.get("seconds")
    took = f"{secs:.0f}s" if isinstance(secs, (int, float)) else "?"
    text = " ".join(str(rec.get("question", "")).split())
    if len(text) > PREVIEW:
        text = text[: PREVIEW - 1] + "…"
    return f"{rec.get('id')} {mark} {took} · {text}"


def _question(rec: dict) -> None:
    st.markdown("---")
    st.markdown(f"**{rec.get('question', '')}**")
    extra = rec.get("extra") or {}
    st.caption(
        f"{rec.get('id')} · {rec.get('method') or '?'} · "
        f"asked {rec.get('asked_at', '?')}"
    )

    if rec.get("status") != "ok":
        st.error(rec.get("error") or "failed (no error text recorded)")

    _sheet_block(extra)

    hop = hop_steps.is_hop(rec)
    left, right = st.columns(2)
    with left:
        st.markdown("**Model answer**")
        answer = rec.get("answer") or ""
        if answer.strip():
            st.markdown(answer)
        else:
            st.caption("(empty answer)")
        if rec.get("answer_formatted") and rec["answer_formatted"] != answer:
            with st.expander("footnotes + citation report", expanded=False):
                st.text(rec["answer_formatted"])
    with right:
        if hop:
            hop_steps.find_in_context(rec)
        else:
            _find_in_context(rec)

    if hop:
        hop_steps.render(rec)
    else:
        _context_tables(rec)
        _global_blocks(rec)
        if rec.get("reasoning_trace") is not None:
            with st.expander("reasoning trace", expanded=False):
                st.json(rec["reasoning_trace"])
    with st.expander("raw record (qNNN.json; prompts elided)", expanded=False):
        st.json(hop_steps.strip_prompts(rec) if hop else rec)


def _sheet_block(extra: dict) -> None:
    shown = {k: extra[k] for k in SHEET_FIELDS if extra.get(k)}
    rest = {k: v for k, v in extra.items() if k not in SHEET_FIELDS}
    if not shown and not rest:
        return
    with st.expander(
        "Expected answer and run details",
        expanded=bool(shown.get("expected answer")),
    ):
        if shown.get("suite question"):
            st.caption(f"suite question: {shown['suite question']}")
        if shown.get("expected answer"):
            st.markdown("**Expected answer** (gold)")
            st.markdown(shown["expected answer"])
        if shown.get("comments"):
            st.markdown("**Comment**")
            st.text(shown["comments"])
        if rest:
            st.dataframe(
                pd.DataFrame({
                    "field": list(rest),
                    "value": [str(v) for v in rest.values()],
                }),
                hide_index=True,
                width="stretch",
            )


def context_frames(rec: dict) -> dict[str, pd.DataFrame]:
    """The record's context tables as DataFrames, prompt order, empty ones dropped."""
    context = rec.get("context") or {}
    frames: dict[str, pd.DataFrame] = {}
    names = [t for t in TABLE_ORDER if t in context] + sorted(
        t for t in context if t not in TABLE_ORDER
    )
    for name in names:
        rows = context[name]
        if isinstance(rows, list) and rows:
            df = pd.DataFrame(rows)
            if "in_context" in df.columns:
                cols = ["in_context", *[c for c in df.columns if c != "in_context"]]
                df = df[cols].sort_values("in_context", ascending=False, kind="stable")
            frames[name] = df
    return frames


def find_hits(
    frames: dict[str, pd.DataFrame], terms: list[str]
) -> dict[str, pd.DataFrame]:
    """Rows of each table whose text (any column) contains any term, case-insensitive."""
    terms = [t.strip().lower() for t in terms if t.strip()]
    if not terms:
        return {}
    hits = {}
    for name, df in frames.items():
        text = df.apply(
            lambda row: " ".join(str(v) for v in row if v is not None).lower(),
            axis=1,
        )
        mask = text.apply(lambda s: any(t in s for t in terms))
        if mask.any():
            hits[name] = df[mask]
    return hits


def _find_in_context(rec: dict) -> None:
    st.markdown("**Find in context**")
    raw = st.text_input(
        "terms (comma-separated; a row counts when it contains any of them)",
        key=f"find_{rec.get('id')}",
        placeholder="e.g. Samsung, primary foundry",
    )
    frames = context_frames(rec)
    if not raw.strip():
        st.caption(
            "Type the fact the answer needed. Zero hits → it never reached the "
            "model (retrieval). Hits but a wrong answer → reasoning."
        )
        return
    hits = find_hits(frames, raw.split(","))
    if not hits:
        st.error("0 context rows mention these terms → retrieval miss candidate")
        return
    total = sum(len(df) for df in hits.values())
    st.success(
        f"{total} context row(s) mention them: "
        + ", ".join(f"{name} {len(df)}" for name, df in hits.items())
        + " → the fact reached the model; a wrong answer is a reasoning miss"
    )
    for name, df in hits.items():
        st.caption(f"{name} — {len(df)} hit(s)")
        st.dataframe(df, hide_index=True, width="stretch")


def _context_tables(rec: dict) -> None:
    frames = context_frames(rec)
    summary = rec.get("context_summary") or {}
    st.markdown("**Context tables the model was shown**")
    if not frames:
        st.caption("(no context recorded)")
        return
    tabs = st.tabs([f"{name} ({len(df)})" for name, df in frames.items()])
    for tab, (name, df) in zip(tabs, frames.items(), strict=True):
        with tab:
            counts = summary.get(name) or {}
            if counts and counts.get("in_context") != counts.get("rows"):
                st.caption(
                    f"{counts['in_context']} of {counts['rows']} rows fit the prompt; "
                    "`in_context: false` rows were retrieved but trimmed by the token limit"
                )
            st.dataframe(df, hide_index=True, width="stretch")


def _global_blocks(rec: dict) -> None:
    mp = rec.get("map")
    if not mp:
        return
    contexts = mp.get("contexts") or []
    responses = mp.get("responses") or []
    with st.expander(
        f"global search — {len(contexts)} map batch(es) and their key points",
        expanded=False,
    ):
        for i, ctx in enumerate(contexts):
            st.markdown(f"**batch {i + 1}**")
            resp = responses[i] if i < len(responses) else None
            if isinstance(resp, list) and resp:
                st.dataframe(pd.DataFrame(resp), hide_index=True, width="stretch")
            elif resp:
                st.write(resp)
            else:
                st.caption("(no key points returned for this batch)")
            st.text_area(
                f"batch {i + 1} report text",
                str(ctx),
                height=160,
                key=f"map_{rec.get('id')}_{i}",
            )
        if rec.get("reduce_context"):
            st.markdown("**reduce context** (the ranked points the final call saw)")
            st.text(str(rec["reduce_context"]))
