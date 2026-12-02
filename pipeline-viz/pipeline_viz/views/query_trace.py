"""Query-trace view: the retrieval path of a stored query, as tables + Sankey.

Reads pipeline_trace/query_traces.jsonl written by capture/query_capture.py
(retrieval-only: context builders run, synthesis LLM skipped). Global-search
traces carry report-level provenance only — that gap is labeled, not hidden.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pipeline_viz import selection, theme

if TYPE_CHECKING:
    from pipeline_viz.loaders import IndexData, TraceData


def render(ix: IndexData, trace: TraceData) -> None:
    st.subheader("Query trace")
    if not trace.has("query_traces"):
        st.info(
            "No stored query traces for this index.\n\n"
            "Record one (retrieval-only — embeds the query, never calls a completion):\n\n"
            f"```\nuv run --no-sync python pipeline-viz/capture/query_capture.py \\\n"
            f'    --index {ix.root} --method local --query "your question"\n```'
        )
        return

    qt = trace.query_traces
    labels = [
        f"[{r.get('method', '?')}] {str(r.get('query', ''))[:70]}"
        for _, r in qt.iterrows()
    ]
    pick = st.selectbox(
        "stored trace", range(len(labels)), format_func=lambda i: labels[i]
    )
    t = qt.iloc[pick]

    method = t.get("method", "?")
    st.markdown(f"**{t.get('query', '')}**")
    st.caption(f"method: {method} · captured: {t.get('created', '?')}")
    note = t.get("provenance_note")
    if note:
        st.warning(note)

    seeds = t.get("seeds") or []
    chunks = t.get("text_unit_ids") or []
    ents = t.get("entity_titles") or []
    reports = t.get("reports") or []

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Seed hits", len(seeds))
    c2.metric("Context entities", len(ents))
    c3.metric("Context chunks", len(chunks))
    c4.metric("Context reports", len(reports))

    if seeds:
        st.markdown("**Seeds** (vector hits that started retrieval)")
        st.dataframe(pd.DataFrame(seeds), hide_index=True, width="stretch")

    _sankey(t, ix)

    sel = set(selection.get())
    if sel:
        hit = sel & set(chunks)
        st.markdown(
            f"**Current selection:** {len(hit)}/{len(sel)} selected chunk(s) present in "
            f"this query's context" + (" ✓" if hit else " ✗")
        )

    if chunks:
        tus = ix.text_units.set_index("id")
        rows = [
            {
                "#": tus.loc[c]["human_readable_id"],
                "preview": str(tus.loc[c]["text"])[:100],
                "selected": "●" if c in sel else "",
            }
            for c in chunks
            if c in tus.index
        ]
        st.markdown("**Context chunks** (● = in your current selection)")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if reports:
        st.markdown("**Context reports**")
        st.dataframe(pd.DataFrame(reports), hide_index=True, width="stretch")


def _sankey(t: pd.Series, ix: IndexData) -> None:
    """query → seeds → {entities} → {chunks, reports}; width = item counts."""
    seeds = t.get("seeds") or []
    chunks = t.get("text_unit_ids") or []
    ents = t.get("entity_titles") or []
    reports = t.get("reports") or []

    nodes = ["query"]
    links_s, links_t, links_v = [], [], []

    def add(name: str) -> int:
        nodes.append(name)
        return len(nodes) - 1

    prev = 0
    if seeds:
        i = add(f"seed entities ({len(seeds)})")
        links_s.append(prev)
        links_t.append(i)
        links_v.append(len(seeds))
        prev = i
    if ents:
        i = add(f"context entities ({len(ents)})")
        links_s.append(prev)
        links_t.append(i)
        links_v.append(len(ents))
        prev = i
    if chunks:
        i = add(f"context chunks ({len(chunks)})")
        links_s.append(prev)
        links_t.append(i)
        links_v.append(len(chunks))
    if reports:
        i = add(f"context reports ({len(reports)})")
        links_s.append(prev)
        links_t.append(i)
        links_v.append(len(reports))
    if len(nodes) == 1:
        return

    fig = go.Figure(
        go.Sankey(
            node={
                "label": nodes,
                "color": [
                    theme.ORDINAL_BLUE[min(k, len(theme.ORDINAL_BLUE) - 1)]
                    for k in range(len(nodes))
                ],
                "pad": 18,
                "thickness": 14,
                "line": {"color": theme.SURFACE, "width": 1},
            },
            link={
                "source": links_s,
                "target": links_t,
                "value": links_v,
                "color": "rgba(42,120,214,0.25)",
            },
        )
    )
    fig.update_layout(
        **theme.plotly_layout(height=260, margin={"l": 10, "r": 10, "t": 10, "b": 10})
    )
    st.plotly_chart(fig, width="stretch")
