"""Overview: stage cards, workflow timings, corpus-level flow Sankey."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pipeline_viz import theme
from pipeline_viz.loaders import IndexData, as_list

# Standard-pipeline display order for the timing chart
_WORKFLOW_ORDER = [
    "load_input_documents",
    "create_base_text_units",
    "create_final_documents",
    "extract_graph",
    "resolve_entity_aliases",
    "finalize_graph",
    "extract_covariates",
    "create_communities",
    "create_final_text_units",
    "create_community_reports",
    "generate_text_embeddings",
]


def render(ix: IndexData, embedding_counts: dict[str, int]) -> None:
    st.subheader("Pipeline overview")
    st.caption(f"Index: `{ix.root}`")

    _stage_cards(ix, embedding_counts)
    st.divider()

    c1, c2 = st.columns([3, 2])
    with c1:
        _flow_sankey(ix)
    with c2:
        _timings(ix)


def _stage_cards(ix: IndexData, embedding_counts: dict[str, int]) -> None:
    tus = ix.text_units
    total_tokens = (
        int(tus["n_tokens"].fillna(0).sum())
        if ix.has("text_units") and "n_tokens" in tus.columns
        else 0
    )
    levels = ix.communities["level"].nunique() if ix.has("communities") else 0

    row1 = st.columns(4)
    row1[0].metric("Documents", len(ix.documents))
    row1[1].metric("Chunks", len(tus), f"{total_tokens:,} tokens", delta_color="off")
    row1[2].metric("Entities", len(ix.entities))
    row1[3].metric("Relationships", len(ix.relationships))
    row2 = st.columns(4)
    row2[0].metric("Claims", len(ix.covariates) if ix.has("covariates") else 0)
    row2[1].metric(
        "Communities", len(ix.communities), f"{levels} levels", delta_color="off"
    )
    row2[2].metric("Reports", len(ix.community_reports))
    emb = (
        " · ".join(f"{k.split('_')[0]} {v:,}" for k, v in embedding_counts.items())
        or "none"
    )
    row2[3].metric("Embeddings", sum(embedding_counts.values()), emb, delta_color="off")


def _flow_sankey(ix: IndexData) -> None:
    """Stage-level flow: link width = number of provenance links between stages."""
    st.markdown("**Data flow** — link width = provenance links")

    def _link_sum(df, col):
        if df.empty or col not in df.columns:
            return 0
        return int(df[col].apply(lambda lst: len(as_list(lst))).sum())

    n_doc_chunk = len(ix.text_units)
    n_chunk_ent = _link_sum(ix.entities, "text_unit_ids")
    n_chunk_rel = _link_sum(ix.relationships, "text_unit_ids")
    n_ent_comm = _link_sum(ix.communities, "entity_ids")
    n_comm_rep = len(ix.community_reports)
    if not any([n_doc_chunk, n_chunk_ent, n_ent_comm]):
        st.info("No lineage links found in this index.")
        return

    labels = [
        "documents",
        "chunks",
        "entities",
        "relationships",
        "communities",
        "reports",
    ]
    node_colors = [theme.ORDINAL_BLUE[i] for i in (0, 1, 2, 2, 4, 5)]
    links = {
        "source": [0, 1, 1, 2, 4],
        "target": [1, 2, 3, 4, 5],
        "value": [
            max(n, 1)
            for n in (n_doc_chunk, n_chunk_ent, n_chunk_rel, n_ent_comm, n_comm_rep)
        ],
        "color": "rgba(42,120,214,0.25)",
    }
    fig = go.Figure(
        go.Sankey(
            node={
                "label": labels,
                "color": node_colors,
                "pad": 18,
                "thickness": 14,
                "line": {"color": theme.SURFACE, "width": 1},
            },
            link=links,
        )
    )
    fig.update_layout(
        **theme.plotly_layout(height=320, margin={"l": 10, "r": 10, "t": 10, "b": 10})
    )
    st.plotly_chart(fig, width="stretch")


def _timings(ix: IndexData) -> None:
    st.markdown("**Workflow runtime** (stats.json)")
    wf = ix.stats.get("workflows", {})
    if not wf:
        st.caption("No stats.json in this index.")
        return
    rows = [
        {"workflow": name, "seconds": data.get("overall", 0.0)}
        for name, data in wf.items()
    ]
    df = pd.DataFrame(rows)
    order = [w for w in _WORKFLOW_ORDER if w in set(df["workflow"])]
    order += [w for w in df["workflow"] if w not in order]  # any custom workflows
    df = df.set_index("workflow").loc[order].reset_index()

    fig = go.Figure(
        go.Bar(
            x=df["seconds"],
            y=df["workflow"],
            orientation="h",
            marker={"color": theme.SEQ_BLUE[4]},
            width=0.55,
            text=[f"{s:,.1f}s" for s in df["seconds"]],
            textposition="outside",
            textfont={"color": theme.INK_2, "size": 11},
            hovertemplate="%{y}: %{x:,.1f}s<extra></extra>",
        )
    )
    fig.update_layout(
        **theme.plotly_layout(
            height=max(280, 26 * len(df) + 60),
            xaxis={"gridcolor": theme.GRID, "title": "seconds"},
            yaxis={"autorange": "reversed", "gridcolor": theme.SURFACE},
        )
    )
    st.plotly_chart(fig, width="stretch")
    total = ix.stats.get("total_runtime")
    if total:
        st.caption(f"Total runtime: {total:,.1f}s")
