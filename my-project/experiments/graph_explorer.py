"""GraphRAG index explorer — linked graph / embedding / Leiden-community views.

A single-file Streamlit app that renders a GraphRAG index three ways against the
same node set, colored by the Leiden community at a chosen hierarchy level:

  * Embedding layout  — entity_description vectors projected to 2D (the view no
                        off-the-shelf graph tool gives you). If two nodes sit
                        together here but in different graph clusters, that gap is
                        your cross-doc contamination signal.
  * Graph layout      — force-directed topology from relationships.parquet.
  * Community slider  — recolor by Leiden level 0..N using communities.parquet.

Pick a node to see its description and its community report side-by-side.

Run:
    uv run --no-sync streamlit run experiments/graph_explorer.py
    # from the my-project/ directory

Deps: streamlit + plotly are required. Embedding projection uses umap-learn if
present, else falls back to sklearn PCA/TSNE (already installed). Install the two
missing pieces without touching the rest of the env:
    uv pip install streamlit plotly          # + optionally: umap-learn
"""

from __future__ import annotations

import colorsys
from pathlib import Path

import lancedb
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# my-project/ root (parent of experiments/)
ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- #
# Index discovery + loading
# --------------------------------------------------------------------------- #
def find_indices() -> list[Path]:
    """Any dir under my-project/ holding entities.parquet + a lancedb store."""
    out = []
    for base in [ROOT, ROOT / "experiments"]:
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            if (d / "entities.parquet").exists() and (d / "lancedb").is_dir():
                out.append(d)
    return out


@st.cache_data(show_spinner=False)
def load_tables(index_dir: str) -> dict:
    d = Path(index_dir)
    entities = pd.read_parquet(d / "entities.parquet")
    rels = pd.read_parquet(d / "relationships.parquet")
    comms = pd.read_parquet(d / "communities.parquet")
    reports = (
        pd.read_parquet(d / "community_reports.parquet")
        if (d / "community_reports.parquet").exists()
        else pd.DataFrame()
    )
    return {
        "entities": entities,
        "relationships": rels,
        "communities": comms,
        "reports": reports,
    }


@st.cache_data(show_spinner=False)
def load_vectors(index_dir: str) -> pd.DataFrame:
    """id -> vector from the entity_description lancedb table."""
    tbl = lancedb.connect(str(Path(index_dir) / "lancedb")).open_table(
        "entity_description"
    )
    df = tbl.to_pandas()[["id", "vector"]]
    return df


# --------------------------------------------------------------------------- #
# Community-at-level mapping (the Leiden hierarchy)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def community_at_level(index_dir: str, level: int) -> dict[str, int]:
    """entity_id -> community id, for the chosen Leiden level."""
    comms = load_tables(index_dir)["communities"]
    sub = comms[comms["level"] == level]
    mapping: dict[str, int] = {}
    for _, row in sub.iterrows():
        for eid in row["entity_ids"]:
            mapping[eid] = int(row["community"])
    return mapping


# --------------------------------------------------------------------------- #
# 2D projections
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=True)
def project_embeddings(index_dir: str, method: str) -> pd.DataFrame:
    """Return id, x, y for entities that have description embeddings."""
    vecs = load_vectors(index_dir)
    X = np.vstack(vecs["vector"].to_numpy())
    if method == "UMAP":
        try:
            import umap  # noqa: PLC0415

            xy = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(X)
        except Exception:  # umap missing / build issue -> PCA
            method = "PCA"
    if method == "PCA":
        from sklearn.decomposition import PCA  # noqa: PLC0415

        xy = PCA(n_components=2, random_state=42).fit_transform(X)
    elif method == "t-SNE":
        from sklearn.manifold import TSNE  # noqa: PLC0415

        xy = TSNE(n_components=2, init="pca", random_state=42).fit_transform(X)
    return pd.DataFrame({"id": vecs["id"].to_numpy(), "x": xy[:, 0], "y": xy[:, 1]})


@st.cache_data(show_spinner=True)
def project_graph(index_dir: str, min_degree: int) -> pd.DataFrame:
    """Force-directed layout from relationships. id -> x, y."""
    t = load_tables(index_dir)
    entities, rels = t["entities"], t["relationships"]
    title2id = dict(zip(entities["title"], entities["id"], strict=False))
    keep = set(entities.loc[entities["degree"] >= min_degree, "id"])
    G = nx.Graph()
    G.add_nodes_from(keep)
    for _, r in rels.iterrows():
        s, tg = title2id.get(r["source"]), title2id.get(r["target"])
        if s in keep and tg in keep:
            G.add_edge(s, tg, weight=float(r.get("weight", 1.0)))
    pos = nx.spring_layout(G, k=None, iterations=50, seed=42)
    return pd.DataFrame(
        {"id": list(pos.keys()),
         "x": [p[0] for p in pos.values()],
         "y": [p[1] for p in pos.values()]}
    )


# --------------------------------------------------------------------------- #
# Color palette for communities
# --------------------------------------------------------------------------- #
def palette(n: int) -> list[str]:
    out = []
    for i in range(max(n, 1)):
        r, g, b = colorsys.hsv_to_rgb((i * 0.618033988749895) % 1.0, 0.62, 0.92)
        out.append(f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}")
    return out


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="GraphRAG Explorer", layout="wide")
st.title("GraphRAG index explorer")

indices = find_indices()
if not indices:
    st.error(f"No indices found under {ROOT} (need entities.parquet + lancedb/).")
    st.stop()

labels = [str(p.relative_to(ROOT)) for p in indices]
default = labels.index("experiments/sec10k_pred") if "experiments/sec10k_pred" in labels else 0

with st.sidebar:
    st.header("Index")
    idx_label = st.selectbox("Index", labels, index=default)
    index_dir = str(ROOT / idx_label)

    tabs = load_tables(index_dir)
    entities, rels, comms, reports = (
        tabs["entities"], tabs["relationships"], tabs["communities"], tabs["reports"]
    )
    levels = sorted(comms["level"].unique().tolist())

    st.header("View")
    layout = st.radio("Layout", ["Embedding", "Graph (force)"], index=0)
    proj = st.selectbox("Embedding projection", ["PCA", "UMAP", "t-SNE"], index=0,
                        help="PCA is instant. UMAP needs umap-learn; falls back to PCA if absent.")
    color_by = st.selectbox("Color by", ["Community", "Type", "Degree"], index=0)
    level = st.select_slider("Leiden level", options=levels, value=levels[0])
    min_degree = st.slider("Min degree filter", 0, int(entities["degree"].max()), 0)
    show_edges = st.checkbox("Show edges", value=(layout == "Graph (force)"))

st.caption(
    f"**{idx_label}** — {len(entities)} entities · {len(rels)} relationships · "
    f"{len(comms)} communities across levels {levels}"
)

# --- assemble node frame -------------------------------------------------- #
nodes = entities.copy()
comm_map = community_at_level(index_dir, int(level))
nodes["community"] = nodes["id"].map(comm_map).fillna(-1).astype(int)

if layout == "Embedding":
    coords = project_embeddings(index_dir, proj)
else:
    coords = project_graph(index_dir, min_degree)
nodes = nodes.merge(coords, on="id", how="inner")
nodes = nodes[nodes["degree"] >= min_degree]

if nodes.empty:
    st.warning("No nodes match the current filters.")
    st.stop()

# --- colors --------------------------------------------------------------- #
if color_by == "Community":
    uniq = sorted(nodes["community"].unique())
    cmap = {c: col for c, col in zip(uniq, palette(len(uniq)), strict=False)}
    node_color = nodes["community"].map(cmap)
    cbar = None
elif color_by == "Type":
    uniq = sorted(nodes["type"].fillna("").unique())
    cmap = {c: col for c, col in zip(uniq, palette(len(uniq)), strict=False)}
    node_color = nodes["type"].fillna("").map(cmap)
    cbar = None
else:  # Degree
    node_color = nodes["degree"]
    cbar = dict(title="degree")

# --- figure --------------------------------------------------------------- #
fig = go.Figure()

if show_edges:
    pos = dict(zip(nodes["id"], zip(nodes["x"], nodes["y"], strict=False), strict=False))
    title2id = dict(zip(entities["title"], entities["id"], strict=False))
    ex, ey = [], []
    for _, r in rels.iterrows():
        s, tg = title2id.get(r["source"]), title2id.get(r["target"])
        if s in pos and tg in pos:
            ex += [pos[s][0], pos[tg][0], None]
            ey += [pos[s][1], pos[tg][1], None]
    fig.add_trace(go.Scattergl(
        x=ex, y=ey, mode="lines",
        line=dict(width=0.4, color="rgba(140,140,140,0.28)"),
        hoverinfo="skip", showlegend=False))

sizes = 6 + 14 * (nodes["degree"] / max(nodes["degree"].max(), 1))
fig.add_trace(go.Scattergl(
    x=nodes["x"], y=nodes["y"], mode="markers",
    marker=dict(size=sizes, color=node_color,
                colorscale="Viridis" if cbar else None,
                colorbar=cbar, line=dict(width=0.3, color="rgba(0,0,0,0.4)")),
    text=nodes["title"], customdata=nodes["id"],
    hovertemplate="<b>%{text}</b><br>"
                  + "type=%{customdata}<extra></extra>",
    showlegend=False))

fig.update_layout(
    height=760, margin=dict(l=0, r=0, t=10, b=0),
    xaxis=dict(visible=False), yaxis=dict(visible=False),
    plot_bgcolor="rgba(0,0,0,0)", dragmode="pan")

col_graph, col_detail = st.columns([3, 1.15])

with col_graph:
    event = st.plotly_chart(
        fig, use_container_width=True, on_select="rerun",
        selection_mode="points", key="graph")

# --- detail panel --------------------------------------------------------- #
with col_detail:
    st.subheader("Inspect")
    picked_id = None
    try:
        pts = event.selection["points"] if event and event.selection else []
        if pts:
            picked_id = pts[0]["customdata"]
    except Exception:
        pts = []
    # reliable fallback: searchable selectbox
    name = st.selectbox(
        "Entity", ["—"] + sorted(nodes["title"].tolist()),
        index=0, key="entity_pick")
    if name != "—":
        picked_id = nodes.loc[nodes["title"] == name, "id"].iloc[0]

    if picked_id is not None:
        e = entities.loc[entities["id"] == picked_id].iloc[0]
        cid = comm_map.get(picked_id, -1)
        st.markdown(f"### {e['title']}")
        st.caption(f"type: {e.get('type','?')} · degree: {e['degree']} · "
                   f"community(L{level}): {cid}")
        st.markdown("**Description**")
        st.write(e.get("description", "") or "_none_")
        if not reports.empty and cid != -1:
            rep = reports[(reports["community"] == cid) & (reports["level"] == level)]
            if not rep.empty:
                r = rep.iloc[0]
                st.markdown("---")
                st.markdown(f"**Community report — {r.get('title','')}**")
                st.caption(f"rank: {r.get('rank','?')}")
                with st.expander("Summary", expanded=True):
                    st.write(r.get("summary", ""))
                with st.expander("Full content"):
                    st.write(r.get("full_content", ""))
    else:
        st.info("Click a node or pick an entity to see its description + "
                "community report.")
