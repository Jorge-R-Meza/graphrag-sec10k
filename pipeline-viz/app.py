"""GraphRAG Pipeline Lineage Visualizer.

Follow a chunk (or group of chunks) from ingest through chunking, embedding,
extraction, summarization, graph, communities, and reports, to query retrieval.
Reads GraphRAG index dirs (parquet + lancedb) plus the optional pipeline_trace/
sidecar written by capture/run_capture.py. Strictly read-only.

Run:  streamlit run app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from pipeline_viz import loaders, selection
from pipeline_viz.lineage import Lineage
from pipeline_viz.projections import project_2d, to_matrix
from pipeline_viz.views import chunk_follow, overview, query_runs, query_trace

st.set_page_config(
    page_title="GraphRAG Pipeline Lineage", layout="wide", page_icon="🔀"
)

# This app lives inside the graphrag repo (pipeline-viz/ next to my-project/):
# by default it scans the my-project workspace, whose output/ is THE index and
# whose output_live/ + reference/ are the other built graphs, plus every
# sibling workspace (my-project-<name>/: the same layout over another corpus).
# Override with GRAPHRAG_VIZ_ROOTS (":"-separated) or the sidebar field.
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOTS = os.environ.get(
    "GRAPHRAG_VIZ_ROOTS",
    ":".join(str(p) for p in sorted(REPO_ROOT.glob("my-project*")) if p.is_dir()),
)


# --------------------------------------------------------------------------- #
# Cached loaders (streamlit layer; pipeline_viz stays pure)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="loading index…")
def _index(index_dir: str) -> loaders.IndexData:
    return loaders.load_index(index_dir)


@st.cache_resource(show_spinner=False)
def _lineage(index_dir: str) -> Lineage:
    return Lineage(_index(index_dir))


@st.cache_resource(show_spinner=False)
def _query_run_cached(run_dir: str, _signature: tuple) -> loaders.QueryRunData:
    return loaders.load_query_run(run_dir)


def _query_run(run_dir: str) -> loaders.QueryRunData:
    """A run folder, re-read only when a file in it changes: hop records carry
    every prompt (100-200 KB each) and streamlit reruns the page on every
    click, so an uncached loader would re-parse the folder per widget."""
    return _query_run_cached(run_dir, loaders.query_run_signature(run_dir))


@st.cache_data(show_spinner="loading vectors…")
def _vectors(index_dir: str, table: str):
    return loaders.load_vectors(index_dir, table)


@st.cache_data(show_spinner="projecting…")
def _projection(index_dir: str, table: str, method: str):
    vec = _vectors(index_dir, table)
    if vec.empty:
        return None
    try:
        return project_2d(to_matrix(vec["vector"]), method=method)
    except Exception:
        return None


@st.cache_data(ttl=30, show_spinner=False)
def _trace(index_dir: str) -> loaders.TraceData:
    # short TTL: the capture harness may be writing the sidecar while we browse
    return loaders.load_trace(index_dir)


@st.cache_data(show_spinner=False)
def _embedding_counts(index_dir: str) -> dict[str, int]:
    out = {}
    for t in loaders.list_embedding_tables(index_dir):
        df = _vectors(index_dir, t)
        if not df.empty:
            out[t] = len(df)
    return out


# --------------------------------------------------------------------------- #
# Sidebar: index picker + navigation
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.title("🔀 Pipeline lineage")
    roots_text = st.text_input("index roots (:-separated)", DEFAULT_ROOTS)
    roots = [r for r in roots_text.split(":") if r.strip()]
    indexes = loaders.discover_indexes(roots)
    if not indexes:
        st.error("No index dirs (text_units.parquet) found under these roots.")
        st.stop()

    labels = loaders.label_indexes(indexes, roots)
    # A radio doubles as the output / output_sample toggle: the production
    # index first, the chunk-limited sample second, other graphs after.
    _RANK = {"output": 0, "output_sample": 1}
    indexes = sorted(indexes, key=lambda p: (_RANK.get(p.name, 2), str(p)))
    pick = st.radio(
        "index",
        [str(p) for p in indexes],
        index=0,
        format_func=lambda p: labels.get(p, p),
    )

    view = st.radio("view", ["Overview", "Follow chunks", "Query trace", "Query runs"])
    st.caption(selection.summary(Path(pick).name))
    run_dirs = loaders.list_query_runs(pick)
    if run_dirs:
        st.success(f"query runs ✓ ({len(run_dirs)} run folder(s))")
    else:
        st.caption("no query_runs/ yet — ask a question through the hop engine")
    trace_data = _trace(pick)
    if trace_data.exists:
        cov = trace_data.manifest.get("coverage", {})
        st.success(
            f"trace sidecar ✓ ({len(trace_data.extraction)} extraction records)"
            + (
                f" · coverage {cov.get('explained', '?')}/{cov.get('expected', '?')}"
                if cov
                else ""
            )
        )
    else:
        st.caption(
            "no pipeline_trace/ sidecar — panels 4/5/8/9 show final artifacts only"
        )
    if st.button("↻ reload data"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

ix = _index(pick)
lin = _lineage(pick)

_cons = loaders.consistency(ix)
if not _cons.get("ok", True):
    bad = {
        k: v for k, v in _cons.items() if k != "ok" and v["found"] != v["referenced"]
    }
    st.warning(
        "**Stale downstream tables** — "
        + "; ".join(
            f"{k}: {v['found']}/{v['referenced']} resolve" for k, v in bad.items()
        )
        + ". The upstream tables were rebuilt after these were written (finalize "
        "regenerates ids), so community / report joins come back empty. Resume the "
        "downstream workflows (create_communities → create_final_text_units → "
        "create_community_reports → generate_text_embeddings) to repair."
    )

if view == "Overview":
    overview.render(ix, _embedding_counts(pick))
elif view == "Follow chunks":
    chunk_follow.render(ix, lin, trace_data, _vectors, _projection)
elif view == "Query runs":
    # Cached by the folder's file signature: a batch appending qNNN.json files
    # while it runs still shows the new ones on reload.
    query_runs.render(ix, run_dirs, _query_run)
else:
    query_trace.render(ix, trace_data)
