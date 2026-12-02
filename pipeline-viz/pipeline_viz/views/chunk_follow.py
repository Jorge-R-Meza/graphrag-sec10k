"""Follow a chunk (or group) across every pipeline stage.

Selection at top; then one panel per stage, ingest -> query. Panels marked
(trace) show raw LLM intermediates when the pipeline_trace/ sidecar exists and
degrade to final-artifact detail when it doesn't.
"""

from __future__ import annotations

import html
import re
from collections import defaultdict
from collections.abc import Callable

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pipeline_viz import selection, theme
from pipeline_viz.lineage import (
    ChunkLineage,
    Lineage,
    approx_chunk_spans,
    overlap_regions,
)
from pipeline_viz.loaders import IndexData, TraceData, as_list
from pipeline_viz.projections import nearest_neighbors

_PREVIEW = 90
_MAX_TEXT_PANELS = 5
_CAPTURE_HINT = (
    "Run the capture harness to see raw LLM intermediates here:\n"
    "`uv run --no-sync python <viz-repo>/capture/run_capture.py --index {root}`"
)


def render(
    ix: IndexData, lin: Lineage, trace: TraceData, vec_loader, proj_loader
) -> None:
    _inject_dialog_css()
    st.subheader("Follow chunks")
    _selector(ix, lin)

    sel = selection.get()
    if not sel:
        st.info("Select one or more chunks above to trace them through the pipeline.")
        return

    cl = lin.for_chunks(sel)
    _stage_strip(cl)
    _consistency_badge(lin, sel)

    _panel_ingest(ix, lin, cl, trace)
    _panel_chunk(ix, lin, cl)
    _panel_embed(ix, cl, vec_loader, proj_loader)
    _panel_extract(cl, trace, ix)
    _panel_summarize(cl, trace, ix)
    _panel_graph(cl)
    _panel_communities(ix, cl)
    _panel_reports(cl, trace)
    _panel_query(cl, trace, ix)


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
def _selector(ix: IndexData, lin: Lineage) -> None:
    tus, docs = ix.text_units, ix.documents
    if tus.empty:
        st.error("No text_units.parquet in this index.")
        st.stop()

    c1, c2 = st.columns([2, 3])
    doc_titles = (
        dict(zip(docs["id"], docs["title"], strict=False)) if not docs.empty else {}
    )
    doc_opts = ["(all documents)"] + [
        doc_titles.get(d, d) for d in tus["document_id"].unique()
    ]
    with c1:
        doc_pick = st.selectbox("Document", doc_opts)
    with c2:
        query = st.text_input(
            "Search chunk text", placeholder="substring, case-insensitive"
        )

    view = tus
    if doc_pick != "(all documents)":
        did = next((k for k, v in doc_titles.items() if v == doc_pick), doc_pick)
        view = view[view["document_id"] == did]
        order = lin.doc_chunk_order.get(did)
        if order:
            view = (
                view
                .set_index("id")
                .reindex([c for c in order if c in set(view["id"])])
                .reset_index()
            )
    if query:
        view = view[view["text"].str.contains(re.escape(query), case=False, na=False)]

    table = pd.DataFrame({
        "#": view["human_readable_id"].to_numpy(),
        "preview": view["text"]
        .astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.slice(0, _PREVIEW),
        "tokens": view["n_tokens"].to_numpy() if "n_tokens" in view.columns else pd.NA,
        "ents": [len(lin.chunk_entities.get(c, [])) for c in view["id"]],
        "rels": [len(lin.chunk_relationships.get(c, [])) for c in view["id"]],
    })
    event = st.dataframe(
        table,
        hide_index=True,
        on_select="rerun",
        selection_mode="multi-row",
        height=min(300, 40 + 35 * len(table)),
        width="stretch",
    )
    ids = view["id"].to_numpy()
    picked = (
        [ids[i] for i in event.selection.rows] if event and event.selection.rows else []
    )

    b1, b2, b3, _ = st.columns([1.2, 1.2, 1, 4])
    if b1.button(f"Select all shown ({len(view)})"):
        selection.set_(list(ids))
        st.rerun()
    if b2.button("Clear selection"):
        selection.clear()
        st.rerun()
    if picked:
        selection.set_(list(picked))
    b3.caption(selection.summary(ix.name))


def _stage_strip(cl: ChunkLineage) -> None:
    counts = cl.stage_counts
    cols = st.columns(len(counts))
    for col, (stage, n) in zip(cols, counts.items(), strict=False):
        col.metric(stage.capitalize(), n)


def _consistency_badge(lin: Lineage, sel: list[str]) -> None:
    bad = [c for c in sel if not lin.verify_chunk(c)["ok"]]
    if bad:
        st.warning(
            f"⚠ provenance mismatch on {len(bad)} chunk(s): text_units reverse "
            f"columns disagree with entities/relationships text_unit_ids. "
            f"First: `{bad[0][:16]}…`"
        )


# --------------------------------------------------------------------------- #
# Description tables — full text, click a row to open it full screen
# --------------------------------------------------------------------------- #
def _inject_dialog_css() -> None:
    """Widen the st.dialog modal to near-fullscreen (native widths cap at 'large')."""
    if st.session_state.get("_dialog_css_injected"):
        return
    st.session_state["_dialog_css_injected"] = True
    st.markdown(
        "<style>"
        'div[data-testid="stDialog"] div[role="dialog"] {'
        "width: 92vw !important; max-width: 92vw !important; height: 88vh !important;"
        "}"
        'div[data-testid="stDialog"] div[role="dialog"] > div {'
        "height: 100%; overflow-y: auto;"
        "}"
        "</style>",
        unsafe_allow_html=True,
    )


@st.dialog("Description", width="large")
def _description_dialog(heading: str, text: str) -> None:
    st.markdown(f"### {heading}")
    st.write(text)


def _table_with_description(
    df: pd.DataFrame,
    heading: Callable[[pd.Series], str],
    desc_col: str = "description",
    key: str = "table",
) -> None:
    """Render df with description untruncated; click a row to open it full screen."""
    event = st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        key=key,
        column_config={desc_col: st.column_config.TextColumn(width="large")},
    )
    rows = event.selection.rows if event else []
    shown_key = f"{key}_shown_for"
    if not rows:
        st.session_state.pop(shown_key, None)
        return
    row = df.iloc[rows[0]]
    sig = (rows[0], heading(row))
    if st.session_state.get(shown_key) != sig:
        st.session_state[shown_key] = sig
        _description_dialog(heading(row), str(row[desc_col]))


# --------------------------------------------------------------------------- #
# 1. Ingest & position
# --------------------------------------------------------------------------- #
def _panel_ingest(
    ix: IndexData, lin: Lineage, cl: ChunkLineage, trace: TraceData
) -> None:
    with st.expander("1 · Ingest — document & chunk position", expanded=False):
        docs = ix.documents
        if cl.chunks.empty or docs.empty:
            st.caption("No document metadata available.")
            return
        for did in cl.chunks["document_id"].unique():
            drow = docs[docs["id"] == did]
            if drow.empty:
                continue
            drow = drow.iloc[0]
            st.markdown(
                f"**{drow.get('title', did)}** — "
                f"{len(lin.doc_chunk_order.get(did, []))} chunks, "
                f"created {drow.get('creation_date', '?')}"
            )
            _position_strip(ix, lin, did, set(cl.chunk_ids), trace)


def _position_strip(
    ix: IndexData, lin: Lineage, doc_id: str, sel: set[str], trace: TraceData
) -> None:
    """Chunks of one doc as segments along its char axis; selection in orange."""
    docs, tus = ix.documents, ix.text_units
    doc_text = docs.loc[docs["id"] == doc_id, "text"].iloc[0]
    order = lin.doc_chunk_order.get(doc_id) or list(
        tus.loc[tus["document_id"] == doc_id, "id"]
    )
    texts = dict(zip(tus["id"], tus["text"], strict=False))

    # exact offsets from the capture sidecar when present, else substring search
    spans = None
    if trace.has("chunks") and {"chunk_id", "char_start", "char_end"} <= set(
        trace.chunks.columns
    ):
        tc = trace.chunks[trace.chunks["chunk_id"].isin(order)]
        if not tc.empty:
            by_id = tc.set_index("chunk_id")
            spans = [
                (
                    c,
                    int(by_id.loc[c, "char_start"]),
                    int(by_id.loc[c, "char_end"]),
                    True,
                )
                for c in order
                if c in by_id.index
            ]
    if spans is None:
        approx = approx_chunk_spans(doc_text, [(c, texts.get(c, "")) for c in order])
        spans = [(s.chunk_id, s.start, s.end, s.found) for s in approx]
        st.caption(
            "char offsets: substring-derived (approximate); run capture for exact token-window offsets"
        )

    found = [s for s in spans if s[3]]
    missing = len(spans) - len(found)
    if not found:
        st.caption(
            "chunk text not found verbatim in document (stripped whitespace?) — no position strip"
        )
        return

    fig = go.Figure()
    hr = dict(zip(tus["id"], tus["human_readable_id"], strict=False))
    for cid, start, end, _ in found:
        is_sel = cid in sel
        fig.add_trace(
            go.Bar(
                x=[end - start],
                base=[start],
                y=[0],
                orientation="h",
                marker={
                    "color": theme.ORANGE if is_sel else theme.SEQ_BLUE[1],
                    "line": {"color": theme.SURFACE, "width": 1},
                },
                hovertemplate=f"chunk #{hr.get(cid)} · chars {start:,}–{end:,}<extra></extra>",
                width=0.5,
            )
        )
    for a, b in overlap_regions([
        type("S", (), {"chunk_id": c, "start": s, "end": e, "found": f})()
        for c, s, e, f in found
    ]):
        fig.add_vrect(
            x0=a, x1=b, fillcolor=theme.SEQ_BLUE[5], opacity=0.35, line_width=0
        )
    fig.update_layout(
        **theme.plotly_layout(
            height=90,
            barmode="overlay",
            margin={"l": 10, "r": 10, "t": 6, "b": 6},
            xaxis={"title": None, "gridcolor": theme.GRID, "range": [0, len(doc_text)]},
            yaxis={"visible": False},
        )
    )
    st.plotly_chart(fig, width="stretch")
    cap = "orange = selected · blue = other chunks · darker bands = token-overlap re-coverage"
    if missing:
        cap += f" · {missing} chunk(s) not locatable"
    st.caption(cap)


# --------------------------------------------------------------------------- #
# 2. Chunk text
# --------------------------------------------------------------------------- #
def _panel_chunk(ix: IndexData, lin: Lineage, cl: ChunkLineage) -> None:
    with st.expander(
        f"2 · Chunks — text & boundaries ({len(cl.chunk_ids)})", expanded=False
    ):
        tus = ix.text_units
        shown = cl.chunks.head(_MAX_TEXT_PANELS)
        for _, row in shown.iterrows():
            tok = row.get("n_tokens")
            tok_txt = "? " if pd.isna(tok) else f"{int(tok)} "
            st.markdown(
                f"**chunk #{row['human_readable_id']}** · {tok_txt}tokens · "
                f"`{row['id'][:16]}…`"
            )
            order = lin.doc_chunk_order.get(row["document_id"], [])
            pos = order.index(row["id"]) if row["id"] in order else -1
            if pos >= 0:
                nb = []
                if pos > 0:
                    prev_text = tus.loc[tus["id"] == order[pos - 1], "text"]
                    if not prev_text.empty:
                        nb.append(
                            f"overlap w/ prev: {_shared_edge(prev_text.iloc[0], row['text'])} chars"
                        )
                if pos < len(order) - 1:
                    nxt_text = tus.loc[tus["id"] == order[pos + 1], "text"]
                    if not nxt_text.empty:
                        nb.append(
                            f"overlap w/ next: {_shared_edge(row['text'], nxt_text.iloc[0])} chars"
                        )
                st.caption(
                    f"position {pos + 1}/{len(order)} in doc"
                    + (" · " + " · ".join(nb) if nb else "")
                )
            st.text_area(
                "text",
                row["text"],
                height=140,
                key=f"chunktext_{row['id']}",
                label_visibility="collapsed",
            )
        if len(cl.chunks) > _MAX_TEXT_PANELS:
            st.caption(
                f"…{len(cl.chunks) - _MAX_TEXT_PANELS} more selected (showing first {_MAX_TEXT_PANELS})"
            )


def _shared_edge(a: str, b: str) -> int:
    """Length of the longest suffix of a that is a prefix of b (token overlap)."""
    m = min(len(a), len(b))
    for k in range(m, 0, -1):
        if a[-k:] == b[:k]:
            return k
    return 0


# --------------------------------------------------------------------------- #
# 3. Embedding
# --------------------------------------------------------------------------- #
def _panel_embed(ix: IndexData, cl: ChunkLineage, vec_loader, proj_loader) -> None:
    with st.expander("3 · Embedding — chunk vectors & neighbors", expanded=False):
        vec = vec_loader(str(ix.root), "text_unit_text")
        if vec.empty:
            st.caption("No text_unit_text embedding table in lancedb.")
            return
        have = set(vec["id"])
        missing = [c for c in cl.chunk_ids if c not in have]
        st.markdown(
            f"**{len(cl.chunk_ids) - len(missing)}/{len(cl.chunk_ids)}** selected chunks embedded"
            + (f" — ⚠ missing: {len(missing)}" if missing else "")
        )

        nn = nearest_neighbors(vec, cl.chunk_ids, k=10)
        if not nn.empty:
            tus = ix.text_units
            docs = ix.documents
            doc_title = (
                dict(zip(docs["id"], docs["title"], strict=False))
                if not docs.empty
                else {}
            )
            tu = tus.set_index("id")
            sel_docs = set(cl.chunks["document_id"]) if not cl.chunks.empty else set()
            rows = []
            for _, r in nn.iterrows():
                if r["id"] not in tu.index:
                    continue
                t = tu.loc[r["id"]]
                rows.append({
                    "sim": round(float(r["similarity"]), 3),
                    "#": t["human_readable_id"],
                    "preview": re.sub(r"\s+", " ", t["text"])[:_PREVIEW],
                    "doc": doc_title.get(t["document_id"], t["document_id"])[:30],
                    "cross-doc": "←other doc"
                    if t["document_id"] not in sel_docs
                    else "",
                })
            st.markdown("**Nearest chunks** (cosine, vs selection centroid)")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        method = st.radio(
            "projection",
            ["auto", "pca", "umap"],
            horizontal=True,
            key="embed_proj_method",
        )
        xy = proj_loader(str(ix.root), "text_unit_text", method)
        if xy is None:
            st.caption("projection unavailable (umap not installed?)")
            return
        ids = vec["id"].to_numpy()
        sel_mask = pd.Series(ids).isin(set(cl.chunk_ids)).to_numpy()
        tus = ix.text_units.set_index("id")
        doc_of = tus["document_id"].to_dict()
        sel_docs = set(cl.chunks["document_id"]) if not cl.chunks.empty else set()
        same_doc = (
            pd.Series([doc_of.get(i) in sel_docs for i in ids]).to_numpy() & ~sel_mask
        )
        other = ~sel_mask & ~same_doc
        hr_of = tus["human_readable_id"].to_dict()

        fig = go.Figure()
        for mask, color, name, size in [
            (other, theme.LIGHT_GRAY, "other chunks", 6),
            (same_doc, theme.BLUE, "same document", 7),
            (sel_mask, theme.ORANGE, "selected", 11),
        ]:
            if mask.any():
                fig.add_trace(
                    go.Scatter(
                        x=xy[mask, 0],
                        y=xy[mask, 1],
                        mode="markers",
                        name=name,
                        marker={
                            "color": color,
                            "size": size,
                            "line": {"color": theme.SURFACE, "width": 1},
                        },
                        text=[f"chunk #{hr_of.get(i, '?')}" for i in ids[mask]],
                        hovertemplate="%{text}<extra>" + name + "</extra>",
                    )
                )
        fig.update_layout(
            **theme.plotly_layout(
                height=420,
                showlegend=True,
                legend={"orientation": "h", "y": 1.08},
                xaxis={"visible": False},
                yaxis={"visible": False},
            )
        )
        st.plotly_chart(fig, width="stretch")


# --------------------------------------------------------------------------- #
# 4. Extraction (trace)
# --------------------------------------------------------------------------- #
# canonical extraction pipeline order, for sorting/joining the "step" column
_PHASE_ORDER = ["phase1_entities", "phase2_combined", "inline_classify", "orphan_classify"]


def _phase_sort_key(phase: str) -> tuple[int, str]:
    return (
        _PHASE_ORDER.index(phase) if phase in _PHASE_ORDER else len(_PHASE_ORDER),
        phase,
    )


def _immediate_extraction(
    trace: TraceData, chunk_ids: list[str]
) -> tuple[
    dict[str, list[tuple[str, str, str]]],
    dict[tuple[str, str], list[tuple[str, str, str]]],
]:
    """Raw per-chunk, per-phase extraction-time descriptions (pre-summarization),
    keyed by entity title and by (source, target); each value is a list of
    (phase, chunk_id, description) — one per distinct (chunk, extraction phase)
    the record was parsed in, from the captured extraction.jsonl."""
    if not trace.has("extraction"):
        return {}, {}
    # title/pair -> {(chunk_id, phase): (pass_index, description)}; latest pass wins
    ent_by_key: dict[str, dict[tuple[str, str], tuple[int, str]]] = defaultdict(dict)
    rel_by_key: dict[tuple[str, str], dict[tuple[str, str], tuple[int, str]]] = defaultdict(
        dict
    )
    ext = trace.extraction
    mine = ext[ext["chunk_id"].isin(set(chunk_ids))].sort_values("pass_index")
    for _, rec in mine.iterrows():
        if rec.get("skipped"):
            continue
        cid = rec["chunk_id"]
        phase = str(rec.get("phase", "?"))
        pass_idx = int(rec.get("pass_index", 0))
        pe = rec.get("parsed_entities")
        for ent in pe if isinstance(pe, list) else []:
            title = str(ent.get("title", "")).strip().upper()
            if title:
                ent_by_key[title][cid, phase] = (pass_idx, ent.get("description", ""))
        pr = rec.get("parsed_relationships")
        for rel in pr if isinstance(pr, list) else []:
            key = (
                str(rel.get("source", "")).strip().upper(),
                str(rel.get("target", "")).strip().upper(),
            )
            if key[0] and key[1]:
                rel_by_key[key][cid, phase] = (pass_idx, rel.get("description", ""))
    ent_out = {
        title: [(phase, cid, desc) for (cid, phase), (_, desc) in by_key.items()]
        for title, by_key in ent_by_key.items()
    }
    rel_out = {
        pair: [(phase, cid, desc) for (cid, phase), (_, desc) in by_key.items()]
        for pair, by_key in rel_by_key.items()
    }
    return ent_out, rel_out


def _format_steps(entries: list[tuple[str, str, str]] | None) -> str:
    """Distinct extraction phases that produced this entity/relationship."""
    if not entries:
        return "—"
    phases = sorted({phase for phase, _, _ in entries}, key=_phase_sort_key)
    return " + ".join(phases)


def _format_immediate(entries: list[tuple[str, str, str]] | None) -> str:
    if not entries:
        return "(no captured extraction record for the selected chunk(s))"
    if len(entries) == 1:
        return entries[0][2]
    ordered = sorted(entries, key=lambda e: (_phase_sort_key(e[0]), e[1]))
    return "\n\n".join(
        f"[{phase} · chunk {cid[:10]}…] {desc}" for phase, cid, desc in ordered
    )


def _panel_extract(cl: ChunkLineage, trace: TraceData, ix: IndexData) -> None:
    n_e, n_r = len(cl.entities), len(cl.relationships)
    with st.expander(
        f"4 · Extraction — {n_e} entities, {n_r} relationships (trace)", expanded=False
    ):
        imm_ent, imm_rel = _immediate_extraction(trace, cl.chunk_ids)
        if imm_ent or imm_rel:
            st.caption(
                "step = which extraction phase produced it · description = raw "
                "per-chunk extraction output (pre-summarization); see step 5 for "
                "the final, merged text"
            )
        if not cl.entities.empty:
            e = cl.entities
            st.markdown("**Entities attributed to selection**")
            _table_with_description(
                pd.DataFrame({
                    "title": e["title"],
                    "type": e.get("type", ""),
                    "sel chunks": e["n_sel_chunks"],
                    "other chunks": e["n_other_chunks"],
                    "step": (
                        e["title"].map(
                            lambda t: _format_steps(imm_ent.get(str(t).strip().upper()))
                        )
                        if imm_ent
                        else "—"
                    ),
                    "description": (
                        e["title"].map(
                            lambda t: _format_immediate(imm_ent.get(str(t).strip().upper()))
                        )
                        if imm_ent
                        else e["description"]
                    ),
                }),
                heading=lambda row: str(row["title"]),
                key="extract_entities_table",
            )
        if not cl.relationships.empty:
            r = cl.relationships
            st.markdown("**Relationships attributed to selection**")
            _table_with_description(
                pd.DataFrame({
                    "source": r["source"],
                    "target": r["target"],
                    "weight": r.get("weight", ""),
                    "step": (
                        [
                            _format_steps(
                                imm_rel.get((
                                    str(src).strip().upper(),
                                    str(tgt).strip().upper(),
                                ))
                            )
                            for src, tgt in zip(r["source"], r["target"], strict=False)
                        ]
                        if imm_rel
                        else "—"
                    ),
                    "description": (
                        [
                            _format_immediate(
                                imm_rel.get((
                                    str(src).strip().upper(),
                                    str(tgt).strip().upper(),
                                ))
                            )
                            for src, tgt in zip(r["source"], r["target"], strict=False)
                        ]
                        if imm_rel
                        else r["description"]
                    ),
                }),
                heading=lambda row: f"{row['source']} → {row['target']}",
                key="extract_relationships_table",
            )
        if not cl.context_relationships.empty:
            st.caption(
                f"+{len(cl.context_relationships)} edges among these entities contributed "
                f"by OTHER chunks (shown dashed in the graph panel)"
            )

        if trace.has("extraction"):
            _extract_trace_detail(cl, trace)
        else:
            st.caption(_CAPTURE_HINT.format(root=ix.root))


def _extract_trace_detail(cl: ChunkLineage, trace: TraceData) -> None:
    ext = trace.extraction
    mine = ext[ext["chunk_id"].isin(set(cl.chunk_ids))]
    if mine.empty:
        st.caption("No extraction trace records for this selection.")
        return
    st.markdown("**Per-pass LLM record** (from capture)")
    chunk_pick = st.selectbox(
        "chunk",
        sorted(mine["chunk_id"].unique()),
        format_func=lambda c: f"{c[:20]}…",
        key="ext_trace_chunk",
    )
    rows = mine[mine["chunk_id"] == chunk_pick].sort_values(["pass_index"])
    for _, rec in rows.iterrows():
        phase, pi = rec.get("phase", "?"), rec.get("pass_index", 0)
        if rec.get("skipped"):
            st.caption(
                f"pass {pi} · {phase} — **skipped** (entity reference unchanged, no LLM call)"
            )
            continue
        pe, pr = rec.get("parsed_entities") or [], rec.get("parsed_relationships") or []
        status = rec.get("parse_status", "clean")
        icon = {"clean": "✓", "recovered": "◑", "dropped": "✗"}.get(status, "?")
        st.markdown(
            f"**pass {pi} · {phase}** — {len(pe)} entities, {len(pr)} relationships · "
            f"parse: <span style='color:{theme.PARSE_STATUS_COLOR.get(status, theme.INK_2)}'>"
            f"{icon} {status}</span>",
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            st.caption("raw LLM response")
            st.code(str(rec.get("raw_llm_response", ""))[:6000], language=None)
        with c2:
            st.caption("parsed records")
            if pe:
                st.dataframe(pd.DataFrame(pe), hide_index=True, width="stretch")
            if pr:
                st.dataframe(pd.DataFrame(pr), hide_index=True, width="stretch")
            if not pe and not pr:
                st.caption("(no records parsed)")


# --------------------------------------------------------------------------- #
# 5. Summarization (trace)
# --------------------------------------------------------------------------- #
def _panel_summarize(cl: ChunkLineage, trace: TraceData, ix: IndexData) -> None:
    multi = (
        cl.entities[cl.entities["n_sel_chunks"] + cl.entities["n_other_chunks"] > 1]
        if not cl.entities.empty
        else pd.DataFrame()
    )
    with st.expander(
        f"5 · Summarization — {len(multi)} multi-source entities (trace)",
        expanded=False,
    ):
        if multi.empty:
            st.caption("No entity from this selection is merged from multiple chunks.")
            return
        st.markdown(
            "Entities whose final description merges MULTIPLE chunks "
            "(your chunk's contribution is diluted/blended here):"
        )
        _table_with_description(
            pd.DataFrame({
                "title": multi["title"],
                "merged from chunks": multi["n_sel_chunks"] + multi["n_other_chunks"],
                "of which selected": multi["n_sel_chunks"],
                "final description": multi["description"],
            }),
            heading=lambda row: str(row["title"]),
            desc_col="final description",
            key="summarize_entities_table",
        )

        if trace.has("summarize"):
            sm = trace.summarize
            titles = set(multi["title"])
            mine = sm[(sm["kind"] == "entity") & sm["id"].isin(titles)]
            if mine.empty:
                st.caption("No summarize trace for these entities.")
                return
            pick = st.selectbox(
                "entity", sorted(mine["id"].unique()), key="sum_trace_entity"
            )
            for _, rec in mine[mine["id"] == pick].iterrows():
                inputs = rec.get("inputs") or {}
                frags = inputs.get("fragments") or inputs.get("descriptions") or []
                st.caption(f"{len(frags)} input fragments → merged description")
                for f in frags[:20]:
                    st.markdown(f"- {html.escape(str(f))[:220]}")
                st.caption("raw LLM response")
                st.code(str(rec.get("raw_llm_response", ""))[:4000], language=None)
                claims = rec.get("parsed_claims") or []
                if claims:
                    st.caption(f"{len(claims)} scoped claims parsed")
                    st.dataframe(pd.DataFrame(claims), hide_index=True, width="stretch")
        else:
            st.caption(_CAPTURE_HINT.format(root=ix.root))


# --------------------------------------------------------------------------- #
# 6. Graph
# --------------------------------------------------------------------------- #
def _panel_graph(cl: ChunkLineage) -> None:
    with st.expander("6 · Graph — induced subgraph of the selection", expanded=False):
        if cl.entities.empty:
            st.caption("No entities to graph.")
            return
        G = nx.Graph()
        for _, e in cl.entities.iterrows():
            deg = e.get("degree", 1)
            G.add_node(e["title"], degree=1 if pd.isna(deg) else max(1, int(deg)))
        edge_sets = [
            (cl.relationships, "attributed", theme.BLUE, None),
            (cl.context_relationships, "other-chunk", theme.GRAY, "dash"),
        ]
        for df, kind, _, _ in edge_sets:
            for _, r in df.iterrows() if not df.empty else []:
                if r["source"] in G and r["target"] in G:
                    G.add_edge(
                        r["source"],
                        r["target"],
                        kind=kind,
                        desc=str(r.get("description", ""))[:120],
                    )
        if G.number_of_nodes() > 400:
            st.caption(f"{G.number_of_nodes()} nodes — showing top 400 by degree")
            keep = sorted(G.nodes, key=lambda n: -G.nodes[n]["degree"])[:400]
            G = G.subgraph(keep).copy()
        pos = nx.spring_layout(G, seed=42, k=None)

        fig = go.Figure()
        for _, kind, color, dash in edge_sets:
            xs, ys = [], []
            for u, v, d in G.edges(data=True):
                if d.get("kind") != kind:
                    continue
                xs += [pos[u][0], pos[v][0], None]
                ys += [pos[u][1], pos[v][1], None]
            if xs:
                fig.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="lines",
                        name=f"{kind} edges",
                        line={"color": color, "width": 2, "dash": dash},
                        hoverinfo="skip",
                    )
                )
        deg = [G.nodes[n]["degree"] for n in G.nodes]
        max_deg = max(deg) if deg else 1
        fig.add_trace(
            go.Scatter(
                x=[pos[n][0] for n in G.nodes],
                y=[pos[n][1] for n in G.nodes],
                mode="markers+text",
                name="entities",
                marker={
                    "color": theme.BLUE,
                    "size": [8 + 14 * d / max_deg for d in deg],
                    "line": {"color": theme.SURFACE, "width": 2},
                },
                text=[
                    n
                    if G.nodes[n]["degree"]
                    >= sorted(deg, reverse=True)[min(9, len(deg) - 1)]
                    else ""
                    for n in G.nodes
                ],
                textposition="top center",
                textfont={"size": 10, "color": theme.INK_2},
                hovertext=[f"{n} · degree {G.nodes[n]['degree']}" for n in G.nodes],
                hoverinfo="text",
            )
        )
        fig.update_layout(
            **theme.plotly_layout(
                height=480,
                showlegend=True,
                legend={"orientation": "h", "y": 1.06},
                xaxis={"visible": False},
                yaxis={"visible": False},
            )
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "solid blue = edges from selected chunks · dashed gray = edges among the same "
            "entities contributed by other chunks · node size = global degree · top-10 labeled"
        )


# --------------------------------------------------------------------------- #
# 7. Communities
# --------------------------------------------------------------------------- #
def _panel_communities(ix: IndexData, cl: ChunkLineage) -> None:
    with st.expander(
        f"7 · Communities — {len(cl.communities)} touched", expanded=False
    ):
        if cl.communities.empty:
            st.caption("Selection's entities belong to no community.")
            return
        c = cl.communities
        extra = [col for col in ("document_ids", "period") if col in c.columns]
        show = pd.DataFrame({
            "level": c["level"],
            "community": c["community"],
            "title": c["title"],
            "sel entities": c["n_sel_entities"],
            "size": c["size"],
            "share": (c["sel_share"] * 100).round(1).astype(str) + "%",
        })
        for col in extra:
            show[col] = c[col].apply(
                lambda v, col=col: str(as_list(v))[:60] if col == "document_ids" else v
            )
        st.dataframe(show, hide_index=True, width="stretch")

        # breadcrumb: deepest community with most selected entities -> walk parents
        deepest = c.sort_values(
            ["level", "n_sel_entities"], ascending=[False, False]
        ).iloc[0]
        chain = [int(deepest["community"])]
        allc = ix.communities.set_index("community")
        cur = deepest
        while int(cur.get("parent", -1)) >= 0 and int(cur["parent"]) in allc.index:
            chain.append(int(cur["parent"]))
            cur = allc.loc[int(cur["parent"])]
        crumb = " ⟶ ".join(
            f"L{allc.loc[cid]['level']}·C{cid}" for cid in reversed(chain)
        )
        st.caption(f"hierarchy path of the deepest best-covered community: {crumb}")


# --------------------------------------------------------------------------- #
# 8. Reports (trace)
# --------------------------------------------------------------------------- #
def _panel_reports(cl: ChunkLineage, trace: TraceData) -> None:
    with st.expander(
        f"8 · Reports — {len(cl.reports)} covering the selection (trace)",
        expanded=False,
    ):
        if cl.reports.empty:
            st.caption("No community reports cover this selection.")
            return
        ent_titles = list(cl.entities["title"]) if not cl.entities.empty else []
        by_comm = (
            dict(
                zip(
                    cl.communities["community"].astype(int),
                    cl.communities["n_sel_entities"],
                    strict=False,
                )
            )
            if not cl.communities.empty
            else {}
        )
        reps = cl.reports.copy()
        reps["_sel"] = reps["community"].astype(int).map(by_comm).fillna(0)
        for _, rep in reps.sort_values("_sel", ascending=False).head(5).iterrows():
            content = str(rep.get("full_content", ""))
            named = [
                t for t in ent_titles if re.search(re.escape(t), content, re.IGNORECASE)
            ]
            st.markdown(
                f"**{rep['title']}** (L{rep['level']} · C{int(rep['community'])} · "
                f"rank {rep.get('rank', '?')})"
            )
            st.markdown(
                f"selected-chunk entities named in report: **{len(named)}/{len(ent_titles)}**"
                + (
                    f" — {', '.join(named[:8])}" + ("…" if len(named) > 8 else "")
                    if named
                    else " — ⚠ none of your entities surfaced by name"
                )
            )
            st.markdown(f"> {str(rep.get('summary', ''))[:400]}")
            with st.popover("full report"):
                st.markdown(content[:8000])
            if trace.has("reports"):
                tr = trace.reports
                mine = tr[tr["community"].astype(int) == int(rep["community"])]
                if not mine.empty:
                    with st.popover("LLM input context (capture)"):
                        st.code(
                            str(mine.iloc[0].get("input_context", ""))[:8000],
                            language=None,
                        )
            st.divider()


# --------------------------------------------------------------------------- #
# 9. Query
# --------------------------------------------------------------------------- #
def _panel_query(cl: ChunkLineage, trace: TraceData, ix: IndexData) -> None:
    with st.expander("9 · Query — is this selection ever retrieved?", expanded=False):
        if not trace.has("query_traces"):
            st.caption(
                "No stored query traces. Run one (retrieval-only, no completion calls):\n"
                f"`uv run --no-sync python pipeline-viz/capture/query_capture.py "
                f'--index {ix.root} --method local --query "…"`'
            )
            return
        qt = trace.query_traces
        sel_chunks = set(cl.chunk_ids)
        sel_ents = set(cl.entities["title"]) if not cl.entities.empty else set()
        rows = []
        for _, t in qt.iterrows():
            got_chunks = set(t.get("text_unit_ids") or []) & sel_chunks
            got_ents = {s.get("title") for s in (t.get("seeds") or [])} & sel_ents
            ctx_ents = set(t.get("entity_titles") or []) & sel_ents
            verdict = (
                "✓ chunk retrieved"
                if got_chunks
                else "◑ entities only"
                if (got_ents or ctx_ents)
                else "✗ not reached"
            )
            rows.append({
                "query": str(t.get("query", ""))[:60],
                "method": t.get("method", "?"),
                "verdict": verdict,
                "sel chunks hit": len(got_chunks),
                "sel entities seeded": len(got_ents),
                "sel entities in context": len(ctx_ents),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(
            "✓/◑/✗ labels state the verdict in text — see the Query-trace view for the full path"
        )
