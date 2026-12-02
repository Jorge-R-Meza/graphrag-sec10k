"""Streamlit demo UI for querying the pred graph without a terminal.

Method selector in the sidebar picks hop_v4 (default; adds the SPLITS verb),
hop_v3, or the standard GraphRAG local / global search via the public API.
Heavy resources are kept warm: the sentence-transformers embedding model
loads once per process, and graph parquets / query tables are cached, so
repeat questions skip the load time. The sidebar Warm up button pre-loads
everything for the selected method.

The traversal's printed trail (rubric, seeds, steps, observations) streams live
into a collapsible grey "Thinking" panel, Claude-style; the final answer renders
below it once ACTION: ANSWER fires.

Setup (work laptop, env that already has graphrag installed):
    pip install streamlit
Run from the REPO ROOT:
    streamlit run my-project/hop_ui.py
    # uv setups: uv run --no-sync streamlit run my-project/hop_ui.py

Needs the single index: output/*.parquet plus output/lancedb (run
scripts/rebuild_lancedb.py first if lancedb/ is missing) and settings.yaml
pointing at a completion endpoint (env vars in my-project/.env).
"""

from __future__ import annotations

import sys
from pathlib import Path

_MY_PROJECT = Path(__file__).resolve().parent
_REPO_ROOT = _MY_PROJECT.parent
for _p in (str(_REPO_ROOT), str(_MY_PROJECT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Same bootstrap as run_graphrag.py: corp CA into SSL, .env before config load.
try:
    import truststore  # type: ignore[import]

    truststore.inject_into_ssl()
except ImportError:
    pass

try:
    from dotenv import load_dotenv

    load_dotenv(_MY_PROJECT / ".env", override=True)
except ImportError:
    pass

import asyncio  # noqa: E402
import contextlib  # noqa: E402
import html  # noqa: E402
import io  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402

import streamlit as st  # noqa: E402
from query.hop import v3 as hop_v3  # noqa: E402
from query.hop import v4 as hop_v4  # noqa: E402
from query.loaders import load_dataframes, load_graph  # noqa: E402

ENGINES = {"hop_v4": hop_v4, "hop_v3": hop_v3}
METHODS = ["hop_v4", "hop_v3", "local", "global"]

# The API invocation the earlier eval runner used for local and global search.
COMMUNITY_LEVEL = 2
RESPONSE_TYPE = "Multiple Paragraphs"

# ---------------------------------------------------------------------------
# Warm embeddings: SentenceTransformersEmbedding loads the full model in its
# __init__ and the factory scope is transient, so every traverse() and every
# local search reloads bge-m3 from disk. Memoize create_embedding by model so
# the model loads once per process and stays in RAM. Installed before any
# graphrag.query import so the factory's top-level import picks it up too.
# ---------------------------------------------------------------------------
import graphrag_llm.embedding as _emb_mod  # noqa: E402

if not hasattr(_emb_mod, "_hop_ui_orig_create_embedding"):
    _emb_mod._hop_ui_orig_create_embedding = _emb_mod.create_embedding  # noqa: SLF001
    _emb_mod._hop_ui_model_cache = {}  # noqa: SLF001

    def _warm_create_embedding(model_config, **kwargs):
        key = (
            str(getattr(model_config, "type", "")),
            str(getattr(model_config, "model", "")),
        )
        cache = _emb_mod._hop_ui_model_cache  # noqa: SLF001
        if key not in cache:
            cache[key] = _emb_mod._hop_ui_orig_create_embedding(  # noqa: SLF001
                model_config, **kwargs
            )
        return cache[key]

    _emb_mod.create_embedding = _warm_create_embedding

st.set_page_config(page_title="GraphRAG Hop", page_icon="🕸️")


@st.cache_resource(show_spinner=False)
def _hop_graph():
    return load_graph()


# Route the engines' load_graph through the cache so repeat questions skip the
# parquet reload (both engines read the same single index). Guarded: streamlit
# re-executes this script on every event.
for _m in ENGINES.values():
    if not hasattr(_m, "_hop_ui_orig_load_graph"):
        _m._hop_ui_orig_load_graph = _m.load_graph  # noqa: SLF001
    _m.load_graph = lambda: _hop_graph()


@st.cache_resource(show_spinner=False)
def _query_setup():
    from graphrag.config.load_config import load_config

    config = load_config(root_dir=_MY_PROJECT)
    return config, load_dataframes(config)


async def _run_search(method: str, query: str):
    config, tables = _query_setup()
    from graphrag import api

    if method == "global":
        return await api.global_search(
            config=config,
            entities=tables["entities"],
            communities=tables["communities"],
            community_reports=tables["community_reports"],
            community_level=COMMUNITY_LEVEL,
            dynamic_community_selection=False,
            response_type=RESPONSE_TYPE,
            query=query,
        )
    return await api.local_search(
        config=config,
        entities=tables["entities"],
        communities=tables["communities"],
        community_reports=tables["community_reports"],
        text_units=tables["text_units"],
        relationships=tables["relationships"],
        covariates=tables.get("covariates"),
        community_level=COMMUNITY_LEVEL,
        response_type=RESPONSE_TYPE,
        query=query,
    )


def _context_summary(context) -> str:
    if not isinstance(context, dict) or not context:
        return "(no context data returned)"
    lines = ["CONTEXT USED:"]
    for k, v in context.items():
        try:
            n = f"{len(v)} record(s)"
        except TypeError:
            n = type(v).__name__
        lines.append(f"  {k}: {n}")
    return "\n".join(lines)


def _warm_up(method: str) -> str:
    """Pre-load everything the next question needs: graph/tables + bge-m3.

    Returns per-component timings so the UI can show whether this click
    actually loaded anything or found the process already warm."""
    from graphrag.config.load_config import load_config

    t0 = time.monotonic()
    if method in ENGINES:
        ENGINES[method].load_graph()
        config = load_config(root_dir=_MY_PROJECT)
    else:
        config, _ = _query_setup()
    t_tables = time.monotonic() - t0

    t0 = time.monotonic()
    _emb_mod.create_embedding(
        config.get_embedding_model_config("default_embedding_model")
    )
    t_model = time.monotonic() - t0

    def _fmt(name: str, secs: float) -> str:
        return f"{name} {secs:.1f}s" if secs >= 0.05 else f"{name} already warm"

    return _fmt("tables", t_tables) + ", " + _fmt("embedding model", t_model)


_THINK_STYLE = (
    "color:#8b9096;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;"
    "font-size:0.78rem;line-height:1.4;white-space:pre-wrap;word-break:break-word;"
)


def _thinking_html(text: str) -> str:
    safe = html.escape(text)
    # A blank line ends the HTML block in st.markdown's CommonMark parser and
    # the rest of the trace gets rendered as markdown (the ==== dividers become
    # giant setext headings). Non-breaking spaces keep blank lines non-blank.
    safe = re.sub(r"(?m)^[ \t]*$", "\u00a0", safe)
    return f'<div style="{_THINK_STYLE}">{safe}</div>'


class _LiveLog(io.TextIOBase):
    """Captures traverse()'s prints and mirrors them into a placeholder live."""

    def __init__(self, placeholder) -> None:
        self._placeholder = placeholder
        self._parts: list[str] = []
        self._last_flush = 0.0

    def write(self, s: str) -> int:
        self._parts.append(s)
        now = time.monotonic()
        if now - self._last_flush > 0.2:
            self.flush_ui()
            self._last_flush = now
        return len(s)

    def text(self) -> str:
        return "".join(self._parts)

    def flush_ui(self) -> None:
        self._placeholder.markdown(_thinking_html(self.text()), unsafe_allow_html=True)


if "turns" not in st.session_state:
    st.session_state.turns = []

with st.sidebar:
    st.markdown("### GraphRAG Hop")
    method = st.selectbox("Method", METHODS)
    is_hop = method in ENGINES
    engine = ENGINES.get(method)
    if not (_MY_PROJECT / "output" / "lancedb").exists():
        st.warning("No output/lancedb — run scripts/rebuild_lancedb.py first.")

    preset_qs = (engine or hop_v4).PRED_QUESTIONS
    preset = st.selectbox(
        "Preset question",
        [0, *range(1, len(preset_qs) + 1)],
        format_func=lambda i: (
            "— pick one —" if i == 0 else f"PQ{i}: {preset_qs[i - 1][:70]}…"
        ),
    )
    ask_preset = st.button("Ask preset", disabled=preset == 0, use_container_width=True)
    if is_hop:
        st.caption(f"Traversal budget: {engine.MAX_STEPS} steps, temperature 0.")
    else:
        st.caption(f"community_level={COMMUNITY_LEVEL}, response: {RESPONSE_TYPE}.")

    if st.button(
        "Warm up",
        use_container_width=True,
        help="Pre-load the graph/tables and the embedding model so "
        "the first question doesn't pay the load time.",
    ):
        with st.spinner("Warming up (graph/tables + embedding model)…"):
            timings = _warm_up(method)
        st.success(f"Warm ({timings}).")

# Replay finished turns from state (streamlit reruns the script on every event).
for turn in st.session_state.turns:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        with st.expander(turn["label"], expanded=False):
            st.markdown(_thinking_html(turn["thinking"]), unsafe_allow_html=True)
        st.markdown(turn["answer"])
        if turn.get("meta"):
            st.caption(turn["meta"])

question = st.chat_input("Ask the graph…")
if ask_preset and preset:
    question = preset_qs[preset - 1]

if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.status("Thinking…", expanded=True) as status:
            log = _LiveLog(st.empty())
            error: str | None = None
            result: dict = {}
            started = time.monotonic()
            try:
                with contextlib.redirect_stdout(log):
                    if is_hop:
                        result = asyncio.run(engine.traverse(question))
                    else:
                        response, context = asyncio.run(_run_search(method, question))
                        print(
                            f"[{method} search · community_level="
                            f"{COMMUNITY_LEVEL} · {RESPONSE_TYPE}]"
                        )
                        print(_context_summary(context))
                        result = {
                            "answer": response
                            if isinstance(response, str)
                            else str(response)
                        }
            except Exception as ex:
                error = f"{type(ex).__name__}: {ex}"
            if is_hop and hasattr(engine, "log_result"):
                # One query-run folder per browser session; pipeline-viz's
                # Query runs view reads it (every prompt, reply, observation).
                try:
                    if "hop_run" not in st.session_state:
                        st.session_state.hop_run = engine.start_run("hop-ui")
                    engine.log_result(
                        st.session_state.hop_run,
                        question,
                        result,
                        seconds=time.monotonic() - started,
                        error=error,
                    )
                except Exception as ex:  # logging must never break the chat
                    print(f"(query log not written: {type(ex).__name__}: {ex})")
            log.flush_ui()
            thinking = log.text()
            if error:
                label = f"{'Traversal' if is_hop else 'Search'} failed · {method}"
                status.update(label=label, state="error", expanded=True)
            elif is_hop:
                steps = result.get("steps")
                label = f"Thought for {steps} steps" if steps else "Thinking trace"
                label += f" · {method}"
                status.update(label=label, state="complete", expanded=False)
            else:
                label = f"{method.capitalize()} search context"
                status.update(label=label, state="complete", expanded=False)
        meta = f"{method} · output/"
        if error:
            answer = f"**Error:** {error}"
            st.error(error)
        else:
            answer = result.get("answer") or "(no answer within the step budget)"
            st.markdown(answer)
        st.caption(meta)
    st.session_state.turns.append({
        "question": question,
        "thinking": thinking or "(no trace captured)",
        "answer": answer,
        "label": label,
        "meta": meta,
    })
