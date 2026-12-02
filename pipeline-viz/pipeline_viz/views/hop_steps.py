"""Hop-engine walkthrough inside the Query-runs view: one question through
the hop's phases, one panel per model call.

Reads the ``qNNN.json`` a hop engine wrote through
``my-project/query/query_log.py``. With ``reasoning_trace.calls`` every panel
shows the prompt exactly as the model saw it, its reply, what the engine did
with the reply (the verb it ran, a repeated action it refused, pins accepted
or rejected), the observation that came back and the slots after the step.
A record that carries only ``trail`` + ``replies`` gets the same panels
derived from those strings, minus the prompt.

Two engine families render here, told apart by ``reasoning_trace.engine``:

- rubric engines (hop v4): one RUBRIC call that names the evidence slots, a
  vector-search seed, an optional opening set query, then up to ``max_steps``
  steps of THOUGHT / COVERAGE / ACTION. The "ledger" is the rubric: a slot is
  filled when the model's COVERAGE line says the trail establishes it.
- pool engines (later hop versions): seed, locate, harvest, brief, select,
  verify, with an evidence pool and quotes pinned into a ledger.

Pure helpers (no streamlit) sit at the top so tests can drive them on a
synthetic record; ``render`` and ``find_in_context`` are the streamlit layer.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pipeline_viz import theme

PHASES = ("seed", "locate", "harvest", "brief", "select", "verify", "assemble")
RUBRIC_PHASES = ("rubric", "seed", "opening query", "steps", "answer")
RUBRIC_ENGINES = ("hop_v3", "hop_v4")
PART_ORDER = ("header", "ledger", "pool", "observations", "progress")
PART_COLORS = dict(zip(PART_ORDER, theme.CAT[:5], strict=True))
NOTE_KINDS = (
    ("PINNED", "pinned"),
    ("REJECTED", "rejected"),
    ("ABSENT", "absent"),
    ("NEW slot", "new slot"),
)

_STEP_RE = re.compile(r"^\[step (\d+)\]\s*(.*)$")
_CHUNK_LINE_RE = re.compile(r"^  CHUNK ([0-9a-f]{8})(.*?)(?: <- (.*))?$")
_PASSAGE_LINE_RE = re.compile(r'^    "(.*)"$')
_PINNED_RE = re.compile(r"CHUNK ([0-9a-f]{8})")


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
def is_hop(rec: dict) -> bool:
    """A record written by a hop engine (method ``hop_vN``) or carrying its trace."""
    method = str(rec.get("method") or "")
    trace = rec.get("reasoning_trace")
    return method.startswith("hop") or (
        isinstance(trace, dict) and bool(trace.get("calls") or trace.get("trail"))
    )


def engine_of(rec: dict) -> str:
    """The engine that wrote a record: ``reasoning_trace.engine``, else the method."""
    trace = rec.get("reasoning_trace")
    if isinstance(trace, dict) and trace.get("engine"):
        return str(trace["engine"])
    return str(rec.get("method") or "")


def is_rubric_engine(rec: dict) -> bool:
    """A rubric engine (hop v4): slots come from a RUBRIC call and are filled by
    the model's COVERAGE line; there is no evidence pool and nothing is pinned."""
    if engine_of(rec) in RUBRIC_ENGINES:
        return True
    trace = rec.get("reasoning_trace")
    calls = trace.get("calls") if isinstance(trace, dict) else None
    return any(c.get("phase") == "rubric" for c in calls or [])


def has_call_log(rec: dict) -> bool:
    trace = rec.get("reasoning_trace") or {}
    return isinstance(trace, dict) and bool(trace.get("calls"))


def call_label(call: dict) -> str:
    phase = call.get("phase") or "select"
    if phase == "select":
        return f"step {call.get('step')}"
    return str(phase)


def _notes_from_lines(lines: list[str]) -> list[str]:
    return [
        ln
        for ln in lines
        if any(ln.startswith(k) or k in ln.split(":")[0] for k, _ in NOTE_KINDS)
    ]


def steps_from_trail(trail: list[str], replies: list[str]) -> list[dict]:
    """Calls derived from a trail-only record (v5 / v6 / early v7).

    One entry per ``[step n]`` trail string, paired with ``replies[i]`` by
    position (the trail and the step replies are appended together; the
    finalize and verify replies, if any, follow the steps and are appended as
    their own entries without a trail string). ``[seed]`` entries (v6) become
    a ``seed`` phase entry. Prompts are unknown and left ``None``.
    """
    calls: list[dict] = []
    step_count = 0
    for text in trail or []:
        if text.startswith("[seed]"):
            calls.append({
                "phase": "seed",
                "step": None,
                "prompt": None,
                "reply": None,
                "observation": text.split("OBSERVATION:\n", 1)[-1],
                "notes": [],
                "action": None,
                "thought": "",
            })
            continue
        m = _STEP_RE.match(text.splitlines()[0]) if text else None
        if not m:
            continue
        step_count += 1
        step = int(m.group(1))
        head, _, obs = text.partition("OBSERVATION:\n")
        lines = head.splitlines()
        first = lines[0][len(m.group(0)) - len(m.group(2)) :] if lines else ""
        action = None
        for ln in lines:
            if ln.startswith("ACTION: "):
                verb, _, arg = ln[len("ACTION: ") :].partition(" ")
                action = {"verb": verb, "arg": arg, "page": None}
        thought = first
        if thought.startswith("THOUGHT: "):
            thought = thought[len("THOUGHT: ") :]
        calls.append({
            "phase": "select",
            "step": step,
            "prompt": None,
            "reply": None,
            "thought": thought,
            "notes": _notes_from_lines(lines[1:]),
            "action": action,
            "observation": obs or None,
        })
    step_replies = list(replies or [])
    for i, call in enumerate(c for c in calls if c["phase"] == "select"):
        if i < len(step_replies):
            call["reply"] = step_replies[i]
    calls.extend(
        {
            "phase": "finalize/verify",
            "step": None,
            "prompt": None,
            "reply": extra,
            "thought": "",
            "notes": [],
            "action": None,
            "observation": None,
        }
        for extra in step_replies[step_count:]
    )
    return calls


def calls_of(rec: dict) -> list[dict]:
    """The model calls of a record: the logged call list, else derived from the trail."""
    trace = rec.get("reasoning_trace") or {}
    if not isinstance(trace, dict):
        return []
    if trace.get("calls"):
        return list(trace["calls"])
    return steps_from_trail(trace.get("trail") or [], trace.get("replies") or [])


def ledger_diff(before: list[dict] | None, after: list[dict] | None) -> set[int]:
    """Slot numbers whose status changed between two ledger snapshots."""
    prev = {s.get("n"): s.get("status") for s in before or []}
    return {
        int(s["n"])
        for s in after or []
        if isinstance(s.get("n"), int)
        and s.get("status") != "open"
        and prev.get(s.get("n"), "open") != s.get("status")
    }


def pool_chunks(pool_text: str) -> list[dict]:
    """The rendered evidence pool as rows: chunk id, where, sources, passages."""
    rows: list[dict] = []
    for line in (pool_text or "").splitlines():
        m = _CHUNK_LINE_RE.match(line)
        if m:
            rows.append({
                "chunk": m.group(1),
                "where": m.group(2).strip(),
                "sources": m.group(3) or "",
                "passages": [],
            })
            continue
        pm = _PASSAGE_LINE_RE.match(line)
        if pm and rows:
            rows[-1]["passages"].append(pm.group(1))
    return rows


def ledger_quotes(ledger: list[dict] | None) -> list[dict]:
    return [
        {
            "slot": s.get("n"),
            "slot_text": s.get("text"),
            "chunk": (q.get("chunk_id") or "")[:8],
            "section": q.get("section"),
            "pages": q.get("pages"),
            "text": q.get("text"),
        }
        for s in ledger or []
        for q in s.get("quotes") or []
    ]


def search_rows(rec: dict) -> pd.DataFrame:
    """Everything a hop question's model could have read, one row per unit:
    ``where`` names the layer (pool / observation / ledger quote / prompt),
    ``at`` the call it belongs to, ``text`` what to search."""
    ctx = rec.get("context") or {}
    rows: list[dict] = [
        {
            "where": "pool",
            "at": "every step",
            "ref": f"CHUNK {pc['chunk']}",
            "text": " ".join(pc["passages"]),
        }
        for pc in pool_chunks(ctx.get("pool_text") or "")
    ]
    if is_rubric_engine(rec):
        # both are in the trail the step prompts show, so the model read them
        if ctx.get("seed_text"):
            rows.append({
                "where": "observation",
                "at": "seed",
                "ref": "rubric + seeds",
                "text": ctx["seed_text"],
            })
        opening = ctx.get("opening_query") or {}
        if opening.get("observation"):
            rows.append({
                "where": "observation",
                "at": "opening query",
                "ref": str(opening.get("query") or ""),
                "text": opening["observation"],
            })
    for call in calls_of(rec):
        label = (
            call_label(call)
            if call.get("phase") != "finalize/verify"
            else "finalize/verify"
        )
        if call.get("observation"):
            rows.append({
                "where": "observation",
                "at": label,
                "ref": _action_text(call.get("action")),
                "text": call["observation"],
            })
        if call.get("prompt"):
            rows.append({
                "where": "prompt",
                "at": label,
                "ref": f"{len(call['prompt']):,} chars",
                "text": call["prompt"],
            })
    rows.extend(
        {
            "where": "ledger quote",
            "at": "final",
            "ref": f"slot {q['slot']} · CHUNK {q['chunk']}",
            "text": q["text"] or "",
        }
        for q in ledger_quotes(ctx.get("ledger"))
    )
    if not rows:
        return pd.DataFrame(columns=["where", "at", "ref", "text"])
    return pd.DataFrame(rows)


def find_hits(rows: pd.DataFrame, terms: list[str]) -> pd.DataFrame:
    terms = [t.strip().lower() for t in terms if t.strip()]
    if not terms or rows.empty:
        return rows.iloc[0:0]
    mask = rows["text"].str.lower().apply(lambda s: any(t in s for t in terms))
    return rows[mask]


def classify(hits: pd.DataFrame, rec: dict) -> tuple[str, str]:
    """(kind, sentence): where the miss is, from which layers mention the fact.

    Pool engines:
    - nothing anywhere -> harvest miss (the pool never held it)
    - in the pool / an observation but not a ledger quote -> selection miss
      (the model saw it and did not pin it)
    - pinned -> reasoning / verify miss if the determination is still wrong

    Rubric engines (hop v4) pin nothing, so there are two outcomes:
    - nothing in any observation -> traversal miss (no action ever surfaced it)
    - in an observation -> reasoning miss (the model was shown it)
    """
    where = set(hits["where"]) if not hits.empty else set()
    if is_rubric_engine(rec):
        if "observation" in where:
            first = hits[hits["where"] == "observation"]["at"].iloc[0]
            return "reasoning", (
                f"in an observation (first at {first}) → the fact was shown to the "
                "model; an answer that misses it is a reasoning miss"
            )
        if where:
            return "prompt-only", (
                "only in a prompt, never in an observation → the wording is in the "
                "question or the rubric, not in anything the graph returned"
            )
        return "traversal", (
            "0 rows anywhere → no action the model took ever surfaced it: a "
            "traversal miss (check the index holds it, then which action would reach it)"
        )
    if not where:
        return "harvest", (
            "0 rows anywhere → the pool never held it and no lookup found it: "
            "a harvest miss (the fix belongs in the harvest step, not a prompt)"
        )
    if "ledger quote" in where:
        return "reasoning", (
            "pinned into the ledger → the fact is in the evidence; a wrong "
            "determination is a reasoning / verify miss"
        )
    seen = {w for w in where if w in ("pool", "observation")}
    if seen:
        first = hits[hits["where"].isin(["pool", "observation"])]["at"].iloc[0]
        return "selection", (
            f"in the {' and '.join(sorted(seen))} (first at {first}) but never "
            "pinned → a selection miss: the model read it and did not point at it"
        )
    return "prompt-only", (
        "only in a prompt's fixed blocks (brief / question) → the wording came "
        "from the question, not the document"
    )


def strip_prompts(rec: dict) -> dict:
    """The record without the per-call prompt strings (for the raw-JSON dump)."""
    trace = rec.get("reasoning_trace")
    if not isinstance(trace, dict) or not trace.get("calls"):
        return rec
    slim = dict(rec)
    slim["reasoning_trace"] = {
        **trace,
        "calls": [
            {
                **c,
                "prompt": f"<{c.get('prompt_chars', len(c.get('prompt') or '')):,} chars; see the call panel>",
            }
            for c in trace["calls"]
        ],
    }
    return slim


def _action_text(action: dict | None) -> str:
    if not action:
        return ""
    verb = action.get("verb") or ""
    if verb == "ANSWER":
        return f"ANSWER {action.get('determination') or ''}".strip()
    arg = action.get("arg")
    page = action.get("page")
    text = f"{verb} {arg if isinstance(arg, str) else ''}".strip()
    if page:
        text += f" (page {page})"
    return text


def parts_table(calls: list[dict]) -> pd.DataFrame:
    rows = []
    for c in calls:
        row = {
            "call": call_label(c),
            "phase": c.get("phase"),
            "prompt_chars": c.get("prompt_chars"),
        }
        for part in PART_ORDER:
            row[part] = (c.get("parts") or {}).get(part)
        row["reply_chars"] = c.get("reply_chars")
        row["seconds"] = c.get("seconds")
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Streamlit layer
# --------------------------------------------------------------------------- #
def render(rec: dict) -> None:
    ctx = rec.get("context") or {}
    extra = rec.get("extra") or {}
    calls = calls_of(rec)
    logged = has_call_log(rec)
    rubric = is_rubric_engine(rec)

    if rubric:
        _rubric_strip(rec, calls)
    else:
        _phase_strip(rec, calls)
    if not logged:
        st.info(
            "This record has no call log: the panels below are derived from the "
            "trail strings, so the prompts the model saw are not available."
        )

    _seed_panel(ctx, rubric)
    if rubric:
        _opening_panel(ctx)
    _locate_panel(ctx)
    _harvest_panel(ctx)

    if not calls:
        st.caption("(no model calls recorded)")
        return

    st.markdown(
        "**Model calls** — pick one; left is what the model saw, right is what came back and what the engine did with it"
    )
    labels = [call_label(c) for c in calls]
    key = f"hopcall_{rec.get('id')}"
    pick = st.radio(
        "call",
        range(len(calls)),
        format_func=lambda i: labels[i],
        horizontal=True,
        key=key,
        label_visibility="collapsed",
    )
    call = calls[pick]
    prev = calls[pick - 1] if pick > 0 else None
    _call_panel(call, prev, extra, rec.get("id"), rubric)

    if logged:
        _window_chart(calls, rubric)


def _phase_strip(rec: dict, calls: list[dict]) -> None:
    extra = rec.get("extra") or {}
    n_select = sum(1 for c in calls if c.get("phase") == "select")
    n_verify = sum(1 for c in calls if c.get("phase") == "verify")
    n_final = sum(1 for c in calls if c.get("phase") == "finalize")
    cols = st.columns(7)
    cols[0].metric("0 seed", "no model")
    cols[1].metric("1 locate", "no model")
    cols[2].metric("2 harvest", "no model")
    cols[3].metric(
        "3 brief", "1 call" if any(c.get("phase") == "brief" for c in calls) else "—"
    )
    cols[4].metric("4 select", f"{n_select} step{'s' if n_select != 1 else ''}")
    cols[5].metric(
        "5 verify",
        f"{n_verify + n_final} call{'s' if n_verify + n_final != 1 else ''}"
        + (" (forced)" if extra.get("forced_answer") else ""),
    )
    cols[6].metric(
        "6 assemble",
        str(
            extra.get("determination")
            or rec.get("answer", "").split("\n")[0].replace("DETERMINATION: ", "")
            or "—"
        ),
    )
    bits = []
    if extra.get("steps") is not None:
        bits.append(f"{extra['steps']} steps")
    if extra.get("calls") is not None:
        bits.append(f"{extra['calls']} model calls")
    if rec.get("seconds") is not None:
        bits.append(f"{rec['seconds']:.0f}s")
    verify = extra.get("verify") or {}
    if verify:
        bits.append(
            "verify "
            + (
                "changed the determination"
                if verify.get("changed")
                else "kept the determination"
            )
        )
    if bits:
        st.caption(" · ".join(bits))


def _rubric_strip(rec: dict, calls: list[dict]) -> None:
    """Phase strip of a rubric engine (hop v4): rubric, seed, opening query, steps, answer."""
    ctx = rec.get("context") or {}
    extra = rec.get("extra") or {}
    trace = rec.get("reasoning_trace") or {}
    steps = [c for c in calls if c.get("phase") == "select"]
    rubric_call = next((c for c in calls if c.get("phase") == "rubric"), None)
    slots = ((rubric_call or {}).get("parsed") or {}).get("slots") or []
    seeds = (ctx.get("seed") or {}).get("seeds") or []
    opening = ctx.get("opening_query") or {}
    max_steps = extra.get("max_steps") or trace.get("max_steps")
    cols = st.columns(5)
    cols[0].metric(
        "1 rubric",
        f"{len(slots)} slot{'s' if len(slots) != 1 else ''}" if slots else "—",
    )
    cols[1].metric("2 seed", f"{len(seeds)} entities" if seeds else "no model")
    cols[2].metric(
        "3 opening query", str(opening.get("query") or "—").split(" ")[0] or "—"
    )
    cols[3].metric(
        "4 steps", f"{len(steps)} of {max_steps}" if max_steps else str(len(steps))
    )
    cols[4].metric("5 answer", str(extra.get("outcome") or "—"))
    bits = []
    if extra.get("calls") is not None:
        bits.append(f"{extra['calls']} model calls")
    if rec.get("seconds") is not None:
        bits.append(f"{rec['seconds']:.0f}s")
    last = next((c for c in reversed(steps) if c.get("ledger_after")), None)
    if last:
        after = last["ledger_after"]
        filled = sum(1 for s in after if s.get("status") != "open")
        bits.append(f"{filled}/{len(after)} rubric slots filled at the end")
    repeats = sum(
        1 for c in steps for n in c.get("notes") or [] if n.startswith("REPEATED")
    )
    if repeats:
        bits.append(f"{repeats} repeated action{'s' if repeats != 1 else ''}")
    if extra.get("forced_answer"):
        bits.append("answered on the last step (forced)")
    if any(c.get("phase") == "finalize" for c in calls):
        bits.append("ANSWER carried no answer text, so it was asked for separately")
    if bits:
        st.caption(" · ".join(bits))


def _opening_panel(ctx: dict) -> None:
    opening = ctx.get("opening_query") or {}
    if not opening.get("query"):
        return
    with st.expander(
        f"OPENING QUERY — `{opening['query']}`, chosen with the rubric and run before step 1 (no model)",
        expanded=False,
    ):
        obs = opening.get("observation")
        if obs:
            st.code(obs, language=None, wrap_lines=True, height=320)
        else:
            st.caption("(the query returned nothing, so it was not added to the trail)")


def _seed_panel(ctx: dict, rubric: bool = False) -> None:
    seed = ctx.get("seed")
    text = ctx.get("seed_text")
    if not seed and not text:
        return
    with st.expander(
        "SEED — entities nearest the rubric's candidate names (vector search, no model)"
        if rubric
        else "Phase 0 · SEED — stock local-search context on the question as typed (no model)",
        expanded=False,
    ):
        if isinstance(seed, dict):
            tables = {k: v for k, v in seed.items() if isinstance(v, list) and v}
            if tables:
                tabs = st.tabs([f"{k} ({len(v)})" for k, v in tables.items()])
                for tab, (k, v) in zip(tabs, tables.items(), strict=True):
                    with tab:
                        if all(isinstance(x, dict) for x in v):
                            st.dataframe(
                                pd.DataFrame(v), hide_index=True, width="stretch"
                            )
                        else:
                            st.dataframe(
                                pd.DataFrame({k: [str(x) for x in v]}),
                                hide_index=True,
                                width="stretch",
                            )
            if seed.get("errors"):
                st.warning("seed errors: " + "; ".join(str(e) for e in seed["errors"]))
        if text:
            st.caption("as printed by the engine")
            st.code(text, language=None, wrap_lines=True, height=320)


def _locate_panel(ctx: dict) -> None:
    located = ctx.get("located")
    text = ctx.get("locate_text")
    if not located and not text:
        return
    with st.expander(
        "Phase 1 · LOCATE — helper and key section scored against the section tree (no model)",
        expanded=False,
    ):
        if (
            isinstance(located, list)
            and located
            and all(isinstance(x, dict) for x in located)
        ):
            df = pd.DataFrame(located)
            if "reasons" in df.columns:
                df["reasons"] = df["reasons"].apply(
                    lambda r: "; ".join(map(str, r)) if isinstance(r, list) else r
                )
            st.dataframe(df, hide_index=True, width="stretch")
        if text:
            st.code(text, language=None, wrap_lines=True, height=200)


def _harvest_panel(ctx: dict) -> None:
    harvest = ctx.get("harvest")
    pool_text = ctx.get("pool_text") or ""
    before = ctx.get("pool_text_before_brief") or ""
    if not harvest and not pool_text:
        return
    with st.expander(
        "Phase 2 · HARVEST — the evidence pool, embedded verbatim in every step prompt (no model)",
        expanded=False,
    ):
        if isinstance(harvest, dict):
            chunks = harvest.get("chunks") or []
            probes = harvest.get("probes") or {}
            c1, c2 = st.columns([3, 2])
            with c1:
                if chunks:
                    df = pd.DataFrame(chunks)
                    if "sources" in df.columns:
                        df["sources"] = df["sources"].apply(
                            lambda s: (
                                "; ".join(map(str, s)) if isinstance(s, list) else s
                            )
                        )
                    if "chunk_id" in df.columns:
                        df["chunk_id"] = df["chunk_id"].astype(str).str[:8]
                    st.caption(
                        f"{len(chunks)} chunks ranked by how many sources found them"
                    )
                    st.dataframe(df, hide_index=True, width="stretch", height=300)
            with c2:
                if probes:
                    pdf = pd.DataFrame({
                        "probe": list(probes),
                        "chunks": list(probes.values()),
                    })
                    pdf["absent"] = pdf["chunks"] == 0
                    st.caption(
                        "exact-phrase probes → chunks containing them (0 = the document never uses that wording)"
                    )
                    st.dataframe(pdf, hide_index=True, width="stretch", height=300)
        if pool_text:
            st.caption(
                f"rendered pool after the brief: {len(pool_text):,} chars — this block is what every SELECT step prompt shows"
            )
            st.code(pool_text, language=None, wrap_lines=True, height=420)
        if before and before != pool_text:
            with st.expander(
                f"pool before the brief ({len(before):,} chars; what the BRIEF prompt embedded)",
                expanded=False,
            ):
                st.code(before, language=None, wrap_lines=True, height=300)


def _call_panel(
    call: dict,
    prev: dict | None,
    extra: dict,
    rec_id: str | None,
    rubric: bool = False,
) -> None:
    phase = call.get("phase") or "select"
    left, right = st.columns([1, 1])
    with left:
        st.markdown("**What the model saw**")
        prompt = call.get("prompt")
        if prompt:
            parts = call.get("parts") or {}
            size = f"{call.get('prompt_chars', len(prompt)):,} chars ≈ {call.get('prompt_chars', len(prompt)) // 4:,} tokens"
            if call.get("seconds") is not None:
                size += f" · {call['seconds']}s"
            st.caption(size)
            if parts:
                _parts_bar(parts)
            st.code(prompt, language=None, wrap_lines=True, height=560)
        else:
            st.caption("prompt not logged by this engine version")
            if call.get("observation") and phase == "seed":
                st.code(call["observation"], language=None, wrap_lines=True, height=400)
        if call.get("error"):
            st.error(call["error"])

    with right:
        st.markdown("**What came back**")
        parsed = call.get("parsed")
        if phase == "rubric":
            _rubric_reply(call, parsed)
        elif phase == "brief":
            _brief_reply(call, parsed)
        elif phase == "select":
            _select_reply(call, prev, parsed, rec_id, rubric)
        elif phase in ("finalize", "verify"):
            _final_reply(call, parsed, extra, rubric)
        elif phase == "finalize/verify":
            st.caption("finalize or verify reply (unlabeled in this engine version)")
            st.code(
                call.get("reply") or "", language="json", wrap_lines=True, height=300
            )
        elif phase == "seed":
            st.caption("the seed is an observation, not a model call")
        reply = call.get("reply")
        if reply and phase != "finalize/verify":
            with st.expander("raw reply", expanded=False):
                st.code(reply, language=None, wrap_lines=True, height=300)


def _rubric_reply(call: dict, parsed: dict | None) -> None:
    """The RUBRIC call of a rubric engine: slots, seed candidates, opening query."""
    if not parsed:
        st.error(
            "The rubric reply did not parse: the run has no slots, so coverage "
            "cannot end it early and every step runs without a target."
        )
        st.code(call.get("reply") or "", language=None, wrap_lines=True, height=300)
        return
    slots = parsed.get("slots") or []
    st.markdown("**evidence slots** (a complete answer fills every one)")
    for i, slot in enumerate(slots, 1):
        st.markdown(f"{i}. {slot}")
    if not slots:
        st.caption("(none)")
    candidates = parsed.get("candidates") or []
    if candidates:
        st.markdown("**seed candidates** (names the vector search is run on)")
        st.markdown(" · ".join(f"`{c}`" for c in candidates))
    opening = parsed.get("opening_query")
    st.markdown(
        f"**opening query:** `{opening}`" if opening else "**opening query:** none"
    )


def _brief_reply(call: dict, parsed: dict | None) -> None:
    if not parsed:
        st.code(call.get("reply") or "", language=None, wrap_lines=True, height=400)
        return
    st.markdown(f"**expanded question:** {parsed.get('expanded_question', '')}")
    if parsed.get("answer_shape"):
        st.caption(f"answer shape: {parsed['answer_shape']}")
    for name in ("slots", "priors", "terms", "find"):
        items = parsed.get(name) or []
        if items:
            st.markdown(f"**{name}**")
            for i, it in enumerate(items, 1):
                st.markdown(f"{i}. {it}" if name == "slots" else f"- {it}")
    if parsed.get("why"):
        st.caption(f"why: {parsed['why']}")
    if parsed.get("context_chars"):
        st.caption(
            f"brief context: {parsed['context_chars']:,} chars (pool + the located sections' views)"
        )


def _select_reply(
    call: dict,
    prev: dict | None,
    parsed: dict | None,
    rec_id: str | None,
    rubric: bool = False,
) -> None:
    thought = (parsed or {}).get("thought") or call.get("thought") or ""
    if thought:
        st.markdown(f"**thought:** {thought}")
    if call.get("reply") is not None and parsed is None and has_prompt(call):
        st.error(
            "UNPARSEABLE reply — the engine found no action in it and asked for "
            "the reply format again"
        )

    pins = (parsed or {}).get("pins") or []
    notes = call.get("notes") or []
    if pins or notes:
        rows = []
        for p in pins:
            chunk = str(p.get("chunk") or "")[:8]
            verdict = _verdict_for(chunk, p.get("slot"), notes)
            rows.append({
                "slot": p.get("slot"),
                "chunk": chunk,
                "anchor": p.get("anchor"),
                "verdict": verdict,
            })
        if rows:
            st.markdown("**pins**")
            df = pd.DataFrame(rows)
            st.dataframe(
                df.style.apply(
                    lambda r: [
                        "background-color: #fde8e7"
                        if "REJECTED" in str(r["verdict"])
                        else ""
                        for _ in r
                    ],
                    axis=1,
                ),
                hide_index=True,
                width="stretch",
            )
        other = [
            n
            for n in notes
            if not n.startswith("PINNED") and not n.startswith("PIN REJECTED")
        ]
        for n in other:
            st.caption(n)
        if not rows:
            for n in notes:
                if n not in other:
                    st.caption(n)
    absent = (parsed or {}).get("absent") or []
    if absent:
        st.markdown(
            "**absent claims:** "
            + "; ".join(
                f"slot {a.get('slot')} (searched {a.get('searched')})" for a in absent
            )
        )
    new_slots = (parsed or {}).get("new_slots") or []
    if new_slots:
        st.markdown("**new slots:** " + "; ".join(map(str, new_slots)))

    action = call.get("action")
    if action:
        st.markdown(f"**action:** `{_action_text(action)}`")
        if action.get("verb") == "ANSWER" and action.get("conclusion"):
            st.caption(action["conclusion"])
    obs = call.get("observation")
    if obs:
        label = f"observation ({len(obs):,} chars"
        if call.get("truncated_in_trail"):
            label += "; truncated to OBS_CAP in the trail the next step saw"
        label += ")"
        with st.expander(label, expanded=True):
            st.code(obs, language=None, wrap_lines=True, height=300)

    after = call.get("ledger_after")
    if after is not None:
        before = (prev or {}).get("ledger_after") if prev else None
        changed = ledger_diff(before, after)
        settled = sum(1 for s in after if s.get("status") != "open")
        if rubric:
            st.markdown(
                f"**rubric slots after this step** — {settled}/{len(after)} filled "
                "(by the model's own COVERAGE line)"
                + (f", newly filled: {sorted(changed)}" if changed else "")
            )
        else:
            st.markdown(
                f"**ledger after this step** — {settled}/{len(after)} settled"
                + (f", newly settled: {sorted(changed)}" if changed else "")
            )
        for s in after:
            tag = "" if s.get("core", True) else " (added)"
            mark = "●" if s.get("n") in changed else "○"
            status = str(s.get("status") or "open").upper()
            st.markdown(f"{mark} **{s.get('n')}.** {s.get('text')}{tag} — {status}")
            for q in s.get("quotes") or []:
                st.markdown(
                    f"&nbsp;&nbsp;&nbsp;&nbsp;CHUNK `{(q.get('chunk_id') or '')[:8]}` ({q.get('pages') or 'no pages'}; {q.get('section')}): “{q.get('text')}”"
                )
            if s.get("status") == "absent" and s.get("searched"):
                st.caption("searched: " + ", ".join(map(str, s["searched"])))


def has_prompt(call: dict) -> bool:
    return bool(call.get("prompt"))


def _verdict_for(chunk: str, slot: Any, notes: list[str]) -> str:
    for n in notes:
        if n.startswith("PINNED") and f"slot {slot} " in n and chunk and chunk in n:
            return "PINNED"
        if n.startswith("PINNED") and f"slot {slot} " in n:
            return "PINNED"
    for n in notes:
        if "REJECTED" in n and ((chunk and chunk in n) or f"slot {slot}" in n):
            return n
    rejected = [n for n in notes if "REJECTED" in n]
    return (
        rejected[0]
        if rejected and not any(n.startswith("PINNED") for n in notes)
        else "?"
    )


def _final_reply(
    call: dict, parsed: dict | None, extra: dict, rubric: bool = False
) -> None:
    phase = call.get("phase")
    if phase == "finalize" and rubric:
        st.caption(
            "the last step chose ANSWER but wrote no answer after it, so the "
            "engine asked for the answer itself from the whole trail; this "
            "reply is the run's answer"
        )
        for n in call.get("notes") or []:
            st.warning(n)
        st.markdown(call.get("reply") or "(empty reply)")
        return
    if phase == "finalize":
        st.caption(
            "the step budget ran out without ANSWER; the model concluded from the ledger"
        )
    if parsed:
        if phase == "verify":
            verify = extra.get("verify") or {}
            before, after = verify.get("before") or {}, verify.get("after") or {}
            c1, c2 = st.columns(2)
            c1.markdown(f"**draft:** {before.get('determination', '?')}")
            c1.caption(before.get("conclusion") or "(none)")
            c2.markdown(
                f"**verified:** {after.get('determination', parsed.get('determination', '?'))}"
            )
            c2.caption(after.get("conclusion") or parsed.get("conclusion") or "(none)")
            st.markdown(
                ("**changed** — " if parsed.get("changed") else "**kept** — ")
                + str(parsed.get("why") or "")
            )
        else:
            st.markdown(f"**determination:** {parsed.get('determination')}")
            st.caption(parsed.get("conclusion") or "")
    else:
        st.code(call.get("reply") or "", language=None, wrap_lines=True, height=300)


def _parts_bar(parts: dict) -> None:
    total = sum(v for v in parts.values() if isinstance(v, (int, float))) or 1
    fig = go.Figure()
    for part in PART_ORDER:
        v = parts.get(part)
        if not v:
            continue
        fig.add_trace(
            go.Bar(
                x=[v],
                y=[""],
                orientation="h",
                name=part,
                marker={
                    "color": PART_COLORS[part],
                    "line": {"color": theme.SURFACE, "width": 2},
                },
                text=f"{part} {v / total:.0%}" if v / total >= 0.08 else "",
                textposition="inside",
                insidetextanchor="middle",
                textfont={"color": "#ffffff", "size": 11},
                hovertemplate=f"{part}: %{{x:,}} chars<extra></extra>",
            )
        )
    fig.update_layout(
        **theme.plotly_layout(
            barmode="stack",
            height=70,
            margin={"l": 0, "r": 0, "t": 0, "b": 0},
            xaxis={"visible": False},
            yaxis={"visible": False},
            showlegend=False,
        )
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def _window_chart(calls: list[dict], rubric: bool = False) -> None:
    st.markdown(
        "**Context window per call** — prompt size, stacked by block for the steps"
    )
    labels = [call_label(c) for c in calls]
    fig = go.Figure()
    for part in PART_ORDER:
        ys = [(c.get("parts") or {}).get(part) or 0 for c in calls]
        if not any(ys):
            continue
        fig.add_trace(
            go.Bar(
                name=part,
                x=labels,
                y=ys,
                marker={
                    "color": PART_COLORS[part],
                    "line": {"color": theme.SURFACE, "width": 2},
                },
                hovertemplate=f"%{{x}} · {part}: %{{y:,}} chars<extra></extra>",
            )
        )
    other = [0 if c.get("parts") else (c.get("prompt_chars") or 0) for c in calls]
    if any(other):
        fig.add_trace(
            go.Bar(
                name="whole prompt (rubric / brief / finalize / verify)",
                x=labels,
                y=other,
                marker={
                    "color": theme.GRAY,
                    "line": {"color": theme.SURFACE, "width": 2},
                },
                hovertemplate="%{x}: %{y:,} chars<extra></extra>",
            )
        )
    totals = [c.get("prompt_chars") or 0 for c in calls]
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=totals,
            mode="text",
            text=[f"{t:,}" for t in totals],
            textposition="top center",
            textfont={"color": theme.INK_2, "size": 11},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.update_layout(
        **theme.plotly_layout(
            barmode="stack",
            height=320,
            showlegend=True,
            legend={"orientation": "h", "y": -0.2},
            yaxis={"title": "chars", "gridcolor": theme.GRID, "rangemode": "tozero"},
            xaxis={"gridcolor": theme.SURFACE},
        )
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "The header and the rubric are the same on every step; what grows is the "
        "observations block, which holds the last few trail entries (the engine's "
        "trail window), so the prompt levels off once the window is full."
        if rubric
        else "The pool and the ledger are shown in full on every step, so the window is flat; what grows is the "
        "ledger as quotes are pinned and the observation window (the last TRAIL_WINDOW observations)."
    )
    with st.expander("as a table", expanded=False):
        st.dataframe(parts_table(calls), hide_index=True, width="stretch")


def find_in_context(rec: dict) -> None:
    rubric = is_rubric_engine(rec)
    st.markdown(
        "**Find in context** (hop: observations · prompts)"
        if rubric
        else "**Find in context** (hop: pool · observations · ledger quotes · prompts)"
    )
    raw = st.text_input(
        "terms (comma-separated; a row counts when it contains any of them)",
        key=f"find_{rec.get('id')}",
        placeholder="e.g. Samsung, primary foundry",
    )
    if not raw.strip():
        st.caption(
            "Type the fact the answer needed. In no observation → traversal miss: "
            "no action surfaced it. In an observation → the model was shown it; a "
            "wrong answer is a reasoning miss."
            if rubric
            else "Type the fact the answer needed. Nowhere → harvest miss. In the pool or an "
            "observation but not pinned → selection miss. Pinned but wrong → reasoning miss."
        )
        return
    rows = search_rows(rec)
    hits = find_hits(rows, raw.split(","))
    kind, sentence = classify(hits, rec)
    (
        st.error
        if kind in ("harvest", "traversal")
        else st.success
        if kind == "reasoning"
        else st.warning
    )(sentence)
    if not hits.empty:
        counts = hits.groupby("where").size().to_dict()
        st.caption(" · ".join(f"{w} {n}" for w, n in counts.items()))
        show = hits.copy()
        show["text"] = show["text"].str.slice(0, 400)
        st.dataframe(show, hide_index=True, width="stretch")
