"""hop_v4 — hop_v3 + the SPLITS verb (BUILD 7): per-filer disclosure tables.

Self-contained like hop_v3 (no imports from other hop modules or ab/).

BUILD 7 (SPLITS): the claims layer had per-predicate views (ROLES), cross-filer
views (SHARED), and per-pair views (EDGES | TYPE) — but no per-FILER view.
SPLITS <filer> dumps one filer's REVENUE_SPLIT claims verbatim in one shot;
SPLITS * sweeps all six filers. An EMPTY table is a POSITIVE observation of
absence — the fix for the absence-verification stall that killed PQ5 on every
engine (the agent could never prove "QRVO quantifies no China revenue", so it
looped hunting for it). Filer-keyed rather than geo-keyed so the fragmented
geo nodes (CHINA / CHINA (INCLUDING HONG KONG) / GREATER CHINA) never need
reconciling. The rubric router learns one new shape: "which filers quantify a
revenue breakdown/exposure" -> opening_query "SPLITS *".

Earlier builds, unchanged from hop_v3:
  1. rubric/HyDE seed  2. coverage termination  3. backtracking frontier
  4. ROLES set queries  5. SHARED + stall escalation  6. rubric-time opening query

Pred vocabulary (LLM-emitted at extraction; 0.1% UNTYPED):
  CUSTOMER_OF SUPPLIER_OF COMPETITOR_OF PARTNER_OF DEPENDS_ON PRODUCES
  IMPACTS SUBJECT_TO PARTY_TO OPERATES_IN REVENUE_SPLIT RELATED_TO
v1-era labels remap gracefully (NEGATIVELY_IMPACTS -> IMPACTS, MANUFACTURES_IN
-> SUPPLIER_OF) via keyword fallback.

Question suite: --pq1..--pq8 (golds in sec10k_pred_gold.md). Home batch
2026-07-28 scored ~5.8/8; failures were the absence-verification stall (pq5),
sweep step-budget (pq4), and one empty-ANSWER fumble (pq3).

Usage (from my-project/):
    uv run --no-sync python -m query.hop.v4 --pq5
    uv run --no-sync python -m query.hop.v4 "question ..."
    uv run --no-sync python -m query.hop.v4 --batch
    uv run --no-sync python -m query.hop.v4 --seed-only --pq5

Every question is logged through query/query_log.py to
<index>/query_runs/<timestamp>_<label>/qNNN.json: the answer plus a
``reasoning_trace`` holding every model call (prompt, reply, parsed thought /
coverage / action, the observation that came back, the rubric slots after the
step). pipeline-viz's Query runs view renders it. --no-log turns it off.

Needs: <variant>/entities|relationships|text_units|documents|edge_claims.parquet,
<variant>/lancedb (entity_description + text_unit_text tables), and the ROOT
my-project/settings.yaml pointing at a completion endpoint (env
GRAPHRAG_API_KEY / WORK_LLM_BASE / WORK_LLM_MODEL on the work setup).
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from pathlib import Path

if __package__ in (None, ""):  # direct-file execution: make `query` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from query import loaders
from query.loaders import (
    canonical_title,
    excerpt,
    get_config,
    load_corpus,
    load_entity_store,
    load_graph,
    text_recover,
)

_CORPUS = load_corpus()
FILERS: dict[str, str] = _CORPUS["filers"]
_FILER_TICKERS = ", ".join(FILERS)
_FILER_COUNT = len(FILERS)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MAX_STEPS = 14
EDGE_MENU_CAP = 25
TRAIL_WINDOW = (
    14  # retain all steps in a run so early evidence isn't evicted before ANSWER
)
METHOD = "hop_v4"

# ---------------------------------------------------------------------------
# Predicate vocabulary (pred graph)
# ---------------------------------------------------------------------------

PRED_TYPES = [
    "CUSTOMER_OF",
    "SUPPLIER_OF",
    "COMPETITOR_OF",
    "PARTNER_OF",
    "DEPENDS_ON",
    "PRODUCES",
    "IMPACTS",
    "SUBJECT_TO",
    "PARTY_TO",
    "OPERATES_IN",
    "REVENUE_SPLIT",
    "RELATED_TO",
]

KEYWORD_TO_PREDICATE = {
    "customer": "CUSTOMER_OF",
    "client": "CUSTOMER_OF",
    "competitor": "COMPETITOR_OF",
    "compet": "COMPETITOR_OF",
    "rival": "COMPETITOR_OF",
    "supplier": "SUPPLIER_OF",
    "supply": "SUPPLIER_OF",
    "foundry": "SUPPLIER_OF",
    "assembly": "SUPPLIER_OF",
    "manufactur": "SUPPLIER_OF",
    "fabricat": "SUPPLIER_OF",
    "partner": "PARTNER_OF",
    "joint venture": "PARTNER_OF",
    "collaborat": "PARTNER_OF",
    "regulation": "SUBJECT_TO",
    "regulatory": "SUBJECT_TO",
    "tariff": "SUBJECT_TO",
    "export": "SUBJECT_TO",
    "lawsuit": "PARTY_TO",
    "litigation": "PARTY_TO",
    "acquisition": "PARTY_TO",
    "merger": "PARTY_TO",
    "acquire": "PARTY_TO",
    "agreement": "PARTY_TO",
    "depend": "DEPENDS_ON",
    "reliance": "DEPENDS_ON",
    "rely": "DEPENDS_ON",
    "product": "PRODUCES",
    "produce": "PRODUCES",
    "offers": "PRODUCES",
    "makes": "PRODUCES",
    "technology": "PRODUCES",
    "operates": "OPERATES_IN",
    "location": "OPERATES_IN",
    "geography": "OPERATES_IN",
    "facility": "OPERATES_IN",
    "impact": "IMPACTS",
    "affect": "IMPACTS",
    "adverse": "IMPACTS",
    "risk": "IMPACTS",
    "negative": "IMPACTS",
    "positive": "IMPACTS",
    "growth": "IMPACTS",
    "exposure": "IMPACTS",
    "revenue": "REVENUE_SPLIT",
    "segment": "REVENUE_SPLIT",
    "split": "REVENUE_SPLIT",
    "breakdown": "REVENUE_SPLIT",
    "mix": "REVENUE_SPLIT",
    "related": "RELATED_TO",
}
_ALL_PREDICATES = set(PRED_TYPES) | {"UNTYPED"}


def resolve_predicate(term: str) -> str | None:
    """Map a filter term to a predicate label, or None to fall back to substring."""
    direct = term.strip().upper().replace(" ", "_").replace("-", "_")
    if direct in _ALL_PREDICATES:
        return direct
    tl = term.strip().lower()
    for kw, pred in KEYWORD_TO_PREDICATE.items():
        if kw in tl:
            return pred
    return None


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM = f"""You are navigating a knowledge graph built from SEC 10-K filings of {_FILER_COUNT} companies ({_FILER_TICKERS}) to answer a question.

You act in small steps. Each step, reply in EXACTLY this format (three lines):
THOUGHT: <one short sentence: what you learned / what you need next>
COVERAGE: <for each slot number, =yes if the TRAIL now establishes it, else =no — e.g. 1=yes 2=no>
ACTION: <one of>
  SEARCH <term>              find entities whose name contains <term>
  VISIT <ENTITY NAME>        move to that entity and see its top connections
  EDGES <ENTITY NAME> | <term>   show ONLY that entity's edges whose text contains <term> (use this on big hub nodes, e.g. EDGES QUALCOMM | customer)
  READ <ENTITY A> | <ENTITY B>   show the ORIGINAL FILING TEXT the edge(s) between A and B were extracted from — the authoritative source for exact percentages and dollar amounts
  TEXT <search query>        semantic search over the filing chunks directly — use ONLY when you believe a fact exists but no edge shows it
  ANSWER <final answer>      answer the question, citing what the trail showed

Rules:
- One action per step. Entity names must be copied EXACTLY as shown (filer tickers like QCOM or CRUS are also accepted).
- Big company nodes have hundreds of edges. VISIT shows an EDGE TYPES line listing this node's relation types (e.g. CUSTOMER_OF(12) COMPETITOR_OF(8)). To see all edges of one type, use EDGES <name> | <TYPE>, e.g. EDGES QUALCOMM | CUSTOMER_OF — this finds them by RELATION TYPE, so it catches edges whose wording never says "customer" (like "accounted for 10% of revenue"). Available types: CUSTOMER_OF, SUPPLIER_OF, COMPETITOR_OF, PARTNER_OF, DEPENDS_ON, PRODUCES, IMPACTS, SUBJECT_TO, PARTY_TO, OPERATES_IN, REVENUE_SPLIT, RELATED_TO.
- Revenue percentages by geography/segment/product/channel live on REVENUE_SPLIT edges; a NAMED customer's share lives on CUSTOMER_OF edges.
- When an edge is relevant but lacks the exact figure you need, use READ A | B — the source text has the number even when the edge summary lost it.
- Nodes with generic names (COMPETITORS, CUSTOMERS, LICENSEES, THIRD-PARTY SUPPLIERS) mix many companies' facts — prefer edges between two NAMED companies as evidence.
- Collect evidence across MULTIPLE companies when the question needs it; do not answer from the first fact you find.
- When the trail contains enough evidence, ANSWER with a direct conclusion. Include specific figures VERBATIM from the source text or edges."""

EXTRA_ACTIONS = """EXTRA ACTIONS (deterministic set queries — reach for these on "which entity plays multiple roles", "shared by more than one company", or intersection questions instead of visiting nodes one by one):
  ROLES <TYPE>                 list EVERY entity that plays this role across the whole corpus, with the filers that disclose it (e.g. ROLES CUSTOMER_OF -> APPLE: CRUS,QCOM,QRVO,SWKS | SAMSUNG: QCOM,SWKS ...). Corpus filers are tagged [FILER]. Use this to gather the candidate SET for one role.
  ROLES <T1> & <T2> & <T3>     entities that play ALL those roles at once — the INTERSECTION. For "one company that is a customer AND a supplier AND a competitor", run ROLES CUSTOMER_OF & SUPPLIER_OF & COMPETITOR_OF and the answer is the entity in the intersection.
  SHARED <TYPE> [<TYPE2> ...] [N]   entities that play any of the given role types for AT LEAST N different filers (default N=2), scopes unioned — the direct answer to "which providers/customers serve more than one company". Supply-side providers are split across SUPPLIER_OF and DEPENDS_ON in this graph, so for foundry/assembly/test questions run `SHARED SUPPLIER_OF DEPENDS_ON`.
  SPLITS <filer|*> [| <term>]  ALL of one filer's quantified revenue-breakdown disclosures (REVENUE_SPLIT: geography, segment, product line, channel) verbatim in one shot; `SPLITS *` sweeps every filer, and `SPLITS * | <term>` filters across ALL rows before truncation (e.g. `SPLITS * | China`). An EMPTY table is PROOF that filer quantifies no matching breakdown — cite it as the absence, do not keep searching.
Available TYPEs: CUSTOMER_OF, SUPPLIER_OF, COMPETITOR_OF, PARTNER_OF, DEPENDS_ON, SUBJECT_TO, PARTY_TO, PRODUCES, IMPACTS, OPERATES_IN, REVENUE_SPLIT."""

# Asked once, when the model ends the run with ACTION: ANSWER but writes no
# answer after it (see is_placeholder_answer), or when MAX_STEPS runs out.
FINALIZE_PROMPT = (
    f"You explored a knowledge graph built from SEC 10-K filings of {_FILER_COUNT} companies ({_FILER_TICKERS}) to answer a question. The exploration is finished. Write the final answer now.\n\n"
    """QUESTION: {question}

{rubric_block}

TRAIL (everything your actions returned, most recent last):
{trail_text}

YOUR LAST THOUGHT: {thought}

Write the answer itself: a direct conclusion that addresses every rubric slot, naming the companies and quoting figures VERBATIM from the trail. Use only what the trail shows. Do not describe what you are going to do, do not repeat these instructions, and do not write THOUGHT, COVERAGE or ACTION lines."""
)

# The ANSWER line of the action menu in SYSTEM, as a model echoes it back.
_ANSWER_MENU_TEXT = "answer the question citing what the trail showed"


def is_placeholder_answer(text: str) -> bool:
    """Whether the text after ACTION: ANSWER is not an answer at all.

    The action menu reads ``ANSWER <final answer>   answer the question,
    citing what the trail showed``. A model that has the answer in its THOUGHT
    sometimes ends the run by copying that line instead of writing the answer:
    ``ACTION: ANSWER the question, citing what the trail showed.`` An empty
    ANSWER and the literal ``<final answer>`` are the same slip.
    """
    words = re.sub(r"[^a-z ]+", " ", text.lower()).split()
    if not words:
        return True
    flat = " ".join(words)
    if flat in (
        "final answer",
        "the final answer",
        "your final answer",
        "the question",
        "question",
    ):
        return True
    menu = _ANSWER_MENU_TEXT
    return flat in (menu, menu.removeprefix("answer ")) or (
        len(words) <= 12 and menu.removeprefix("answer ") in flat
    )


def strip_menu_echo(text: str) -> tuple[str, bool]:
    """Drop the menu wording when a real answer follows it.

    The other form of the same slip: ``ACTION: ANSWER the question, citing
    what the trail showed.`` and then, on the following lines, ``ANSWER: <the
    actual answer>``. Returns the answer without the echoed first line and
    whether anything was dropped. A text that is only the menu wording is left
    alone (``is_placeholder_answer`` handles it).
    """
    first, _, remainder = text.strip().partition("\n")
    remainder = clean_final_answer(remainder)
    if (
        remainder
        and is_placeholder_answer(first)
        and not is_placeholder_answer(remainder)
    ):
        return remainder, True
    return text.strip(), False


def clean_final_answer(text: str) -> str:
    """Drop a leading ANSWER / ACTION: ANSWER label a model may still write."""
    return re.sub(
        r"^\s*(?:ACTION:\s*)?(?:FINAL\s+)?ANSWER\s*:?\s*", "", text, flags=re.I
    ).strip()


RUBRIC_PROMPT = (
    f"A question will be answered from SEC 10-K filings of {_FILER_COUNT} companies (tickers: {_FILER_TICKERS}).\n\n"
    """QUESTION: {question}

Return ONLY a JSON object (no markdown, no code fences) with three keys:
  "slots": a list of the distinct things a COMPLETE answer must establish. Each a short phrase. For a multi-part question, one slot per part.
  "candidates": 4-10 SPECIFIC named entities (companies / organizations, not the filers' own tickers unless clearly relevant) that are plausibly part of the answer. Guess boldly — these are only retrieval seeds, not commitments. Include the likely answer entity if you can infer it.
  "opening_query": a single deterministic set-query to run FIRST, or "" if none fits. Use it ONLY when the question shape is one of:
    - one entity that plays SEVERAL roles at once ("a company that is a customer AND a supplier AND a competitor") -> "ROLES <T1> & <T2> & <T3>" (the answer is the intersection)
    - which entities are SHARED across more than one filer ("which providers serve more than one company") -> "SHARED <TYPE> [<TYPE2>]" (for foundry/assembly/test providers use "SHARED SUPPLIER_OF DEPENDS_ON")
    - which filers name a specific counterparty in a role, or single-customer concentration ("which companies name X as a customer", "which filers disclose a single end customer accounting for a large share of revenue") -> "ROLES <TYPE>" (e.g. "ROLES CUSTOMER_OF")
    - which filers QUANTIFY a revenue breakdown or exposure by geography, region, segment, product, or channel (e.g. "which filers quantify China revenue") -> "SPLITS * | <topic>" if a specific region/segment/topic is named (e.g. "SPLITS * | China"), otherwise "SPLITS *" (dumps every filer's quantified revenue-split disclosures; empty = that filer has none)
   Role TYPEs: CUSTOMER_OF, SUPPLIER_OF, COMPETITOR_OF, PARTNER_OF, DEPENDS_ON, SUBJECT_TO, PARTY_TO. For any other shape (single-entity lookup, event, temporal, chain) set "opening_query": "".

Example for "one company that is a customer, a foundry supplier, and a competitor":
{{"slots": ["the company", "the customer role + filers", "the supplier role + filer", "the competitor role + filers"], "candidates": ["Samsung Electronics", "TSMC", "Intel"], "opening_query": "ROLES CUSTOMER_OF & SUPPLIER_OF & COMPETITOR_OF"}}

JSON only."""
)

# Generic hub nouns excluded from ROLES/SHARED tables so NAMED counterparties
# surface instead of aggregation nodes (hop_v2 base set + pred-graph hubs).
GENERIC_ROLE_NOUNS = {
    "CUSTOMERS",
    "CUSTOMER",
    "SUPPLIERS",
    "SUPPLIER",
    "COMPETITORS",
    "COMPETITOR",
    "DISTRIBUTORS",
    "DISTRIBUTOR",
    "CLIENTS",
    "OEMS",
    "OEM",
    "THIRD PARTIES",
    "THIRD-PARTY SUPPLIERS",
    "FOUNDRIES",
    "VENDORS",
    "CONTRACT MANUFACTURERS",
    "KEY CUSTOMERS",
    "LARGE CUSTOMERS",
    "END CUSTOMERS",
    "RESELLERS",
    "THE COMPANY",
    '"THE COMPANY"',
    "WAFER FOUNDRIES",
    "ASSEMBLY AND TEST CONTRACTORS",
    "ASSEMBLY AND TEST PROVIDERS",
    "ASSEMBLY AND TEST SUBCONTRACTORS",
    "SEMICONDUCTOR ASSEMBLY AND TEST PROVIDERS",
    "LICENSEES",
    "PARTNERS",
    "BUSINESS PARTNERS",
    "CHANNEL PARTNERS",
    "MANUFACTURING PARTNERS",
    "THIRD-PARTY FOUNDRIES",
    "EXTERNAL FOUNDRIES",
    "EXTERNAL SUPPLIERS",
    "COMPONENT SUPPLIERS",
    "SERVICE PROVIDERS",
    "THIRD-PARTY SERVICE PROVIDERS",
    "THIRD-PARTY SOFTWARE DEVELOPERS",
    "LOGISTICS PROVIDERS",
    "CLOUD PROVIDERS",
    "CONTRACTORS",
    "SUBCONTRACTORS",
    "MANUFACTURERS",
    "SYSTEM INTEGRATORS",
    "LENDERS",
    "GOVERNMENTS",
    "MANAGEMENT",
    "SENIOR MANAGEMENT",
    "EXECUTIVE OFFICERS",
    "INVESTORS",
    "BOARD OF DIRECTORS",
    "STOCKHOLDERS",
    "GOVERNMENT AGENCIES",
    "GOVERNMENTAL AUTHORITIES",
    "GOVERNMENTAL ENTITIES",
    "TECHNOLOGY INDUSTRY",
    "UNNAMED COMPETITORS",
}

# ---------------------------------------------------------------------------
# Question suite (golds: sec10k_pred_gold.md)
# ---------------------------------------------------------------------------

PRED_QUESTIONS: list[str] = _CORPUS["pred_questions"]
PQ = {f"--pq{i}": q for i, q in enumerate(PRED_QUESTIONS, 1)}

# ---------------------------------------------------------------------------
# Graph loading (inlined from hop_traversal)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Observations (inlined from hop_traversal)
# ---------------------------------------------------------------------------


def observe_read(
    a: str, b: str, edge_sources: dict, chunks: dict, chunk_doc: dict
) -> str:
    ids = edge_sources.get(frozenset((a, b)), [])
    if not ids:
        return f"READ {a} | {b}: no edge between these entities (or no source recorded). Use TEXT to search the filings directly."
    seen, lines = set(), [f"READ {a} | {b} — source text behind the edge(s):"]
    for cid in ids:
        if cid in seen or cid not in chunks:
            continue
        seen.add(cid)
        terms = [w for n in (a, b) for w in n.split() if len(w) > 3]
        lines.append(
            f"  CHUNK {cid[:8]} [from {chunk_doc.get(cid, '?')}]: "
            f'"{excerpt(chunks[cid], terms)}"'
        )
        if len(seen) == 2:
            break
    return "\n".join(lines)


def _claims(node: str, other: str, cmap: dict) -> dict:
    return cmap.get(frozenset((node, other)), {})


def _dominant(node: str, other: str, cmap: dict) -> str:
    c = _claims(node, other, cmap)
    return max(c, key=lambda p: len(c[p])) if c else ""


# Quantified financial figures (dollar amounts / percentages / scale units) —
# deliberately excludes bare four-digit years like "2025" so qualitative YoY
# prose does not outrank actual disclosures such as "$64,377 million" or "17%".
_QUANT = re.compile(
    r"\$\s*\d|"
    r"\d+(?:\.\d+)?\s*(?:%|percent|million|billion|thousand)\b|"
    r"\b(?:ten|10)\s*(?:%|percent)\b",
    re.I,
)
_STRONG = re.compile(
    r"\$\s*\d|"
    r"\d+(?:\.\d+)?\s*(?:%|percent|million|billion|thousand)\b|"
    r"largest|accounted for|constitut|majority|sole|primary|"
    r"more than ten|greater than 10",
    re.I,
)


def _claim_score(claims: list[tuple[str, str]]) -> int:
    return sum(
        (2 if _QUANT.search(s) else 1) if _STRONG.search(s) else 0 for s, _ in claims
    )


def _rep_claim(claims: list[tuple[str, str]]) -> str:
    best, scope = next(
        ((s, sc) for s, sc in claims if _QUANT.search(s)),
        next(
            ((s, sc) for s, sc in claims if _STRONG.search(s)),
            claims[0],
        ),
    )
    return f"[{scope}] {best[:200]}"


def observe_visit(node: str, adj: dict, desc: dict, cmap: dict) -> str:
    edges = sorted(adj.get(node, []), key=lambda x: -x[2])
    lines = [f"NODE: {node} — {desc.get(node, '(no description)')}"]
    by_pred: dict[str, int] = {}
    for other, _d, _w in edges:
        dom = _dominant(node, other, cmap)
        if dom:
            by_pred[dom] = by_pred.get(dom, 0) + 1
    if by_pred:
        summary = "  ".join(
            f"{p}({n})" for p, n in sorted(by_pred.items(), key=lambda x: -x[1])
        )
        lines.append(f"EDGE TYPES: {summary}")
        lines.append(f"  (drill with EDGES {node} | <TYPE>, e.g. | CUSTOMER_OF)")
    lines.append(f"EDGES ({min(len(edges), EDGE_MENU_CAP)} of {len(edges)}):")
    for other, d, _w in edges[:EDGE_MENU_CAP]:
        tag = f"[{_dominant(node, other, cmap)}] "
        lines.append(f"  -> {other}: {tag}{d}")
    if len(edges) > EDGE_MENU_CAP:
        lines.append(f"  (+{len(edges) - EDGE_MENU_CAP} more edges not shown)")
    return "\n".join(lines)


def observe_edges_filter(
    node: str, term: str, adj: dict, desc: dict, cmap: dict
) -> str:
    pred = resolve_predicate(term)
    if pred:
        hits = []
        for other, _d, w in adj.get(node, []):
            claims = _claims(node, other, cmap).get(pred)
            if claims:
                hits.append((
                    other,
                    _rep_claim(claims),
                    _claim_score(claims),
                    len(claims),
                    w,
                ))
        hits.sort(key=lambda x: (-x[2], -x[3], -x[4]))
        mode = f"type {pred}"
        if not hits:
            return (
                f"EDGES {node} | {mode}: no edges of this type. "
                f"VISIT {node} to see its EDGE TYPES."
            )
        lines = [f"EDGES {node} | {mode}: {len(hits)} pair(s):"]
        for other, claim, _sc, n, _w in hits[:20]:
            more = f" (+{n - 1} more)" if n > 1 else ""
            lines.append(f"  -> {other}: {claim}{more}")
        if len(hits) > 20:
            lines.append(f"  (+{len(hits) - 20} more pairs)")
        return "\n".join(lines)

    term_l = term.strip().lower()
    edges = [
        (o, d, w)
        for o, d, w in adj.get(node, [])
        if term_l in d.lower() or term_l in o.lower()
    ]
    edges.sort(key=lambda x: -x[2])
    if not edges:
        return f'EDGES {node} | "{term}": no edges mention this term.'
    lines = [f'EDGES {node} | "{term}": {len(edges)} match(es):']
    for other, d, _w in edges[:20]:
        lines.append(f"  -> {other}: {d}")
    if len(edges) > 20:
        lines.append(f"  (+{len(edges) - 20} more)")
    return "\n".join(lines)


def observe_search(term: str, adj: dict, desc: dict) -> str:
    term_l = term.strip().lower()
    matches = [t for t in desc if term_l in t.lower()]
    matches.sort(key=lambda t: -len(adj.get(t, [])))
    if not matches:
        return f'SEARCH "{term}": no entity titles contain this term.'
    lines = [f'SEARCH "{term}": {len(matches)} match(es):']
    lines.extend(f"  {t} ({len(adj.get(t, []))} edges)" for t in matches[:12])
    return "\n".join(lines)


def resolve(name: str, desc: dict) -> str | None:
    name = name.strip().strip('"').strip()
    if not name:
        return None
    mapped = FILERS.get(name.upper())
    if mapped and mapped.upper() != name.upper():
        resolved_filer = resolve(mapped, desc)
        if resolved_filer:
            return resolved_filer
    if name in desc:
        return name
    folded = canonical_title(name)  # another spelling of a node that exists
    if folded in desc:
        return folded
    for t in desc:
        if t.lower() == name.lower():
            return t
    cands = [t for t in desc if name.lower() in t.lower()]
    return min(cands, key=len) if cands else None


# ---------------------------------------------------------------------------
# Builds 1/4/5/6 helpers (inlined from hop_v2)
# ---------------------------------------------------------------------------


def _parse_json(raw: str) -> dict:
    """Tolerant JSON extraction — strips ```json fences and trailing prose."""
    t = raw.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t.strip())
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


async def make_rubric(ask, question: str) -> dict:
    raw = await ask(RUBRIC_PROMPT.format(question=question))
    data = _parse_json(raw)
    slots = [str(s) for s in data.get("slots", []) if str(s).strip()]
    cands = [str(c) for c in data.get("candidates", []) if str(c).strip()]
    opening = str(data.get("opening_query", "") or "").strip()
    return {"slots": slots, "candidates": cands, "opening_query": opening, "raw": raw}


def run_set_query(oq: str, roles_index: dict, cmap: dict) -> str | None:
    verb, _, arg = oq.strip().partition(" ")
    verb = verb.upper()
    if verb == "ROLES":
        return observe_roles(arg, roles_index)
    if verb == "SHARED":
        return observe_shared(arg, roles_index)
    if verb == "SPLITS":
        return observe_splits(arg, cmap)
    return None


def seed_entities(
    candidates,
    question,
    store,
    embed_fn,
    id2title,
    adj,
    desc,
    k_per_cand: int = 3,
    cap: int = 12,
):
    # Direct name/ticker matches first so rubric-guessed companies always land
    # on their actual graph nodes instead of noisy description-embedding hits.
    direct: dict[str, int] = {}
    vec_queries: list[str] = []
    for c in candidates:
        node = resolve(c, desc)
        if node and node.upper() not in GENERIC_ROLE_NOUNS:
            direct[node] = len(adj.get(node, []))
        else:
            vec_queries.append(c)
    vec_queries.append(question)

    # Track best similarity score per vector hit so similarity isn't thrown away
    # in favor of raw graph degree.
    vec_hits: dict[str, tuple[float, int]] = {}
    for q in vec_queries:
        try:
            hits = store.similarity_search_by_text(
                q, text_embedder=embed_fn, k=k_per_cand
            )
        except Exception:
            continue
        for rank_idx, h in enumerate(hits):
            title = id2title.get(str(h.document.id))
            node = resolve(title, desc) if title else None
            if not node or node in direct:
                continue
            if node.upper() in GENERIC_ROLE_NOUNS or node.upper() in _ALL_PREDICATES:
                continue
            raw_score = getattr(h, "score", None)
            score = float(raw_score) if raw_score is not None else 1.0 / (rank_idx + 1)
            deg = len(adj.get(node, []))
            prev = vec_hits.get(node)
            if prev is None or score > prev[0]:
                vec_hits[node] = (score, deg)

    ranked_direct = sorted(direct.items(), key=lambda kv: (-kv[1], kv[0]))
    ranked_vec = [
        (node, deg)
        for node, (_score, deg) in sorted(
            vec_hits.items(), key=lambda kv: (-kv[1][0], -kv[1][1], kv[0])
        )
    ]
    return (ranked_direct + ranked_vec)[:cap]


def _filer_company_to_ticker() -> dict[str, str]:
    """Map each corpus filer's canonical (and raw) company name to its ticker."""
    out: dict[str, str] = {}
    for ticker, company in FILERS.items():
        out[company.upper()] = ticker.upper()
        out[canonical_title(company).upper()] = ticker.upper()
    return out


def _is_self_scope(ent: str, scope: str, filer_map: dict[str, str]) -> bool:
    ticker = filer_map.get(ent.upper())
    if not ticker:
        return False
    su = scope.strip().upper()
    return su == ticker or su.startswith(f"{ticker} ")


def _format_role_entity(ent: str, filer_map: dict[str, str]) -> str:
    return f"{ent} [FILER]" if ent.upper() in filer_map else ent


def build_roles_index(edge_predicates: dict, entities_df) -> dict:
    allowed = {
        canonical_title(str(r.title))
        for r in entities_df.itertuples()
        if str(r.type).upper() in {"ORGANIZATION", "PERSON"}
    }
    filer_map = _filer_company_to_ticker()
    roles: dict[str, dict[str, set]] = {}
    for pair, preds in edge_predicates.items():
        a, b = tuple(pair)
        for pred, claims in preds.items():
            scopes = {sc for _, sc in claims}
            for ent in (a, b):
                eu = ent.upper()
                if (
                    eu in GENERIC_ROLE_NOUNS
                    or eu in _ALL_PREDICATES
                    or ent not in allowed
                ):
                    continue
                # Because pairs are undirected, skip a filer's own filing scope
                # on its own node so e.g. AVGO's 10-K doesn't count as Broadcom
                # naming itself as a competitor or customer.
                ent_scopes = {
                    sc for sc in scopes if not _is_self_scope(ent, sc, filer_map)
                }
                if not ent_scopes:
                    continue
                roles.setdefault(pred, {}).setdefault(ent, set()).update(ent_scopes)
    return roles


def observe_roles(arg: str, roles_index: dict) -> str:
    preds = [
        p
        for p in (
            resolve_predicate(x.strip()) or x.strip().upper()
            for x in re.split(r"[&|,]", arg)
            if x.strip()
        )
        if p
    ]
    if not preds:
        return (
            "ROLES: name a predicate, e.g. ROLES CUSTOMER_OF. Intersect with & : "
            "ROLES CUSTOMER_OF & SUPPLIER_OF & COMPETITOR_OF."
        )
    filer_map = _filer_company_to_ticker()
    maps = [(p, roles_index.get(p, {})) for p in preds]
    if len(maps) == 1:
        p, m = maps[0]
        rows = sorted(m.items(), key=lambda kv: -len(kv[1]))
        if not rows:
            return f"ROLES {p}: no entities carry this role type."
        lines = [f"ROLES {p}: {len(rows)} entities (entity — filers that disclose it):"]
        lines += [
            f"  {_format_role_entity(e, filer_map)}: {', '.join(sorted(sc))}"
            for e, sc in rows[:25]
        ]
        if len(rows) > 25:
            lines.append(f"  (+{len(rows) - 25} more)")
        return "\n".join(lines)
    common = set(maps[0][1])
    for _, m in maps[1:]:
        common &= set(m)
    header = f"ROLES {' & '.join(preds)}: {len(common)} entit(y/ies) in ALL {len(preds)} roles:"
    if not common:
        return header + "\n  (none — try fewer/other role types)"
    ordered = sorted(common, key=lambda e: -sum(len(m.get(e, ())) for _, m in maps))
    lines = [header]
    for e in ordered[:15]:
        parts = " | ".join(f"{p}={','.join(sorted(m.get(e, [])))}" for p, m in maps)
        lines.append(f"  {_format_role_entity(e, filer_map)}: {parts}")
    return "\n".join(lines)


def observe_shared(arg: str, roles_index: dict, default_min: int = 2) -> str:
    parts = arg.replace("|", " ").split()
    min_f = default_min
    if parts and parts[-1].isdigit():
        min_f, parts = int(parts[-1]), parts[:-1]
    preds = [resolve_predicate(p) or p.upper() for p in parts]
    preds = [p for p in preds if p in roles_index]
    if not preds:
        return (
            "SHARED: name one or more role types, e.g. SHARED SUPPLIER_OF "
            "DEPENDS_ON. Types: CUSTOMER_OF, SUPPLIER_OF, COMPETITOR_OF, "
            "PARTNER_OF, DEPENDS_ON, SUBJECT_TO, PARTY_TO."
        )
    filer_map = _filer_company_to_ticker()
    merged: dict[str, set] = {}
    for p in preds:
        for ent, sc in roles_index.get(p, {}).items():
            merged.setdefault(ent, set()).update(sc)
    shared = sorted(
        ((e, sc) for e, sc in merged.items() if len(sc) >= min_f),
        key=lambda kv: -len(kv[1]),
    )
    label = "+".join(preds)
    if not shared:
        return (
            f"SHARED {label} (>={min_f} filers): none found. "
            f"Try a lower N or `ROLES {preds[0]}` to see all."
        )
    lines = [f"SHARED {label}: {len(shared)} entit(y/ies) named by >={min_f} filers:"]
    for e, sc in shared[:25]:
        lines.append(
            f"  {_format_role_entity(e, filer_map)} ({len(sc)}): {', '.join(sorted(sc))}"
        )
    if len(shared) > 25:
        lines.append(f"  (+{len(shared) - 25} more)")
    return "\n".join(lines)


# ---- BUILD 7: SPLITS — per-filer disclosure tables ----


def _splits_for(ticker: str, cmap: dict) -> list[tuple[str, str, int]]:
    """One row per counterpart: (counterpart, best statement, n_claims) of a
    filer's REVENUE_SPLIT claims. Grouping by counterpart is what keeps big
    filers readable — AVGO has 117 raw statements but only ~20 counterparts."""
    company = canonical_title(FILERS[ticker])
    raw_company = FILERS[ticker]
    by_label: dict[str, list[str]] = {}
    for pair, preds in cmap.items():
        claims = preds.get("REVENUE_SPLIT")
        if not claims:
            continue
        a, b = tuple(pair)
        if a in (company, raw_company):
            label = b
        elif b in (company, raw_company):
            label = a
        else:
            label = f"{a} / {b}"
        for stmt, scope in claims:
            if scope.upper().startswith(ticker):
                by_label.setdefault(label, []).append(stmt)
    rows = []
    for label, stmts in by_label.items():
        quant = [s for s in stmts if _QUANT.search(s)]
        strong = [s for s in stmts if _STRONG.search(s)]
        best = max(quant or strong or stmts, key=len)
        rows.append((label, best, len(stmts)))
    rows.sort(
        key=lambda r: (
            0 if _QUANT.search(r[1]) else 1,
            0 if _STRONG.search(r[1]) else 1,
            -r[2],
        )
    )
    return rows


def observe_splits(arg: str, cmap: dict) -> str:
    a, term = arg, ""
    if "|" in arg:
        a, term = (p.strip() for p in arg.split("|", 1))
    a = a.strip().strip('"').upper()
    if a in {"*", "ALL", ""}:
        tickers = list(FILERS)
    else:
        tickers = [t for t, name in FILERS.items() if t == a or a in name or name in a]
        if not tickers:
            return (
                f"SPLITS: name a filer ({_FILER_TICKERS} "
                "or its company name), or `SPLITS *` for all filers. Optional "
                "topic filter: SPLITS <filer|*> | <term>."
            )
    out = []
    for t in tickers:
        rows = _splits_for(t, cmap)
        if term:
            tl = term.lower()
            rows = [r for r in rows if tl in r[0].lower() or tl in r[1].lower()]
        label_sfx = f' matching "{term}"' if term else ""
        if not rows:
            out.append(
                f"SPLITS {t} ({FILERS[t]}): NO quantified revenue-split "
                f"disclosures{label_sfx} — this absence is verified from "
                "the complete claims table; do not keep searching."
            )
            continue
        lines = [f"SPLITS {t} ({FILERS[t]}): {len(rows)} breakdown(s){label_sfx}:"]
        for lab, stmt, n in rows[:15]:
            more = f" (+{n - 1} more)" if n > 1 else ""
            lines.append(f"  {lab}: {stmt[:190]}{more}")
        if len(rows) > 15:
            hint = "" if term else f" — filter with SPLITS {t} | <term>"
            lines.append(f"  (+{len(rows) - 15} more counterparts{hint})")
        out.append("\n".join(lines))
    return "\n".join(out)


def _seed_observation(rubric: dict, seeds) -> str:
    lines = ["EVIDENCE RUBRIC (a complete answer must establish):"]
    lines += [f"  {i}. {s}" for i, s in enumerate(rubric["slots"], 1)] or ["  (none)"]
    lines.append(
        "SUGGESTED SEEDS (entities likely relevant — VISIT one to start,"
        " or use EDGES <seed> | <TYPE>):"
    )
    lines += [f"  {t} ({n} edges)" for t, n in seeds] or ["  (none found)"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The traversal (inlined from hop_v2.traverse_v2, reports machinery removed)
# ---------------------------------------------------------------------------


async def traverse(question: str, seed_only: bool = False):
    from graphrag_llm.completion import create_completion
    from graphrag_llm.utils import CompletionMessagesBuilder

    config = get_config()
    model_config = config.get_completion_model_config("default_completion_model")
    # Deterministic decoding — kills run-to-run variance.
    model_config.call_args["temperature"] = 0
    model = create_completion(model_config)

    # The call log: one entry per model call, in order. It rides on the
    # result as result["trace"] and is what query_log / pipeline-viz show.
    calls: list[dict] = []
    last_call: dict = {}

    async def ask(prompt: str) -> str:
        messages = CompletionMessagesBuilder().add_user_message(prompt).build()
        t0 = time.monotonic()
        resp = await model.completion_async(messages=messages)
        reply = (resp.content or "").strip()
        last_call.clear()
        last_call.update(
            prompt=prompt,
            prompt_chars=len(prompt),
            reply=reply,
            reply_chars=len(reply),
            seconds=round(time.monotonic() - t0, 1),
        )
        return reply

    e, adj, desc, edge_sources, chunks, chunk_doc, edge_predicates = load_graph()
    # folded titles, so a seed hit on any spelling lands on the merged node
    id2title = {
        str(i): canonical_title(str(title))
        for i, title in zip(e["id"], e["title"], strict=True)
    }
    roles_index = build_roles_index(edge_predicates, e)
    store, embed_fn = load_entity_store(config)

    # ---- BUILD 1: rubric + HyDE seed ----
    rubric = await make_rubric(ask, question)
    calls.append({
        "phase": "rubric",
        "step": None,
        **last_call,
        "parsed": {
            "slots": rubric["slots"],
            "candidates": rubric["candidates"],
            "opening_query": rubric["opening_query"],
        }
        if rubric["slots"] or rubric["candidates"]
        else None,
    })
    seeds = seed_entities(
        rubric["candidates"], question, store, embed_fn, id2title, adj, desc
    )
    print(f"QUESTION: {question}\n{'=' * 76}")
    print("RUBRIC SLOTS:", rubric["slots"])
    print("CANDIDATES  :", rubric["candidates"])
    print("OPENING QRY :", rubric["opening_query"] or "(none)")
    print("SEEDS       :", [f"{t}({n})" for t, n in seeds])
    if seed_only:
        return {"rubric": rubric, "seeds": seeds}

    seed_obs = _seed_observation(rubric, seeds)
    # Pin [seed] and [opening query] above the sliding step window so they
    # never scroll out of context on longer traversals.
    pinned_trail: list[str] = [f"[seed] OBSERVATION:\n{seed_obs}"]
    step_trail: list[str] = []
    seen_actions: set[tuple[str, str]] = set()

    def _action_key(verb: str, arg: str) -> tuple[str, str]:
        return verb.upper(), " ".join(arg.split()).upper()

    context: dict = {
        "seed": {
            "seeds": [{"entity": title, "edges": n} for title, n in seeds],
            "candidates": [{"candidate": c} for c in rubric["candidates"]],
        },
        "seed_text": seed_obs,
        "opening_query": None,
    }

    def finish(answer: str | None, steps: int) -> dict:
        return {
            "answer": answer,
            "steps": steps,
            "rubric": rubric,
            "seeds": seeds,
            "context": context,
            "trace": {
                "engine": METHOD,
                "max_steps": MAX_STEPS,
                "trail_window": TRAIL_WINDOW,
                "calls": calls,
                "trail": [*pinned_trail, *step_trail],
            },
        }

    def ledger() -> list[dict]:
        return [
            {
                "n": i,
                "text": slot,
                "status": "filled" if coverage.get(i) else "open",
                "quotes": [],
            }
            for i, slot in enumerate(slots, 1)
        ]

    print(f"\n[seed]\n  {seed_obs.replace(chr(10), chr(10) + '  ')}")

    # ---- BUILD 6: rubric-time opening query ----
    oq = rubric["opening_query"]
    if oq:
        oq_obs = run_set_query(oq, roles_index, edge_predicates)
        context["opening_query"] = {"query": oq, "observation": oq_obs}
        if oq_obs:
            pinned_trail.append(f"[opening query: {oq}]\nOBSERVATION:\n{oq_obs}")
            oq_verb, _, oq_arg = oq.strip().partition(" ")
            seen_actions.add(_action_key(oq_verb, oq_arg))
            print(
                f"\n[opening query: {oq}]\n  {oq_obs.replace(chr(10), chr(10) + '  ')[:2000]}"
            )

    # ---- BUILD 2: rubric-slot coverage as the value function ----
    slots = rubric["slots"]
    coverage = dict.fromkeys(range(1, len(slots) + 1), False)
    rubric_block = (
        "EVIDENCE RUBRIC — a complete answer fills EVERY slot:\n"
        + "\n".join(f"  {i}. {s}" for i, s in enumerate(slots, 1))
    )

    async def _finalize(last_thought: str, *, empty_value: str | None) -> str | None:
        reply = await ask(
            FINALIZE_PROMPT.format(
                question=question,
                rubric_block=rubric_block,
                trail_text="\n\n".join([*pinned_trail, *step_trail]),
                thought=last_thought or "(none)",
            )
        )
        cleaned = clean_final_answer(reply)
        still_empty = is_placeholder_answer(cleaned)
        calls.append({
            "phase": "finalize",
            "step": None,
            **last_call,
            "parsed": None,
            "notes": ["the reply was again not an answer"] if still_empty else [],
        })
        return empty_value if still_empty else cleaned

    # ---- BUILD 3 + 5: frontier / backtracking / stall escalation ----
    seed_names = [t for t, _ in seeds]
    visited: set[str] = set()
    last_gain, prev_filled = 0, 0
    last_thought = ""

    for step in range(1, MAX_STEPS + 1):
        unfilled = [i for i, f in coverage.items() if not f]
        all_filled = bool(slots) and not unfilled
        if all_filled:
            progress = (
                "ALL RUBRIC SLOTS ARE FILLED. You MUST reply ACTION: ANSWER "
                "now, stating every slot's finding with verbatim figures."
            )
        elif slots:
            progress = (
                "UNFILLED SLOTS: "
                + "; ".join(f"#{i} ({slots[i - 1]})" for i in unfilled)
                + "\nTo fill a slot, prefer a STRUCTURAL move: VISIT a SUGGESTED "
                "SEED, or EDGES <node> | <TYPE> to enumerate a role across filers. "
                "Use TEXT only as a last resort."
            )
            if step >= 3 and step - last_gain >= 2 and step < MAX_STEPS:
                unvisited = [s for s in seed_names if resolve(s, desc) not in visited]
                used_set_verbs = {
                    v for v, _ in seen_actions if v in {"ROLES", "SHARED", "SPLITS"}
                }
                lead = f"STALLED: no new slot filled in {step - last_gain} steps. "
                hints = []
                if "SHARED" not in used_set_verbs:
                    hints.append(
                        "  - 'shared by / serves more than one company' -> SHARED <TYPE> (e.g. SHARED SUPPLIER_OF)"
                    )
                if "ROLES" not in used_set_verbs:
                    hints.append(
                        "  - 'one entity that is both X and Y' -> ROLES <T1> & <T2>, or full role membership -> ROLES <TYPE>"
                    )
                if "SPLITS" not in used_set_verbs:
                    hints.append(
                        "  - quantified revenue breakdown by geography/segment/topic -> SPLITS * | <term>"
                    )
                hints.append(
                    "  - drill into a specific entity you already saw -> VISIT <ENTITY>, EDGES <ENTITY> | <TYPE>, or READ <A> | <B>"
                )
                if unvisited:
                    hints.append(f"  - or back out to an UNTRIED seed: {unvisited[:5]}")
                hints.append(
                    "  - if the trail already holds the evidence for the question, reply ACTION: ANSWER now"
                )
                progress += (
                    f"\n\n{lead}Do NOT repeat any action already in the trail. Pick a DIFFERENT next step:\n"
                    + "\n".join(hints)
                )
        else:
            progress = ""

        shown_trail = [*pinned_trail, *step_trail[-TRAIL_WINDOW:]]
        trail_text = "\n\n".join(shown_trail)
        # The prompt in its four blocks, so the log can say how much of the
        # window each one takes.
        header = f"{SYSTEM}\n\n{EXTRA_ACTIONS}\n\nQUESTION: {question}\n\n"
        ledger_block = f"{rubric_block}\n\n"
        observations = f"TRAIL SO FAR (most recent last):\n{trail_text}\n\n"
        tail = (
            f"PROGRESS:\n{progress}\n\n"
            + (
                "You are OUT OF STEPS. Reply ACTION: ANSWER with your best "
                "conclusion from the trail — companies and figures plainly.\n"
                if step == MAX_STEPS
                else ""
            )
            + f"Step {step}/{MAX_STEPS}. Reply in this format:\n"
            "THOUGHT: <what you learned / need next>\n"
            "COVERAGE: <for each slot number, =yes if the TRAIL now establishes it, "
            "else =no — e.g. 1=yes 2=no 3=no>\n"
            "ACTION: <one action>"
        )
        prompt = header + ledger_block + observations + tail
        text = await ask(prompt)
        notes: list[str] = []
        if "STALLED:" in progress:
            notes.append(
                f"STALLED prompt: no new slot filled in {step - last_gain} steps"
            )
        if step == MAX_STEPS:
            notes.append("OUT OF STEPS prompt: the model was told to answer now")
        call: dict = {
            "phase": "select",
            "step": step,
            **last_call,
            "parts": {
                "header": len(header),
                "ledger": len(ledger_block),
                "observations": len(observations),
                "progress": len(tail),
            },
            "trail_entries_shown": len(shown_trail),
            "trail_entries_total": len(pinned_trail) + len(step_trail),
            "parsed": None,
            "thought": "",
            "action": None,
            "observation": None,
            "notes": notes,
            "ledger_after": None,
        }
        calls.append(call)

        cm = re.search(r"COVERAGE:\s*(.+)", text)
        if cm:
            for num, val in re.findall(r"(\d+)\s*=\s*(yes|no)", cm.group(1), re.I):
                if int(num) in coverage:
                    coverage[int(num)] = val.lower() == "yes"
        filled_n = sum(coverage.values())
        if filled_n > prev_filled:
            last_gain = step
        prev_filled = filled_n
        print(f"  [coverage {filled_n}/{len(slots)}]", flush=True)
        call["ledger_after"] = ledger()

        thought = ""
        tm = re.search(r"THOUGHT:\s*(.+)", text)
        if tm:
            thought = tm.group(1).splitlines()[0].strip()
            last_thought = thought
        m = re.search(
            r"ACTION:\s*(SEARCH|VISIT|EDGES|READ|TEXT|ROLES|SHARED|SPLITS|ANSWER)\s*(.*)",
            text,
            re.S,
        )
        call["thought"] = thought
        if not m:
            step_trail.append(
                f"[step {step}] (unparseable) OBSERVATION: reply in the three-line format (THOUGHT / COVERAGE / ACTION)."
            )
            print(f"\n[step {step}] RAW: {text[:160]}")
            call["observation"] = (
                "reply in the three-line format (THOUGHT / COVERAGE / ACTION)."
            )
            notes.append("UNPARSEABLE reply: no ACTION line the engine recognises")
            continue
        action_tail = m.group(2).strip().splitlines()
        verb, arg = m.group(1), (action_tail[0].strip() if action_tail else "")
        print(f"\n[step {step}] THOUGHT: {thought}\n[step {step}] ACTION: {verb} {arg}")
        call["parsed"] = {
            "thought": thought,
            "coverage": {str(i): bool(f) for i, f in coverage.items()},
        }
        call["action"] = {"verb": verb, "arg": arg}

        if verb == "ANSWER":
            rest, echoed = strip_menu_echo(text[m.end(1) :])
            if echoed:
                notes.append(
                    "MENU ECHO: the reply repeated the action menu's wording "
                    "before the answer; the engine dropped that line"
                )
            call["action"] = {"verb": "ANSWER", "arg": "", "conclusion": rest}
            if is_placeholder_answer(rest):
                # The run is over but no answer was written: ask for the
                # answer itself, once, from the whole trail.
                notes.append(
                    "PLACEHOLDER answer: the text after ANSWER was "
                    + (f"{rest!r}" if rest else "empty")
                    + "; the engine asked for the answer itself"
                )
                print(f"\n[step {step}] ANSWER carried no answer text; asking for it")
                rest = await _finalize(thought, empty_value="") or ""
            print(f"{'=' * 76}\nFINAL ANSWER (after {step} steps):\n{rest}")
            return finish(rest, step)

        key = _action_key(verb, arg)
        if key in seen_actions:
            obs = (
                f"You already ran `{verb} {arg}`. Try READ <A> | <B> for source "
                f"text, EDGES <node> | <TYPE>, or ANSWER."
            )
            notes.append(
                "REPEATED action: the engine returned a reminder instead of running it"
            )
        else:
            seen_actions.add(key)
            if verb == "SEARCH":
                obs = observe_search(arg, adj, desc)
            elif verb == "READ":
                if "|" in arg:
                    na, nb = (p.strip() for p in arg.split("|", 1))
                    ra, rb = resolve(na, desc), resolve(nb, desc)
                    if ra and rb:
                        obs = observe_read(ra, rb, edge_sources, chunks, chunk_doc)
                    else:
                        missing = [n for n, r in ((na, ra), (nb, rb)) if not r]
                        obs = (
                            f'READ "{arg}": unknown entit'
                            + ("y " if len(missing) == 1 else "ies ")
                            + ", ".join(f'"{x}"' for x in missing)
                            + ". Use SEARCH to find exact entity names."
                        )
                else:
                    obs = "READ: use READ <ENTITY A> | <ENTITY B>."
            elif verb == "ROLES":
                obs = observe_roles(arg, roles_index)
            elif verb == "SHARED":
                obs = observe_shared(arg, roles_index)
            elif verb == "SPLITS":
                obs = observe_splits(arg, edge_predicates)
            elif verb == "TEXT":
                obs = text_recover(config, arg, chunks, chunk_doc)
            elif verb == "EDGES":
                if "|" in arg:
                    name, term = (p.strip() for p in arg.split("|", 1))
                else:
                    parts = arg.rsplit(None, 1)
                    name, term = (parts[0], parts[1]) if len(parts) == 2 else (arg, "")
                if not name or not term:
                    obs = f'EDGES "{arg}": use EDGES <ENTITY NAME> | <TYPE or keyword>.'
                else:
                    node = resolve(name, desc)
                    obs = (
                        observe_edges_filter(node, term, adj, desc, edge_predicates)
                        if node
                        else f'EDGES "{arg}": unknown entity "{name}". Use SEARCH {name} to find its exact name.'
                    )
            else:  # VISIT
                node = resolve(arg, desc)
                if node:
                    visited.add(node)
                    obs = observe_visit(node, adj, desc, edge_predicates)
                else:
                    obs = f'VISIT "{arg}": no such entity. SEARCH first.'
        print("  " + obs.replace("\n", "\n  ")[:2000])
        call["observation"] = obs
        step_trail.append(
            f"[step {step}] THOUGHT: {thought}\nACTION: {verb} {arg}\nOBSERVATION:\n{obs}"
        )

    print("\n(out of steps without ANSWER; asking for final answer)")
    final_answer = await _finalize(last_thought, empty_value=None)
    if final_answer:
        print(
            f"{'=' * 76}\nFINAL ANSWER (finalized after {MAX_STEPS} steps):\n{final_answer}"
        )
    return finish(final_answer, MAX_STEPS)


# ---------------------------------------------------------------------------
# Query log (query/query_log.py -> <index>/query_runs/, read by pipeline-viz)
# ---------------------------------------------------------------------------

GOLD_FILE = PROJECT_ROOT / "experiments" / "sec10k_pred_gold.md"


def expected_answer(question: str) -> str | None:
    """The gold section of a suite question (text from its ``Gold:`` line on)."""
    if question not in PRED_QUESTIONS or not GOLD_FILE.is_file():
        return None
    number = PRED_QUESTIONS.index(question) + 1
    text = GOLD_FILE.read_text(encoding="utf-8")
    m = re.search(rf"^## PQ{number}\b.*?$(.*?)(?=^## |\Z)", text, re.S | re.M)
    if not m:
        return None
    body = m.group(1)
    start = body.find("Gold:")
    return (body[start:] if start >= 0 else body).strip() or None


def start_run(label: str, meta: dict | None = None):
    """Open a query-run folder under the index this engine reads."""
    from query.query_log import QueryRun

    return QueryRun.start(
        loaders.OUTPUT_DIR,
        label,
        method=METHOD,
        meta={"engine": METHOD, "max_steps": MAX_STEPS, **(meta or {})},
    )


def log_result(
    run,
    question: str,
    result: dict | None,
    *,
    seconds: float | None = None,
    number: int | None = None,
    error: str | None = None,
) -> Path:
    """Write one question's record: answer, seed context and the call log."""
    result = result or {}
    trace = result.get("trace") or {}
    calls = trace.get("calls") or []
    answer = result.get("answer")
    answered = bool(answer and answer.strip())
    if error:
        outcome = "error"
    elif answered:
        outcome = "answered"
    elif answer is None:
        outcome = "out of steps"
    else:
        outcome = "empty answer"
    extra: dict = {
        "steps": result.get("steps"),
        "calls": len(calls),
        "max_steps": MAX_STEPS,
        "outcome": outcome,
        "forced_answer": answered and result.get("steps") == MAX_STEPS,
        "answer_asked_separately": any(c.get("phase") == "finalize" for c in calls),
    }
    if question in PRED_QUESTIONS:
        extra["suite question"] = f"PQ{PRED_QUESTIONS.index(question) + 1}"
    gold = expected_answer(question)
    if gold:
        extra["expected answer"] = gold
    return run.record(
        question,
        method=METHOD,
        answer=result.get("answer") or "",
        context=result.get("context"),
        reasoning_trace=trace or None,
        seconds=seconds,
        number=number,
        error=error,
        extra=extra,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _resolve_question(argv) -> str:
    for a in argv:
        if a in PQ:
            return PQ[a]
    rest = [a for a in argv if not a.startswith("--")]
    return " ".join(rest) if rest else PRED_QUESTIONS[0]


async def batch(log: bool = True) -> None:
    """Run the pred suite; answers land in logs/hop_batch/. Resumable.

    With ``log`` the questions that run are also written to one query-run
    folder, numbered by their position in the suite.
    """
    outdir = PROJECT_ROOT / "logs" / "hop_batch"
    outdir.mkdir(parents=True, exist_ok=True)
    run = None
    for i, q in enumerate(PRED_QUESTIONS, 1):
        out = outdir / f"hopv4_pq{i}.txt"
        if out.exists():
            prev = out.read_text(encoding="utf-8").strip()
            if (
                len(prev) > 100
                and not prev.startswith("[ERROR]")
                and prev != "(no answer within step budget)"
            ):
                print(f"skip pq{i} (done)", flush=True)
                continue
        print(f"\n{'#' * 76}\n# hopv4 pq{i}: {q}\n{'#' * 76}", flush=True)
        if log and run is None:
            run = start_run("hop-v4-batch", {"suite": "pred_questions"})
        t0 = time.monotonic()
        try:
            res = await traverse(q)
            out.write_text(res.get("answer") or "(no answer within step budget)")
            if run is not None:
                log_result(run, q, res, seconds=time.monotonic() - t0, number=i)
        except Exception as ex:
            out.write_text(f"[ERROR] {type(ex).__name__}: {ex}")
            print(f"hopv4 pq{i} ERROR: {ex}", flush=True)
            if run is not None:
                log_result(
                    run,
                    q,
                    None,
                    seconds=time.monotonic() - t0,
                    number=i,
                    error=f"{type(ex).__name__}: {ex}",
                )
    if run is not None:
        print(f"\nquery log: {run.location}", flush=True)


async def single(question: str, seed_only: bool = False, log: bool = True) -> dict:
    """Run one question and, unless it was a seed-only preview, log it."""
    t0 = time.monotonic()
    result = await traverse(question, seed_only=seed_only)
    if log and not seed_only:
        run = start_run("hop-v4")
        log_result(run, question, result, seconds=time.monotonic() - t0)
        print(f"\nquery log: {run.location}", flush=True)
    return result


if __name__ == "__main__":
    argv = sys.argv[1:]
    do_log = "--no-log" not in argv
    if "--batch" in argv:
        asyncio.run(batch(log=do_log))
    else:
        q = _resolve_question(argv)
        asyncio.run(single(q, seed_only="--seed-only" in argv, log=do_log))
