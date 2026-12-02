"""hop_v3 — self-contained evaluate-and-backtrack graph traversal for sec10k_pred.

ONE FILE, no imports from other hop modules (hop_traversal / hop_v2 /
hop_v2_pred) or from ab/ — everything those provided is inlined here. External
deps are only pandas + the graphrag packages (config loading, completion,
embedding stores). Built for portability: drop this file into any clone that
has the sec10k_pred index and it runs.

Functionally identical to hop_v2 retargeted at the pred predicate vocabulary
(the hop_v2_pred adapter), with all six builds:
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
    uv run --no-sync python -m query.hop.v3 --pq1
    uv run --no-sync python -m query.hop.v3 "question ..."
    uv run --no-sync python -m query.hop.v3 --batch
    uv run --no-sync python -m query.hop.v3 --seed-only --pq1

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
from pathlib import Path

if __package__ in (None, ""):  # direct-file execution: make `query` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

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
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MAX_STEPS = 14
EDGE_MENU_CAP = 25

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

SYSTEM = """You are navigating a knowledge graph built from SEC 10-K filings of 6 companies (AAPL, AVGO, CRUS, QCOM, QRVO, SWKS) to answer a question.

You act in small steps. Each step, reply in EXACTLY this format (two lines):
THOUGHT: <one short sentence: what you learned / what you need next>
ACTION: <one of>
  SEARCH <term>              find entities whose name contains <term>
  VISIT <ENTITY NAME>        move to that entity and see its top connections
  EDGES <ENTITY NAME> | <term>   show ONLY that entity's edges whose text contains <term> (use this on big hub nodes, e.g. EDGES QUALCOMM | customer)
  READ <ENTITY A> | <ENTITY B>   show the ORIGINAL FILING TEXT the edge(s) between A and B were extracted from — the authoritative source for exact percentages and dollar amounts
  TEXT <search query>        semantic search over the filing chunks directly — use ONLY when you believe a fact exists but no edge shows it
  ANSWER <final answer>      answer the question, citing what the trail showed

Rules:
- One action per step. Entity names must be copied EXACTLY as shown.
- Big company nodes have hundreds of edges. VISIT shows an EDGE TYPES line listing this node's relation types (e.g. CUSTOMER_OF(12) COMPETITOR_OF(8)). To see all edges of one type, use EDGES <name> | <TYPE>, e.g. EDGES QUALCOMM | CUSTOMER_OF — this finds them by RELATION TYPE, so it catches edges whose wording never says "customer" (like "accounted for 10% of revenue"). Available types: CUSTOMER_OF, SUPPLIER_OF, COMPETITOR_OF, PARTNER_OF, DEPENDS_ON, PRODUCES, IMPACTS, SUBJECT_TO, PARTY_TO, OPERATES_IN, REVENUE_SPLIT, RELATED_TO.
- Revenue percentages by geography/segment/product/channel live on REVENUE_SPLIT edges; a NAMED customer's share lives on CUSTOMER_OF edges.
- When an edge is relevant but lacks the exact figure you need, use READ A | B — the source text has the number even when the edge summary lost it.
- Nodes with generic names (COMPETITORS, CUSTOMERS, LICENSEES, THIRD-PARTY SUPPLIERS) mix many companies' facts — prefer edges between two NAMED companies as evidence.
- Collect evidence across MULTIPLE companies when the question needs it; do not answer from the first fact you find.
- When the trail contains enough evidence, ANSWER with a direct conclusion. Include specific figures VERBATIM from the source text or edges."""

EXTRA_ACTIONS = """EXTRA ACTIONS (deterministic set queries — reach for these on "which entity plays multiple roles", "shared by more than one company", or intersection questions instead of visiting nodes one by one):
  ROLES <TYPE>                 list EVERY entity that plays this role across the whole corpus, with the filers that disclose it (e.g. ROLES CUSTOMER_OF -> APPLE: CRUS,QCOM,QRVO,SWKS | SAMSUNG: QCOM,SWKS ...). Use this to gather the candidate SET for one role.
  ROLES <T1> & <T2> & <T3>     entities that play ALL those roles at once — the INTERSECTION. For "one company that is a customer AND a supplier AND a competitor", run ROLES CUSTOMER_OF & SUPPLIER_OF & COMPETITOR_OF and the answer is the entity in the intersection.
  SHARED <TYPE> [<TYPE2> ...] [N]   entities that play any of the given role types for AT LEAST N different filers (default N=2), scopes unioned — the direct answer to "which providers/customers serve more than one company". Supply-side providers are split across SUPPLIER_OF and DEPENDS_ON in this graph, so for foundry/assembly/test questions run `SHARED SUPPLIER_OF DEPENDS_ON`.
Available TYPEs: CUSTOMER_OF, SUPPLIER_OF, COMPETITOR_OF, PARTNER_OF, DEPENDS_ON, SUBJECT_TO, PARTY_TO, PRODUCES, IMPACTS, OPERATES_IN, REVENUE_SPLIT."""

RUBRIC_PROMPT = """A question will be answered from SEC 10-K filings of 6 companies (tickers: AAPL, AVGO, CRUS, QCOM, QRVO, SWKS).

QUESTION: {question}

Return ONLY a JSON object (no markdown, no code fences) with three keys:
  "slots": a list of the distinct things a COMPLETE answer must establish. Each a short phrase. For a multi-part question, one slot per part.
  "candidates": 4-10 SPECIFIC named entities (companies / organizations, not the 6 filers' own tickers unless clearly relevant) that are plausibly part of the answer. Guess boldly — these are only retrieval seeds, not commitments. Include the likely answer entity if you can infer it.
  "opening_query": a single deterministic set-query to run FIRST, or "" if none fits. Use it ONLY when the question shape is one of:
    - one entity that plays SEVERAL roles at once ("a company that is a customer AND a supplier AND a competitor") -> "ROLES <T1> & <T2> & <T3>" (the answer is the intersection)
    - which entities are SHARED across more than one filer ("which providers serve more than one company") -> "SHARED <TYPE> [<TYPE2>]" (for foundry/assembly/test providers use "SHARED SUPPLIER_OF DEPENDS_ON")
    - which filers name a specific counterparty in a role ("which companies name X as a customer") -> "ROLES <TYPE>"
   Role TYPEs: CUSTOMER_OF, SUPPLIER_OF, COMPETITOR_OF, PARTNER_OF, DEPENDS_ON, SUBJECT_TO, PARTY_TO. For any other shape (single-entity lookup, event, temporal, chain) set "opening_query": "".

Example for "one company that is a customer, a foundry supplier, and a competitor":
{{"slots": ["the company", "the customer role + filers", "the supplier role + filer", "the competitor role + filers"], "candidates": ["Samsung Electronics", "TSMC", "Intel"], "opening_query": "ROLES CUSTOMER_OF & SUPPLIER_OF & COMPETITOR_OF"}}

JSON only."""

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
    "LICENSEES",
    "BUSINESS PARTNERS",
    "CHANNEL PARTNERS",
    "THIRD-PARTY FOUNDRIES",
    "EXTERNAL FOUNDRIES",
    "EXTERNAL SUPPLIERS",
    "COMPONENT SUPPLIERS",
    "SERVICE PROVIDERS",
    "CLOUD PROVIDERS",
    "CONTRACTORS",
    "LENDERS",
    "GOVERNMENTS",
    "MANAGEMENT",
    "INVESTORS",
    "BOARD OF DIRECTORS",
    "STOCKHOLDERS",
    "GOVERNMENT AGENCIES",
    "GOVERNMENTAL AUTHORITIES",
    "GOVERNMENTAL ENTITIES",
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


_STRONG = re.compile(
    r"\d|percent|largest|accounted for|constitut|majority|sole|primary|"
    r"more than ten|greater than 10",
    re.I,
)


def _claim_score(claims: list[tuple[str, str]]) -> int:
    return sum(1 for s, _ in claims if _STRONG.search(s))


def _rep_claim(claims: list[tuple[str, str]]) -> str:
    best = next((s for s, _ in claims if _STRONG.search(s)), claims[0][0])
    scope = claims[0][1]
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
    if name in desc:
        return name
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


def run_set_query(oq: str, roles_index: dict) -> str | None:
    verb, _, arg = oq.strip().partition(" ")
    verb = verb.upper()
    if verb == "ROLES":
        return observe_roles(arg, roles_index)
    if verb == "SHARED":
        return observe_shared(arg, roles_index)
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
    queries = [*candidates, question]
    scored: dict[str, int] = {}
    for q in queries:
        try:
            hits = store.similarity_search_by_text(
                q, text_embedder=embed_fn, k=k_per_cand
            )
        except Exception:
            continue
        for h in hits:
            title = id2title.get(str(h.document.id))
            node = resolve(title, desc) if title else None
            if node:
                scored[node] = len(adj.get(node, []))
    ranked = sorted(scored.items(), key=lambda kv: -kv[1])
    return ranked[:cap]


def build_roles_index(edge_predicates: dict, entities_df) -> dict:
    allowed = {
        canonical_title(str(r.title))
        for r in entities_df.itertuples()
        if str(r.type).upper() in {"ORGANIZATION", "PERSON"}
    }
    roles: dict[str, dict[str, set]] = {}
    for pair, preds in edge_predicates.items():
        a, b = tuple(pair)
        for pred, claims in preds.items():
            scopes = {sc for _, sc in claims}
            for ent in (a, b):
                if ent.upper() in GENERIC_ROLE_NOUNS or ent not in allowed:
                    continue
                roles.setdefault(pred, {}).setdefault(ent, set()).update(scopes)
    return roles


def observe_roles(arg: str, roles_index: dict) -> str:
    preds = [
        p
        for p in (
            resolve_predicate(x.strip()) or x.strip().upper() for x in arg.split("&")
        )
        if p
    ]
    if not preds:
        return (
            "ROLES: name a predicate, e.g. ROLES CUSTOMER_OF. Intersect with & : "
            "ROLES CUSTOMER_OF & SUPPLIER_OF & COMPETITOR_OF."
        )
    maps = [(p, roles_index.get(p, {})) for p in preds]
    if len(maps) == 1:
        p, m = maps[0]
        rows = sorted(m.items(), key=lambda kv: -len(kv[1]))
        if not rows:
            return f"ROLES {p}: no entities carry this role type."
        lines = [f"ROLES {p}: {len(rows)} entities (entity — filers that disclose it):"]
        lines += [f"  {e}: {', '.join(sorted(sc))}" for e, sc in rows[:25]]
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
        lines.append(f"  {e}: {parts}")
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
        lines.append(f"  {e} ({len(sc)}): {', '.join(sorted(sc))}")
    if len(shared) > 25:
        lines.append(f"  (+{len(shared) - 25} more)")
    return "\n".join(lines)

    # ---------------------------------------------------------------------------
    # Config / stores (inlined from hop_v2 + ab.index._apply_variant_paths)
    # ---------------------------------------------------------------------------

    return "\n".join(lines)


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

    async def ask(prompt: str) -> str:
        messages = CompletionMessagesBuilder().add_user_message(prompt).build()
        resp = await model.completion_async(messages=messages)
        return (resp.content or "").strip()

    e, adj, desc, edge_sources, chunks, chunk_doc, edge_predicates = load_graph()
    id2title = dict(zip(e["id"].astype(str), e["title"].astype(str), strict=True))
    roles_index = build_roles_index(edge_predicates, e)
    store, embed_fn = load_entity_store(config)

    # ---- BUILD 1: rubric + HyDE seed ----
    rubric = await make_rubric(ask, question)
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
    trail: list[str] = [f"[seed] OBSERVATION:\n{seed_obs}"]
    print(f"\n[seed]\n  {seed_obs.replace(chr(10), chr(10) + '  ')}")

    # ---- BUILD 6: rubric-time opening query ----
    oq = rubric["opening_query"]
    if oq:
        oq_obs = run_set_query(oq, roles_index)
        if oq_obs:
            trail.append(f"[opening query: {oq}]\nOBSERVATION:\n{oq_obs}")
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
    # ---- BUILD 3 + 5: frontier / backtracking / stall escalation ----
    seed_names = [t for t, _ in seeds]
    visited: set[str] = set()
    last_gain, prev_filled = 0, 0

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
            if step - last_gain >= 2:
                unvisited = [s for s in seed_names if resolve(s, desc) not in visited]
                lead = f"STALLED: no new slot filled in {step - last_gain} steps. "
                progress += (
                    f"\n\n{lead}STOP repeating. Your next action MUST be a "
                    "DETERMINISTIC query that answers the open slot in one shot:\n"
                    "  - 'shared by / serves more than one company' -> SHARED <TYPE> "
                    "(e.g. SHARED SUPPLIER_OF)\n"
                    "  - 'one entity that is both X and Y' -> ROLES <T1> & <T2>\n"
                    "  - a single role's full membership -> ROLES <TYPE>\n"
                    + (
                        f"  - or back out to an UNTRIED seed: {unvisited[:5]}\n"
                        if unvisited
                        else ""
                    )
                    + "Do NOT repeat an action already in the trail."
                )
        else:
            progress = ""

        trail_text = "\n\n".join(trail[-8:])
        prompt = (
            f"{SYSTEM}\n\n{EXTRA_ACTIONS}\n\nQUESTION: {question}\n\n{rubric_block}\n\n"
            f"TRAIL SO FAR (most recent last):\n{trail_text}\n\n"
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
        messages = CompletionMessagesBuilder().add_user_message(prompt).build()
        text = ((await model.completion_async(messages=messages)).content or "").strip()

        cm = re.search(r"COVERAGE:\s*(.+)", text)
        if cm:
            for num, val in re.findall(r"(\d+)\s*=\s*(yes|no)", cm.group(1), re.I):
                if int(num) in coverage:
                    coverage[int(num)] = val.lower() == "yes"
        filled_n = sum(coverage.values())
        if filled_n > prev_filled:
            last_gain, prev_filled = step, filled_n
        print(f"  [coverage {filled_n}/{len(slots)}]", flush=True)

        thought = ""
        m = re.search(r"THOUGHT:\s*(.+)", text)
        if m:
            thought = m.group(1).splitlines()[0].strip()
        m = re.search(
            r"ACTION:\s*(SEARCH|VISIT|EDGES|READ|TEXT|ROLES|SHARED|ANSWER)\s*(.*)",
            text,
            re.S,
        )
        if not m:
            trail.append(
                f"[step {step}] (unparseable) OBSERVATION: reply in the two-line format."
            )
            print(f"\n[step {step}] RAW: {text[:160]}")
            continue
        verb, arg = m.group(1), m.group(2).strip().splitlines()[0].strip()
        print(f"\n[step {step}] THOUGHT: {thought}\n[step {step}] ACTION: {verb} {arg}")

        if verb == "ANSWER":
            rest = text[text.find("ANSWER") + 6 :].strip()
            print(f"{'=' * 76}\nFINAL ANSWER (after {step} steps):\n{rest}")
            return {"answer": rest, "steps": step, "rubric": rubric, "seeds": seeds}

        if any(f"ACTION: {verb} {arg}\n" in t for t in trail):
            obs = (
                f"You already ran `{verb} {arg}`. Try READ <A> | <B> for source "
                f"text, EDGES <node> | <TYPE>, or ANSWER."
            )
        elif verb == "SEARCH":
            obs = observe_search(arg, adj, desc)
        elif verb == "READ":
            if "|" in arg:
                na, nb = (p.strip() for p in arg.split("|", 1))
                ra, rb = resolve(na, desc), resolve(nb, desc)
                obs = (
                    observe_read(ra, rb, edge_sources, chunks, chunk_doc)
                    if ra and rb
                    else f'READ "{arg}": could not resolve both names.'
                )
            else:
                obs = "READ: use READ <ENTITY A> | <ENTITY B>."
        elif verb == "ROLES":
            obs = observe_roles(arg, roles_index)
        elif verb == "SHARED":
            obs = observe_shared(arg, roles_index)
        elif verb == "TEXT":
            obs = text_recover(config, arg, chunks, chunk_doc)
        elif verb == "EDGES":
            if "|" in arg:
                name, term = (p.strip() for p in arg.split("|", 1))
            else:
                parts = arg.rsplit(None, 1)
                name, term = (parts[0], parts[1]) if len(parts) == 2 else (arg, "")
            node = resolve(name, desc)
            obs = (
                observe_edges_filter(node, term, adj, desc, edge_predicates)
                if node and term
                else f'EDGES "{arg}": use EDGES <NAME> | <keyword>.'
            )
        else:  # VISIT
            node = resolve(arg, desc)
            if node:
                visited.add(node)
                obs = observe_visit(node, adj, desc, edge_predicates)
            else:
                obs = f'VISIT "{arg}": no such entity. SEARCH first.'
        print("  " + obs.replace("\n", "\n  ")[:2000])
        trail.append(
            f"[step {step}] THOUGHT: {thought}\nACTION: {verb} {arg}\nOBSERVATION:\n{obs}"
        )

    print("\n(out of steps without ANSWER)")
    return {"answer": None, "steps": MAX_STEPS, "rubric": rubric, "seeds": seeds}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _resolve_question(argv) -> str:
    for a in argv:
        if a in PQ:
            return PQ[a]
    rest = [a for a in argv if not a.startswith("--")]
    return " ".join(rest) if rest else PRED_QUESTIONS[0]


async def batch() -> None:
    """Run the pred suite; answers land in q_eval_sec10k_pred/ (method hopv3).
    Resumable."""
    outdir = PROJECT_ROOT / "logs" / "hop_batch"
    outdir.mkdir(parents=True, exist_ok=True)
    for i, q in enumerate(PRED_QUESTIONS, 1):
        out = outdir / f"hopv3_pq{i}.txt"
        if out.exists() and out.stat().st_size > 100:
            print(f"skip pq{i} (done)", flush=True)
            continue
        print(f"\n{'#' * 76}\n# hopv3 pq{i}: {q}\n{'#' * 76}", flush=True)
        try:
            res = await traverse(q)
            out.write_text(res.get("answer") or "(no answer within step budget)")
        except Exception as ex:
            out.write_text(f"[ERROR] {type(ex).__name__}: {ex}")
            print(f"hopv3 pq{i} ERROR: {ex}", flush=True)


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--batch" in argv:
        asyncio.run(batch())
    else:
        q = _resolve_question(argv)
        asyncio.run(traverse(q, seed_only="--seed-only" in argv))
