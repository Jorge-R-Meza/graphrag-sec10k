"""Multi-query (decomposed) local search — a retrieval-only, query-time variant.

Runs against the SAME index as plain local search (no reindex). The only
difference is at query time: a main question is decomposed into K sub-questions
whose job is to surface the RIGHT graph data (entities -> their claims / source
text / community reports / relationships), which is then handed to a final
answer call. Two modes, selected via ``MQ_MODE`` env or the ``mode`` arg:

  pool   (default) — the main question's normal local search is the ANCHOR. Each
                     sub-question runs RETRIEVAL ONLY (``build_context``; no
                     per-sub LLM answer), PRIMED with the main question so its
                     entities are relevant to it. We then add only a FEW extra
                     entities the main query missed (most-corroborated first) as
                     "extra insurance", so the final context stays ~one-call
                     sized and relationships/claims are never starved. Their
                     claims/sources/relationships follow via ``build_context``.
                     Total LLM calls = 2 (decompose + final answer). Faithful to
                     "the sub-questions pick the right EXTRA data".

  answer           — each sub-question runs a FULL local search (retrieval + its
                     own answer). The sub-answers, plus the main question's own
                     local context, are synthesised by a final answer call.
                     Total LLM calls = N + 2. Richer, but N extra calls on the
                     endpoint.

Public entry mirrors ``api.local_search``'s return contract so eval runners can
treat "mqlocal" like any other method::

    (
        response_str,
        context_records_dict,
        meta,
    ) = await multiquery_local_search(
        ...
    )

Env knobs (all optional):
  MQ_MODE=pool|answer          mode (default pool)
  MQ_SUBQ=4                    number of sub-questions
  MQ_POOL_STRATEGY=rerank      pool: "rerank" (score main+sub entities together,
                               keep top-N, dropping weak main ones) or "extra"
                               (keep all main entities, add a few sub extras).
  MQ_RERANK_TOPN=22            rerank: how many top entities to keep in the final
                               context (sized to leave room for relationships).
  MQ_MAIN_WEIGHT=1.5           rerank: weight on main-query positions vs subs.
  MQ_MAX_EXTRA=10              extra strategy: max EXTRA entities beyond the main
                               query's own retrieval. Small — extra insurance.
  MQ_PRIME_SUBQ=1              prime sub-question retrieval with the main question
                               (set 0 to retrieve on the bare sub-question).
  MQ_JUDGE=1                   answer mode: run a judge step scoring whether the
                               sub-answers helped vs the plain main answer.
  MQ_MAX_CONTEXT_TOKENS=12000  override the whole context window for this variant
                               (default is the config's local_search value). The
                               local block for entities+relationships+claims is
                               1 - text_unit_prop - community_prop of this; the
                               rest is community reports and source text units.
  MQ_TEXT_UNIT_PROP=0.5        share of the window for raw source text. LOWER it
                               (e.g. 0.3) to widen the local block so the pooled
                               entity table doesn't starve relationships/claims.
  MQ_COMMUNITY_PROP=0.15       share of the window for community reports.

Quick smoke test against the workspace index::

    python -m query.multiquery_local "your question here"
    MQ_MODE=answer MQ_SUBQ=3 python -m query.multiquery_local "your question"
    MQ_MAX_ENTITIES=15 MQ_MAX_CONTEXT_TOKENS=16000 python -m query.multiquery_local "..."
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from graphrag.config.embeddings import entity_description_embedding
from graphrag.query.factory import get_local_search_engine
from graphrag.query.indexer_adapters import (
    read_indexer_covariates,
    read_indexer_entities,
    read_indexer_relationships,
    read_indexer_reports,
    read_indexer_text_units,
)
from graphrag.utils.api import get_embedding_store, load_search_prompt
from graphrag_llm.utils.completion_messages_builder import CompletionMessagesBuilder
from graphrag_llm.utils.gather_completion_response import (
    gather_completion_response_async,
)

# Sub-questions are framed as retrieval targets, not standalone trivia: each one
# should name the specific evidence (entities, claims, source passages, reports)
# the final answer will need. Output is a bare JSON array of strings so weak
# models have the least room to wander.
_DECOMPOSE_PROMPT = """You are decomposing a question so a knowledge-graph retrieval system can gather the right evidence to answer it.

The corpus is indexed as a graph of entities, relationships, claims, and community reports drawn from source documents. Break the MAIN QUESTION into at most {n} focused sub-questions. Each sub-question should target one specific piece of evidence needed to answer the main question — a particular entity and its attributes, a relationship between entities, a claim, or a passage. Prefer sub-questions that pull in facts the main question's own wording might miss.

Rules:
- Return ONLY a JSON array of strings. No prose, no numbering, no keys.
- At most {n} sub-questions; fewer is fine if the question is simple.
- Each sub-question must be self-contained and answerable from the corpus.

MAIN QUESTION:
{question}"""


def _build_engine(config: Any, tables: dict, community_level: int, response_type: str):
    """Construct a LocalSearch engine — mirrors api.local_search_streaming's loader.

    ``config`` comes straight from settings.yaml — its vector_store already
    points at the single output/lancedb.
    """
    store = get_embedding_store(
        config=config.vector_store,
        embedding_name=entity_description_embedding,
    )
    entities_ = read_indexer_entities(
        tables["entities"], tables["communities"], community_level
    )
    covariates = tables.get("covariates")
    covariates_ = read_indexer_covariates(covariates) if covariates is not None else []

    return get_local_search_engine(
        config=config,
        reports=read_indexer_reports(
            tables["community_reports"], tables["communities"], community_level
        ),
        text_units=read_indexer_text_units(tables["text_units"]),
        entities=entities_,
        relationships=read_indexer_relationships(tables["relationships"]),
        covariates={"claims": covariates_},
        description_embedding_store=store,
        response_type=response_type,
        system_prompt=load_search_prompt(config.local_search.prompt),
    )


def _parse_subquestions(text: str, n: int, main_query: str) -> list[str]:
    """Best-effort parse of the decompose response into a list of sub-questions.

    Tries a JSON array first; falls back to line-splitting with bullet/number
    stripping so a non-conforming weak model still yields usable sub-questions.
    """
    subs: list[str] = []
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                subs = [str(x).strip() for x in parsed if str(x).strip()]
        except json.JSONDecodeError:
            subs = []
    if not subs:
        for line in text.splitlines():
            line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
            line = line.strip("\"'` ")
            if len(line) > 8 and line.endswith("?"):
                subs.append(line)
    # Drop echoes of the main question and duplicates, preserving order.
    seen: set[str] = set()
    out: list[str] = []
    for s in subs:
        key = s.lower()
        if key == main_query.lower() or key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out[:n]


async def _decompose(engine: Any, query: str, n: int) -> list[str]:
    prompt = _DECOMPOSE_PROMPT.format(n=n, question=query)
    messages = (
        CompletionMessagesBuilder()
        .add_system_message(prompt)
        .add_user_message(query)
        .build()
    )
    response = await engine.model.completion_async(
        messages=messages, **engine.model_params
    )
    text = await gather_completion_response_async(response)
    return _parse_subquestions(text, n, query)


def _entity_names(records: dict) -> list[str]:
    """Extract entity names from a build_context records dict (column is 'entity')."""
    df = records.get("entities") if isinstance(records, dict) else None
    if df is None or len(df) == 0:
        return []
    for col in ("entity", "title", "name"):
        if col in df.columns:
            return [str(x) for x in df[col].tolist() if str(x).strip()]
    return []


def _entity_rows(records: dict) -> list[tuple[str, str]]:
    """(name, description) pairs from a build_context records dict."""
    df = records.get("entities") if isinstance(records, dict) else None
    if df is None or len(df) == 0:
        return []
    name_col = next((c for c in ("entity", "title", "name") if c in df.columns), None)
    if not name_col:
        return []
    has_desc = "description" in df.columns
    out: list[tuple[str, str]] = []
    for _, r in df.iterrows():
        nm = str(r[name_col]).strip()
        if not nm:
            continue
        desc = (
            str(r["description"]) if has_desc and r["description"] is not None else ""
        )
        out.append((nm, desc))
    return out


def _gather_pool(engine: Any, query: str, subqs: list[str], prime: bool):
    """Run retrieval for the main question + each (main-primed) sub-question.

    Returns (main_list, sub_lists, per_query, desc_map) where each entity list is
    in the context builder's relevance order (position 0 = most relevant to that
    query) and desc_map holds one description per entity name (for LLM selection).
    """
    params = engine.context_builder_params
    desc_map: dict[str, str] = {}

    def _names(records: dict) -> list[str]:
        rows = _entity_rows(records)
        for nm, desc in rows:
            if desc and nm not in desc_map:
                desc_map[nm] = desc
        return [nm for nm, _ in rows]

    main_list = _names(
        engine.context_builder.build_context(query=query, **params).context_records
    )
    sub_lists: list[list[str]] = []
    per_query: list[dict] = [
        {"query": query, "role": "main", "entities": len(main_list)}
    ]
    for sq in subqs:
        retrieval_query = f"{sq}\n\nMain question: {query}" if prime else sq
        names = _names(
            engine.context_builder.build_context(
                query=retrieval_query, **params
            ).context_records
        )
        sub_lists.append(names)
        per_query.append({"query": sq, "role": "sub", "entities": len(names)})
    return main_list, sub_lists, per_query, desc_map


_SELECT_PROMPT = """You are curating which retrieved knowledge-graph entities are actually relevant to answering a question, so that only the right data is sent to the final answer step. The corpus may contain multiple different documents/domains; entities retrieved by embedding similarity can be on a related surface topic yet belong to the WRONG document or domain for this question.

MAIN QUESTION:
{question}

CANDIDATE ENTITIES (retrieved for the question + its sub-questions; format = "N. NAME — description"):
{listing}

Select ONLY the entities that genuinely help answer THIS main question. DROP any that are:
- off-topic, or needed for a different question;
- from a different subject/domain/document than the one the main question is about (e.g. a fact from one company's filing when the question is about a different company), even if the words look similar.
Keep entities that are directly on-topic, including ones that legitimately bridge the relevant topics. Be selective — a short, on-target set beats a long list.

Return ONLY a JSON array of the kept numbers, e.g. [1, 4, 5, 9]. No prose."""


async def _llm_select(
    engine: Any, query: str, candidates: list[dict]
) -> tuple[list[str], str]:
    """One LLM call that picks which candidate entities are relevant to the query.

    Returns (selected_names, raw_text). Falls back to [] if the model returns
    nothing parseable (caller then uses a corroboration fallback).
    """
    lines = [
        "{}. {} — {}".format(i, c["name"], re.sub(r"\s+", " ", c["desc"] or "")[:160])
        for i, c in enumerate(candidates, 1)
    ]
    prompt = _SELECT_PROMPT.format(question=query, listing="\n".join(lines))
    messages = (
        CompletionMessagesBuilder()
        .add_system_message(prompt)
        .add_user_message("Select the relevant entity numbers now.")
        .build()
    )
    resp = await engine.model.completion_async(messages=messages, **engine.model_params)
    text = await gather_completion_response_async(resp)
    keep: set[int] = set()
    m = re.search(r"\[[\d,\s]*\]", text)
    if m:
        try:
            for x in json.loads(m.group(0)):
                if isinstance(x, int) and 1 <= x <= len(candidates):
                    keep.add(x)
        except json.JSONDecodeError:
            pass
    return [candidates[i - 1]["name"] for i in sorted(keep)], text[:200]


async def _run_pool(
    engine: Any,
    query: str,
    subqs: list[str],
    meta: dict,
    *,
    strategy: str,
    max_extra: int,
    rerank_topn: int,
    main_weight: float,
    prime: bool,
    llm_candidates: int,
):
    """Two strategies for turning the sub-question retrievals into a final context.

    extra   — main-anchored augmentation. The main question's own retrieval is the
              answer; the sub-questions only ADD a few extra, main-relevant
              entities the main query missed (ranked by sub-question
              corroboration). Final context ~= one call + a handful.

    rerank  — smart rerank (the user's ask). Score ALL candidate entities from the
              main query AND the sub-questions together, by relevance-weighted
              position across the queries, and keep the top-N — even if that DROPS
              some main-query entities in favour of better sub-question ones. The
              final search is built from exactly that set (top_k_mapped_entities=0,
              so the semantic top-k doesn't force weak main entities back in), so
              budget goes to the most relevant entities and their relationships
              aren't truncated away by marginal ones.
    """
    main_list, sub_lists, per_query, desc_map = _gather_pool(
        engine, query, subqs, prime
    )
    select_calls = 0  # extra LLM calls beyond decompose + answer

    if strategy == "extra":
        main_entities = set(main_list)
        freq: dict[str, int] = {}
        first_seen: dict[str, int] = {}
        order = 0
        for names in sub_lists:
            for n in names:
                if n in main_entities:
                    continue  # already covered by the main query
                freq[n] = freq.get(n, 0) + 1
                if n not in first_seen:
                    first_seen[n] = order
                    order += 1
        ranked = sorted(freq, key=lambda n: (-freq[n], first_seen[n]))
        seed = ranked[:max_extra]
        result = await engine.search(query=query, include_entity_names=seed)
        meta["main_entity_count"] = len(main_entities)
        meta["extra_candidates"] = len(ranked)
        meta["extra_injected"] = len(seed)
        meta["extra_corroborated"] = sum(1 for n in seed if freq[n] > 1)
        meta["extra_entities"] = [{"entity": n, "subq_hits": freq[n]} for n in seed]
    elif strategy == "llm":
        # LLM selection: the model reads the candidate entities (name + description)
        # and the main question, and picks which are actually relevant — dropping
        # wrong-domain entities that similarity + corroboration alone can't reject.
        freq: dict[str, int] = {}
        seen_order: dict[str, int] = {}
        oc = 0
        for names in [main_list, *sub_lists]:
            for n in names:
                freq[n] = freq.get(n, 0) + 1
                if n not in seen_order:
                    seen_order[n] = oc
                    oc += 1
        # cap the list shown to the model at the most-corroborated candidates
        ranked = sorted(freq, key=lambda n: (-freq[n], seen_order[n]))
        candidates = [
            {"name": n, "desc": desc_map.get(n, ""), "hits": freq[n]}
            for n in ranked[:llm_candidates]
        ]
        selected, raw = await _llm_select(engine, query, candidates)
        select_calls = 1
        # fallback if the model returned nothing parseable
        if not selected:
            selected = ranked[:max_extra]
            meta["llm_fallback"] = True
        seed = selected[:rerank_topn]
        engine.context_builder_params["top_k_mapped_entities"] = 1
        result = await engine.search(query=query, include_entity_names=seed)

        dropped = [c["name"] for c in candidates if c["name"] not in set(seed)]
        meta["main_entity_count"] = len(main_list)
        meta["llm_candidates"] = len(candidates)
        meta["llm_selected"] = len(selected)
        meta["llm_kept"] = len(seed)
        meta["llm_dropped"] = len(dropped)
        meta["llm_raw"] = raw
        meta["llm_entities"] = [{"entity": n, "hits": freq.get(n, 0)} for n in seed]
    else:  # rerank
        # Relevance-weighted position score: an entity high on the main query's
        # list AND surfaced by several sub-questions scores highest; a marginal
        # main entity (bottom of one list) can be outranked by a strongly
        # corroborated sub entity. main_weight tilts toward the actual question.
        score: dict[str, float] = {}
        hits: dict[str, int] = {}
        in_main = set(main_list)

        def _accumulate(names: list[str], weight: float) -> None:
            length = len(names) or 1
            for i, n in enumerate(names):
                score[n] = score.get(n, 0.0) + weight * (length - i) / length
                hits[n] = hits.get(n, 0) + 1

        _accumulate(main_list, main_weight)
        for names in sub_lists:
            _accumulate(names, 1.0)

        ranked = sorted(score, key=lambda n: -score[n])
        seed = ranked[:rerank_topn]
        dropped_main = [n for n in main_list if n not in set(seed)]
        promoted = [n for n in seed if n not in in_main]  # sub entities that made it

        # Take (near) full control of the entity set so weak main entities aren't
        # forced back in by the semantic top-k. The vector store needs k>=1, so we
        # set k=1 (its single hit is the main query's #1, already in the seed — a
        # harmless dup) and let the reranked seed drive everything. Mutating the
        # engine's params dict is safe — the engine is built fresh per call.
        engine.context_builder_params["top_k_mapped_entities"] = 1
        result = await engine.search(query=query, include_entity_names=seed)

        meta["main_entity_count"] = len(main_list)
        meta["rerank_candidates"] = len(score)
        meta["rerank_kept"] = len(seed)
        meta["rerank_dropped_main"] = len(dropped_main)  # main entities cut by rerank
        meta["rerank_promoted_sub"] = len(promoted)  # sub entities that beat main ones
        meta["rerank_dropped_main_names"] = dropped_main[:15]
        meta["rerank_top"] = [
            {"entity": n, "score": round(score[n], 2), "hits": hits[n]} for n in seed
        ]

    meta["strategy"] = strategy
    meta["per_query"] = per_query
    meta["primed"] = prime
    # decompose + (optional select) + (build_context 0 + answer 1)
    meta["llm_calls"] = 1 + select_calls + result.llm_calls
    return result.response, result.context_data, meta


_JUDGE_PROMPT = """You are evaluating whether decomposing a question into sub-questions actually improved the answer.

MAIN QUESTION:
{question}

ANSWER A — produced from a single retrieval over the main question only (baseline):
{baseline}

ANSWER B — produced from the same retrieval PLUS findings from these sub-questions:
{subquestions}
{augmented}

Judge whether the sub-question findings materially helped. Did ANSWER B add correct, relevant information that ANSWER A lacked (facts, entities, causal steps, conditions), or is it merely reworded / padded / drifting off-topic?

Return ONLY a JSON object, no prose:
{{"helped": "yes" | "partial" | "no", "added": ["<specific fact/point B has that A lacks>", ...], "why": "<one sentence>"}}"""


async def _judge_subanswers(
    engine: Any, query: str, subqs: list[str], baseline: str, augmented: str
) -> dict:
    """LLM judge: did the sub-answers add value over the baseline main answer?"""
    prompt = _JUDGE_PROMPT.format(
        question=query,
        baseline=baseline or "(empty)",
        subquestions="\n".join(f"- {s}" for s in subqs),
        augmented=augmented or "(empty)",
    )
    messages = (
        CompletionMessagesBuilder()
        .add_system_message(prompt)
        .add_user_message("Evaluate now.")
        .build()
    )
    resp = await engine.model.completion_async(messages=messages, **engine.model_params)
    text = await gather_completion_response_async(resp)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            v = json.loads(match.group(0))
            if isinstance(v, dict):
                return v
        except json.JSONDecodeError:
            pass
    return {"helped": "unparsed", "raw": text[:300]}


async def _run_answer(
    engine: Any, query: str, subqs: list[str], meta: dict, judge: bool
):
    """Full sub-answers: each sub-question gets its own local search; synthesise at
    the end. If judge=True, add a step that evaluates whether the sub-answers
    actually helped vs the plain main-question answer (baseline)."""
    findings: list[tuple[str, str]] = []
    llm_calls = 0
    for sq in subqs:
        r = await engine.search(query=sq)
        llm_calls += r.llm_calls
        findings.append((sq, str(r.response)))

    # Main question's own grounded local answer — doubles as the baseline for the
    # judge (it's exactly what plain local search would return).
    main = await engine.search(query=query)
    llm_calls += main.llm_calls
    baseline = str(main.response)

    findings_block = "\n\n".join(
        f"Sub-question: {q}\nFindings: {a}" for q, a in findings
    )
    context_blob = (
        f"{main.context_text}\n\n-----Sub-question findings-----\n{findings_block}"
        if findings_block
        else main.context_text
    )
    search_prompt = engine.system_prompt.format(
        context_data=context_blob, response_type=engine.response_type
    )
    messages = (
        CompletionMessagesBuilder()
        .add_system_message(search_prompt)
        .add_user_message(query)
        .build()
    )
    response = await engine.model.completion_async(
        messages=messages, stream=True, **engine.model_params
    )
    answer = await gather_completion_response_async(response)
    llm_calls += 1

    meta["sub_findings"] = [{"q": q, "answer_chars": len(a)} for q, a in findings]
    meta["baseline_answer_chars"] = len(baseline)
    if judge:
        meta["judge"] = await _judge_subanswers(engine, query, subqs, baseline, answer)
        llm_calls += 1
    meta["llm_calls"] = 1 + llm_calls  # + decompose
    return answer, main.context_data, meta


async def multiquery_local_search(
    *,
    config: Any,
    tables: dict,
    community_level: int,
    response_type: str,
    query: str,
    mode: str | None = None,
    n_subq: int | None = None,
    strategy: str | None = None,
    judge: bool | None = None,
) -> tuple[str, dict, dict]:
    """Decompose -> retrieve/answer sub-questions -> final answer.

    Returns (response, context_records, meta). ``context_records`` matches the
    shape api.local_search returns (dict of DataFrames), so it drops straight
    into the eval runners' context summariser. ``mode``/``strategy``/``judge``
    override the corresponding env vars when passed explicitly.
    """
    mode = (mode or os.environ.get("MQ_MODE", "pool")).lower()
    n_subq = n_subq if n_subq is not None else int(os.environ.get("MQ_SUBQ", "4"))
    # How many EXTRA entities (beyond the main query's own retrieval) the
    # sub-questions may add to the final context. Kept small on purpose: the
    # sub-questions are extra insurance, so the final context stays ~one-call
    # sized and relationships/claims are never starved. Default 10.
    max_extra = int(os.environ.get("MQ_MAX_EXTRA", "10"))
    # Prime sub-question retrieval with the main question so surfaced entities are
    # relevant to it (clear overlap). On by default; MQ_PRIME_SUBQ=0 to disable.
    prime = os.environ.get("MQ_PRIME_SUBQ", "1") not in ("0", "false", "False")
    # Pool strategy: "extra" (main-anchored augmentation) or "rerank" (score
    # main+sub entities together, keep top-N even if that drops weak main ones).
    strategy = (strategy or os.environ.get("MQ_POOL_STRATEGY", "rerank")).lower()
    rerank_topn = int(os.environ.get("MQ_RERANK_TOPN", "22"))
    main_weight = float(os.environ.get("MQ_MAIN_WEIGHT", "1.5"))
    # llm strategy: how many candidates (most-corroborated) to show the selector.
    llm_candidates = int(os.environ.get("MQ_LLM_CANDIDATES", "40"))
    # Answer mode: run a judge step evaluating whether sub-answers helped.
    if judge is None:
        judge = os.environ.get("MQ_JUDGE", "1") not in ("0", "false", "False")

    engine = _build_engine(config, tables, community_level, response_type)

    # Optional window override for this variant. max_context_tokens lives in
    # context_builder_params, so it must be mutated there (engine.search merges
    # params + kwargs and would collide on a duplicate keyword otherwise).
    ctx_override = os.environ.get("MQ_MAX_CONTEXT_TOKENS")
    if ctx_override:
        engine.context_builder_params["max_context_tokens"] = int(ctx_override)
    # Rebalance the window. mqlocal's value is graph structure (entities +
    # relationships + claims), not raw source text — but the default split gives
    # the local block only 1 - text_unit_prop - community_prop (~0.35). Lowering
    # text_unit_prop widens the local block so the enlarged entity table doesn't
    # starve relationships. local_prop is derived (1 - the other two).
    tu_prop = os.environ.get("MQ_TEXT_UNIT_PROP")
    if tu_prop:
        engine.context_builder_params["text_unit_prop"] = float(tu_prop)
    comm_prop = os.environ.get("MQ_COMMUNITY_PROP")
    if comm_prop:
        engine.context_builder_params["community_prop"] = float(comm_prop)

    subqs = await _decompose(engine, query, n_subq)

    meta: dict = {
        "mode": mode,
        "n_subq_requested": n_subq,
        "n_subq_used": len(subqs),
        "subquestions": subqs,
        "max_context_tokens": engine.context_builder_params.get("max_context_tokens"),
        "text_unit_prop": engine.context_builder_params.get("text_unit_prop"),
        "community_prop": engine.context_builder_params.get("community_prop"),
        "local_prop": round(
            1
            - engine.context_builder_params.get("text_unit_prop", 0)
            - engine.context_builder_params.get("community_prop", 0),
            3,
        ),
    }

    if mode == "answer":
        return await _run_answer(engine, query, subqs, meta, judge)
    if mode != "pool":
        meta["warning"] = f"unknown MQ_MODE '{mode}', falling back to pool"
    return await _run_pool(
        engine,
        query,
        subqs,
        meta,
        strategy=strategy,
        max_extra=max_extra,
        rerank_topn=rerank_topn,
        main_weight=main_weight,
        prime=prime,
        llm_candidates=llm_candidates,
    )


async def _smoke() -> None:
    """Standalone smoke test: python -m query.multiquery_local "question"."""
    import sys
    from pathlib import Path

    if __package__ in (None, ""):  # direct-file execution
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from query.loaders import get_config, load_dataframes

    query = " ".join(sys.argv[1:]) or (
        "How does an unhedged foreign-currency debt position flow through to the final ICR?"
    )

    config = get_config()
    tables = load_dataframes(config)

    print(f"mode={os.environ.get('MQ_MODE', 'pool')}")
    print(f"Q: {query}\n")
    response, _context, meta = await multiquery_local_search(
        config=config,
        tables=tables,
        community_level=2,
        response_type="Multiple Paragraphs",
        query=query,
    )
    print("--- sub-questions ---")
    for i, s in enumerate(meta["subquestions"], 1):
        print(f"  {i}. {s}")
    print(f"\n--- meta --- llm_calls={meta.get('llm_calls')} mode={meta.get('mode')}")
    if meta.get("strategy") == "rerank":
        print(
            f"  rerank: kept={meta.get('rerank_kept')}/{meta.get('rerank_candidates')} "
            f"dropped_main={meta.get('rerank_dropped_main')} "
            f"promoted_sub={meta.get('rerank_promoted_sub')} "
            f"(main_entities={meta.get('main_entity_count')})"
        )
    elif meta.get("strategy") == "extra":
        print(
            f"  extra: injected={meta.get('extra_injected')}/{meta.get('extra_candidates')} "
            f"corroborated={meta.get('extra_corroborated')} "
            f"(main_entities={meta.get('main_entity_count')})"
        )
    if meta.get("judge"):
        print(f"  judge: {meta['judge']}")
    print("\n--- answer ---")
    print(response)


if __name__ == "__main__":
    import asyncio

    asyncio.run(_smoke())
