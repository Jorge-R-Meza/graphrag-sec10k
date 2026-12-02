"""Paired gleaning test: both modes answer the SAME follow-up question.

ab_stateless_gleaning.py runs two whole extractions, so the arms drift apart
from the first call on (different entity lists, different first answers) and a
difference cannot be pinned on the gleaning call. This script holds everything
before the gleaning call fixed:

1. Run the conversational extraction once over the sampled chunks, keeping
   every gleaning call's inputs: the pass's prompt (chunk + entity list) and
   the model's first answer.
2. For each of those, ask for the gleaning again, on the identical prompt and
   first answer, in both modes:
     - conversational: [prompt, first answer, continue prompt]   (N repeats)
     - stateless:      prompt + found-so-far addendum             (N repeats)
3. Score every gleaning answer against the first answer it follows.

The conversational repeats give the run-to-run spread on identical inputs; the
gleaning answer from step 1 is one more conversational sample.

Usage:
    uv run python -m experiments.ab_stateless_gleaning_paired [n_chunks] [repeats]
"""

from __future__ import annotations

import asyncio
import json
import logging
import statistics
import sys

from experiments.ab_stateless_gleaning import (
    EXPERIMENTS_DIR,
    PROJECT_ROOT,
    _run_arm,
    _sample_chunks,
)

OUT_DIR = EXPERIMENTS_DIR / "ab_stateless_gleaning_out"


def _score(first: str, answer: str, entity_types: list[str], relationship_pass: bool) -> dict:
    """What a gleaning answer adds to the first answer it follows."""
    from graphrag.index.operations.extract_graph.parser import (
        RECORD_DELIMITER,
        TUPLE_DELIMITER,
        parse_extraction_results,
    )
    from graphrag.index.operations.extract_graph.strategies.stateless_gleaning import (
        found_so_far,
        predicate_label,
    )

    found_entities, found_pairs = found_so_far(first, entity_types)
    ents, rels = parse_extraction_results(
        result=answer,
        source_id="",
        tuple_delimiter=TUPLE_DELIMITER,
        record_delimiter=RECORD_DELIMITER,
        entity_types=entity_types,
    )
    if not relationship_pass:
        titles = [str(x) for x in ents["title"]]
        return {
            "records": len(titles),
            "new": len({x for x in titles if x not in found_entities}),
            "repeat": sum(x in found_entities for x in titles),
            "off_task": len(rels),  # relationship records in the entity pass
        }
    new_pairs: set[tuple[str, str]] = set()
    new_label = same_label = no_label = 0
    for s, t, d in zip(rels["source"], rels["target"], rels["description"], strict=True):
        pair = (str(s), str(t))
        label = predicate_label(str(d))
        if label is None:
            no_label += 1
        if pair not in found_pairs:
            new_pairs.add(pair)
        elif label in found_pairs[pair]:
            same_label += 1
        else:
            new_label += 1
    return {
        "records": len(rels),
        "new": len(new_pairs),  # distinct pairs the first answer did not have
        "found_pair_new_label": new_label,
        "found_pair_same_label": same_label,
        "no_label": no_label,
        "off_task": len(ents),  # entity records in the relationship pass
    }


async def _glean_both_ways(config, cases: list[dict], repeats: int) -> None:
    from graphrag.index.operations.extract_graph.strategies.stateless_gleaning import (
        build_gleaning_addendum,
        found_so_far,
    )
    from graphrag_llm.completion import create_completion
    from graphrag_llm.utils import CompletionMessagesBuilder

    eg = config.extract_graph
    model = create_completion(config.get_completion_model_config(eg.completion_model_id))
    gate = asyncio.Semaphore(8)

    async def ask(messages) -> dict:
        async with gate:
            response = await model.completion_async(messages=messages)
        usage = getattr(response, "usage", None)
        return {
            "content": response.content or "",
            "prompt": (usage.prompt_tokens or 0) if usage else 0,
            "completion": (usage.completion_tokens or 0) if usage else 0,
        }

    async def one_case(case: dict) -> None:
        base, first, cont = case["base"], case["first"], case["continue"]
        conversational = (
            CompletionMessagesBuilder()
            .add_user_message(base)
            .add_assistant_message(first)
            .add_user_message(cont)
            .build()
        )
        entities, pairs = found_so_far(first, eg.entity_types)
        jobs = [ask(conversational) for _ in range(repeats)]
        if entities or pairs:  # the pipeline skips the pass when nothing parsed
            stateless = (
                CompletionMessagesBuilder()
                .add_user_message(base + build_gleaning_addendum(entities, pairs))
                .build()
            )
            jobs += [ask(stateless) for _ in range(repeats)]
        answers = await asyncio.gather(*jobs)
        case["conversational"] += answers[:repeats]
        case["stateless"] = answers[repeats:]

    await asyncio.gather(*(one_case(c) for c in cases))


def _report(cases: list[dict], entity_types: list[str]) -> None:
    for relationship_pass, title in ((False, "entity pass"), (True, "relationship pass")):
        group = [c for c in cases if c["relationship_pass"] == relationship_pass]
        if not group:
            continue
        print(f"\n=== {title}: {len(group)} gleaning question(s), identical inputs ===")
        per_case: dict[str, list[float]] = {"conversational": [], "stateless": []}
        for mode in ("conversational", "stateless"):
            scores = [
                [_score(c["first"], a["content"], entity_types, relationship_pass) for a in c[mode]]
                for c in group
            ]
            n_answers = sum(len(s) for s in scores)
            if not n_answers:
                continue
            keys = next(s for s in scores if s)[0].keys()
            mean = {
                k: sum(x[k] for s in scores for x in s) / n_answers for k in keys
            }
            tokens = [(a["prompt"], a["completion"]) for c in group for a in c[mode]]
            per_case[mode] = [
                statistics.mean(x["new"] for x in s) if s else 0.0 for s in scores
            ]
            print(
                f"{mode:>15}: {n_answers} answer(s) | per answer: "
                + " | ".join(f"{k} {v:.1f}" for k, v in mean.items())
                + f" | prompt tok {statistics.mean(p for p, _ in tokens):.0f}"
                + f" | completion tok {statistics.mean(c for _, c in tokens):.0f}"
            )
        conv, stat = per_case["conversational"], per_case["stateless"]
        if conv and stat:
            wins = sum(s > c for s, c in zip(stat, conv, strict=True))
            losses = sum(s < c for s, c in zip(stat, conv, strict=True))
            print(
                f"{'':>15}  per question, mean NEW items: stateless higher in {wins}, "
                f"lower in {losses}, tied in {len(conv) - wins - losses}"
            )
            print(f"{'':>15}  conversational: {[round(x, 1) for x in conv]}")
            print(f"{'':>15}  stateless:      {[round(x, 1) for x in stat]}")


def main() -> None:
    n_chunks = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    from graphrag.config.load_config import load_config

    config = load_config(root_dir=PROJECT_ROOT)
    chunks = _sample_chunks(n_chunks)
    base_run = asyncio.run(
        _run_arm("conversational", stateless=False, chunks=chunks, config=config, max_gleanings=1)
    )
    cases = [
        {
            "relationship_pass": c["relationship_pass"],
            "base": c["messages"][0]["content"],
            "first": c["messages"][1]["content"],
            "continue": c["messages"][2]["content"],
            # the pipeline's own gleaning answer is one conversational sample
            "conversational": [
                {"content": c["content"], "prompt": c["prompt"], "completion": c["completion"]}
            ],
            "stateless": [],
        }
        for c in base_run["per_call"]
        if c["n_messages"] == 3
    ]
    print(f"{len(cases)} gleaning question(s) captured; asking each {repeats}x per mode")
    asyncio.run(_glean_both_ways(config, cases, repeats))
    _report(cases, config.extract_graph.entity_types)

    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "paired_gleaning.json").write_text(json.dumps(cases, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT_DIR / 'paired_gleaning.json'}")


if __name__ == "__main__":
    main()
