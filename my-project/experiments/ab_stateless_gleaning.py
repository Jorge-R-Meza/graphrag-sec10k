"""A/B: conversational vs stateless gleaning on real sec10k chunks.

Arm A (baseline): gleaning as a chat continuation (CONTINUE_PROMPT appended to
the running conversation) — the stock GraphRAG behavior.
Arm B (stateless): each gleaning pass is a FRESH call — the original prompt
re-sent with an addendum listing everything found so far (entity names, and
relationship pairs in phase 2), asking only for the misses.

Both arms run the extraction recipe of this workspace's settings.yaml (prompts,
entity types, variant, inline endpoint classification, entity-list cap, filer
map) over the same SWKS chunks, same model, NO cache and NO pickle checkpoints,
so every call is real. Only ``stateless_gleanings`` differs between the arms.
Reported per arm: LLM calls, prompt/completion tokens, wall time, merged
entity/relationship counts, relationship records, and the record diff between
arms. For the relationship pass it also splits each chunk's gleaning records
into new pairs and records on a pair the first call already had.

``repeat`` as the third argument runs the conversational arm a second time: the
difference between those two identical runs is the run-to-run noise that any
A-vs-B difference has to exceed.

Usage:
    uv run python -m experiments.ab_stateless_gleaning [n_chunks] [max_gleanings] [repeat]
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
SEC10K_DIR = EXPERIMENTS_DIR / "sec10k_pred"

# Marks a relationship-pass prompt and a stateless gleaning call respectively.
REL_PROMPT_MARK = "KNOWN ENTITIES"
ADDENDUM_MARK = "-Previous extraction pass (INCOMPLETE)-"
REL_RECORD_RE = re.compile(
    r'\(\s*"?relationship"?\s*<\|>(.*?)<\|>(.*?)<\|>(.*?)<\|>\s*[\d.]+\s*\)', re.S
)
LABEL_RE = re.compile(r"\s*\[([A-Z][A-Z0-9_]+)\]")


class CountingModel:
    """Wraps an LLMCompletion, tallying calls and PER-CALL token usage.

    Per-call context load = prompt_tokens + completion_tokens (the window must
    hold both), recorded with the message count so gleaning calls (multi-message
    in conversational mode, single-message in stateless) are distinguishable.
    """

    def __init__(self, inner):
        self._inner = inner
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.max_messages = 0
        self.per_call: list[dict] = []  # one row per call, see completion_async

    async def completion_async(self, messages, **kwargs):
        self.calls += 1
        self.max_messages = max(self.max_messages, len(messages))
        response = await self._inner.completion_async(messages=messages, **kwargs)
        usage = getattr(response, "usage", None)
        p = (usage.prompt_tokens or 0) if usage is not None else 0
        c = (usage.completion_tokens or 0) if usage is not None else 0
        self.prompt_tokens += p
        self.completion_tokens += c
        base = str(messages[0]["content"])
        self.per_call.append({
            "prompt": p,
            "completion": c,
            "n_messages": len(messages),
            "relationship_pass": REL_PROMPT_MARK in base,
            "gleaning": len(messages) > 1 or ADDENDUM_MARK in base,
            # the text of the pass's base prompt up to any stateless addendum:
            # identical for a chunk's first call and its gleaning call
            "base_key": hash(base.split(ADDENDUM_MARK)[0].rstrip("# \n")),
            "content": getattr(response, "content", "") or "",
            # copied now: the chat builder keeps appending to its own list
            "messages": [
                {"role": str(m["role"]), "content": str(m["content"])} for m in messages
            ],
        })
        return response


def _sample_chunks(n: int) -> pd.DataFrame:
    tus = pd.read_parquet(SEC10K_DIR / "text_units.parquet")
    docs = pd.read_parquet(SEC10K_DIR / "documents.parquet")
    swks_ids = set(docs.loc[docs["title"].str.contains("SWKS"), "id"])
    swks = tus[tus["document_id"].isin(swks_ids)].reset_index(drop=True)
    idx = sorted(set(np.linspace(0, len(swks) - 1, n).astype(int)))
    sample = swks.iloc[idx][["id", "text", "document_id"]].reset_index(drop=True)
    print(f"sample: {len(sample)}/{len(swks)} SWKS chunks (evenly spaced)")
    return sample


async def _run_arm(
    label: str, stateless: bool, chunks: pd.DataFrame, config, max_gleanings: int
) -> dict:
    from graphrag.callbacks.noop_workflow_callbacks import NoopWorkflowCallbacks
    from graphrag.index.operations.extract_graph.extract_graph import (
        extract_graph as extractor,
    )
    from graphrag.index.utils.pickle_checkpoints import configure_checkpoints
    from graphrag_llm.completion import create_completion
    from graphrag_llm.embedding import create_embedding

    eg = config.extract_graph
    mc = config.get_completion_model_config(eg.completion_model_id)
    model = CountingModel(create_completion(mc))  # no cache: every call is real
    configure_checkpoints(False, None)  # and no per-chunk pickle restore either
    prompts = eg.resolved_prompts()

    # chunk -> filer name, as the build workflow derives it from filer_alias_file
    self_reference_map = None
    if eg.filer_alias_file:
        alias_map = json.loads(
            (PROJECT_ROOT / eg.filer_alias_file).read_text(encoding="utf-8")
        )
        docs = pd.read_parquet(SEC10K_DIR / "documents.parquet")
        canonical = {
            d: alias_map[str(title)]
            for d, title in zip(docs["id"], docs["title"], strict=True)
            if str(title) in alias_map
        }
        self_reference_map = {
            str(tu): canonical[d]
            for tu, d in zip(chunks["id"], chunks["document_id"], strict=True)
            if d in canonical
        }

    # cosine fill for the capped entity list, with the configured local embedder
    embed_texts = None
    embed_model_id = None
    if eg.two_phase and eg.entity_list_max:
        emc = config.get_embedding_model_config(config.embed_text.embedding_model_id)
        embedder = create_embedding(emc)
        embed_model_id = emc.model

        async def embed_texts(texts: list[str]) -> list[list[float]]:
            response = await embedder.embedding_async(input=texts)
            return [list(v) for v in response.embeddings]

    t0 = time.time()
    entities, relationships = await extractor(
        text_units=chunks,
        callbacks=NoopWorkflowCallbacks(),
        text_column="text",
        id_column="id",
        model=model,  # type: ignore[arg-type]
        prompt=prompts.extraction_prompt,
        entity_types=eg.entity_types,
        max_gleanings=max_gleanings,
        num_threads=8,
        async_type=config.async_mode,
        two_phase=eg.two_phase,
        relationship_prompt=prompts.relationship_prompt,
        relationship_passes=eg.relationship_passes,
        inline_endpoint_classification=eg.inline_endpoint_classification,
        phase1_entities_only=eg.phase1_entities_only,
        pass_entity_list=eg.pass_entity_list,
        entity_list_max=eg.entity_list_max,
        embed_texts=embed_texts,
        embed_model_id=embed_model_id,
        variant=eg.variant,
        self_reference_map=self_reference_map,
        stateless_gleanings=stateless,
        merge_name_variants=eg.merge_name_variants,
    )
    elapsed = time.time() - t0
    result = {
        "label": label,
        "elapsed_s": elapsed,
        "calls": model.calls,
        "prompt_tokens": model.prompt_tokens,
        "completion_tokens": model.completion_tokens,
        "max_messages": model.max_messages,
        "per_call": model.per_call,
        "entities": entities,
        "relationships": relationships,
    }
    print(
        f"[{label}] {elapsed:.0f}s | {model.calls} calls | "
        f"{model.prompt_tokens} prompt tok | {model.completion_tokens} completion tok | "
        f"max msgs/call {model.max_messages} | "
        f"{len(entities)} entities | {len(relationships)} relationships"
    )
    return result


def _print_context_load(result: dict, limit: int = 40_000) -> None:
    """Per-call context load (prompt+completion) vs the model window."""
    loads = sorted(
        (c["prompt"] + c["completion"], c) for c in result["per_call"]
    )
    if not loads:
        return
    totals = [t for t, _ in loads]
    n_over = sum(t > limit for t in totals)
    p50 = totals[len(totals) // 2]
    print(
        f"{result['label']:>18}: per-call ctx p50={p50}  "
        f"max={totals[-1]}  over-{limit // 1000}k={n_over}/{len(totals)}"
    )
    for t, c in loads[-3:]:
        print(
            f"{'':>20}top call: {t} tok "
            f"(prompt {c['prompt']} + completion {c['completion']}, "
            f"{c['n_messages']} msg)"
        )


def _records(rels: pd.DataFrame) -> int:
    """Relationship records before the (source, target) merge."""
    return int(sum(len(d) if isinstance(d, (list, np.ndarray)) else 1 for d in rels["description"]))


def _rel_records(content: str) -> list[tuple[str, str, str | None]]:
    out = []
    for s, t, d in REL_RECORD_RE.findall(content):
        m = LABEL_RE.match(d)
        out.append((s.strip().upper(), t.strip().upper(), m.group(1) if m else None))
    return out


def _print_gleaning_split(result: dict) -> None:
    """Relationship pass: what each chunk's gleaning call added to its first call."""
    first: dict[int, list] = {}
    glean: dict[int, list] = {}
    for c in result["per_call"]:
        if c["relationship_pass"]:
            (glean if c["gleaning"] else first).setdefault(c["base_key"], []).extend(
                _rel_records(c["content"])
            )
    n_first = sum(len(v) for v in first.values())
    new_pair = same_pair_new_label = same_pair_same_label = unmatched = 0
    for key, records in glean.items():
        if key not in first:
            unmatched += len(records)
            continue
        labels: dict[tuple[str, str], set] = {}
        for s, t, label in first[key]:
            labels.setdefault((s, t), set()).add(label)
        for s, t, label in records:
            if (s, t) not in labels:
                new_pair += 1
            elif label in labels[s, t]:
                same_pair_same_label += 1
            else:
                same_pair_new_label += 1
    print(
        f"{result['label']:>18}: first-call records {n_first} | gleaning records "
        f"{new_pair + same_pair_new_label + same_pair_same_label + unmatched}: "
        f"new pair {new_pair}, found pair + new label {same_pair_new_label}, "
        f"found pair + same label {same_pair_same_label}, unmatched {unmatched}"
    )


def _pairs(rels: pd.DataFrame) -> set:
    return {
        tuple(sorted((str(s), str(t))))
        for s, t in zip(rels["source"], rels["target"], strict=True)
    }


def main() -> None:
    n_chunks = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    max_gleanings = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    repeat = len(sys.argv) > 3 and sys.argv[3] == "repeat"
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)

    from graphrag.config.load_config import load_config

    config = load_config(root_dir=PROJECT_ROOT)
    chunks = _sample_chunks(n_chunks)
    print(f"max_gleanings={max_gleanings}")

    a = asyncio.run(_run_arm("A conversational", stateless=False, chunks=chunks, config=config, max_gleanings=max_gleanings))
    b = asyncio.run(_run_arm("B stateless", stateless=True, chunks=chunks, config=config, max_gleanings=max_gleanings))

    runs = [a, b]
    if repeat:
        runs.append(asyncio.run(_run_arm("A2 conv. repeat", stateless=False, chunks=chunks, config=config, max_gleanings=max_gleanings)))

    ents_a, ents_b = set(a["entities"]["title"]), set(b["entities"]["title"])
    pairs_a, pairs_b = _pairs(a["relationships"]), _pairs(b["relationships"])

    print("\n=== A/B summary ===")
    for r in runs:
        e, rel = r["entities"], r["relationships"]
        rpe = len(rel) / max(1, len(e))
        print(
            f"{r['label']:>18}: {len(e):4d} ents | {len(rel):4d} rels | "
            f"{_records(rel):4d} rel records | "
            f"r/e {rpe:.2f} | {r['calls']} calls | "
            f"{r['prompt_tokens'] + r['completion_tokens']} total tok | "
            f"{r['elapsed_s']:.0f}s"
        )
    print("\n=== per-call context load (40k window) ===")
    for r in runs:
        _print_context_load(r)

    print("\n=== relationship pass: what the gleaning call added ===")
    for r in runs:
        _print_gleaning_split(r)

    print(f"\nentities   A∩B={len(ents_a & ents_b)}  A-only={len(ents_a - ents_b)}  B-only={len(ents_b - ents_a)}")
    print(f"rel pairs  A∩B={len(pairs_a & pairs_b)}  A-only={len(pairs_a - pairs_b)}  B-only={len(pairs_b - pairs_a)}")
    if repeat:
        ents_a2 = set(runs[2]["entities"]["title"])
        pairs_a2 = _pairs(runs[2]["relationships"])
        print("noise floor (A vs its repeat A2):")
        print(f"entities   A∩A2={len(ents_a & ents_a2)}  A-only={len(ents_a - ents_a2)}  A2-only={len(ents_a2 - ents_a)}")
        print(f"rel pairs  A∩A2={len(pairs_a & pairs_a2)}  A-only={len(pairs_a - pairs_a2)}  A2-only={len(pairs_a2 - pairs_a)}")
    print("\nB-only entities (sample):", sorted(ents_b - ents_a)[:15])
    print("A-only entities (sample):", sorted(ents_a - ents_b)[:15])

    out = EXPERIMENTS_DIR / "ab_stateless_gleaning_out"
    out.mkdir(exist_ok=True)
    tags = ["conversational", "stateless", "conversational_repeat"]
    for r, tag in zip(runs, tags, strict=False):
        r["entities"].to_parquet(out / f"entities_{tag}.parquet")
        r["relationships"].to_parquet(out / f"relationships_{tag}.parquet")
        (out / f"calls_{tag}.json").write_text(
            json.dumps(r["per_call"], indent=1), encoding="utf-8"
        )
    print(f"\nwrote parquets and per-call logs to {out}")


if __name__ == "__main__":
    main()
