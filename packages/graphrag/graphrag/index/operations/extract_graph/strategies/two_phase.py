# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Two-phase graph extraction (toggle: ``extract_graph.two_phase``).

Phase 1 discovers entities across every chunk and merges them into a
document-wide list; one or more relationship passes then re-read each chunk
with that list as salience context. Composes the other strategies according
to config: inline endpoint classification, orphan classification (variant),
filer self-reference renaming, and stateless gleanings. Also owns the
per-chunk pickle checkpoints that make an interrupted run resumable.
"""

import json
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from graphrag.callbacks.workflow_callbacks import WorkflowCallbacks
from graphrag.config.enums import AsyncType
from graphrag.index.operations.extract_graph.graph_extractor import GraphExtractor
from graphrag.index.operations.extract_graph.parser import (
    empty_entities_df,
    empty_relationships_df,
)
from graphrag.index.operations.extract_graph.strategies.inline_classify import (
    classify_chunk_endpoints,
)
from graphrag.index.operations.extract_graph.strategies.name_variants import (
    fold_name_variants,
    name_key,
)
from graphrag.index.operations.extract_graph.strategies.orphan_classify import (
    ORPHAN_FALLBACK_TYPE,
    classify_orphan_endpoints,
)
from graphrag.index.operations.extract_graph.strategies.self_reference import (
    rename_self_references,
)
from graphrag.index.operations.extract_graph.utils import (
    filter_orphan_relationships,
    merge_entities,
    merge_relationships,
)
from graphrag.index.utils.derive_from_rows import derive_from_rows
from graphrag.index.utils.pickle_checkpoints import (
    checkpoint_dir,
    load_checkpoint,
    md5_hex,
    safe_name,
    write_checkpoint,
)
from graphrag.prompts.index.extract_graph import (
    ENTITY_CONTINUE_PROMPT,
    RELATIONSHIP_CONTINUE_PROMPT,
)

if TYPE_CHECKING:
    from graphrag_llm.completion import LLMCompletion

logger = logging.getLogger(__name__)

TwoPhaseVariant = Literal["v5", "v4_middle_path", "v4_clean_inferred"]


def config_fingerprint(
    *,
    entity_types: list[str],
    variant: str,
    entity_prompt: str,
    relationship_prompt: str,
    max_gleanings: int,
    relationship_passes: int,
    inline_endpoint_classification: bool,
    phase1_entities_only: bool,
    pass_entity_list: bool,
    stateless_gleanings: bool,
    self_reference_map: dict[str, str] | None = None,
    entity_list_max: int | None = None,
    entity_list_embedder: str | None = None,
    merge_name_variants: bool = False,
) -> str:
    """8-hex-char fingerprint of every knob that changes extraction output.

    Keys the per-chunk pickle checkpoints (and, via the corpus hash, their
    directory): any config change starts a fresh checkpoint set instead of
    silently reusing stale ones. The key set and value spellings are pinned
    by a unit test — changing them orphans every in-flight checkpoint, so do
    it deliberately, never as a refactoring side effect.
    """
    return md5_hex(
        json.dumps(
            {
                "entity_types": entity_types,
                "variant": variant,
                "entity_prompt": entity_prompt,
                "relationship_prompt": relationship_prompt,
                "max_gleanings": max_gleanings,
                "relationship_passes": relationship_passes,
                "inline_endpoint_classification": inline_endpoint_classification,
                "phase1_entities_only": phase1_entities_only,
                "pass_entity_list": pass_entity_list,
                "entity_list_max": entity_list_max,
                # The fill strategy (and which embedding model ranks it)
                # changes every capped pass-2 prompt, so it must not reuse
                # another selection's checkpoints. None = frequency fill.
                "entity_list_embedder": entity_list_embedder,
                "stateless_gleanings": stateless_gleanings,
                # Folding spelling variants changes the entity list every
                # relationship pass is prompted with.
                "merge_name_variants": merge_name_variants,
                # The filer map changes both the DOCUMENT IDENTITY preamble and
                # the post-extraction renames, so a different map must not
                # reuse another run's checkpoints.
                "filer_alias": (
                    sorted(self_reference_map.items()) if self_reference_map else None
                ),
            },
            sort_keys=True,
        )
    )[:8]


async def extract_graph_two_phase(
    text_units: pd.DataFrame,
    callbacks: WorkflowCallbacks,
    text_column: str,
    id_column: str,
    model: "LLMCompletion",
    entity_prompt: str,
    relationship_prompt: str,
    entity_types: list[str],
    max_gleanings: int,
    num_threads: int,
    async_type: AsyncType,
    relationship_passes: int = 2,
    inline_endpoint_classification: bool = False,
    phase1_entities_only: bool = False,
    pass_entity_list: bool = True,
    entity_list_max: int | None = None,
    embed_texts: Callable[[list[str]], Awaitable[list[list[float]]]] | None = None,
    embed_model_id: str | None = None,
    variant: TwoPhaseVariant = "v5",
    self_reference_map: dict[str, str] | None = None,
    stateless_gleanings: bool = False,
    merge_name_variants: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run iterative two-phase graph extraction.

    Pass 1 discovers entities across every chunk and merges them into a
    document-wide list. Then one or more combined passes re-read each chunk with
    that list as salience context (flagging which spans are first-class entities
    even when they read as ordinary prose locally) and extract entities AND
    relationships. Each pass's entities — with the model's own type assignment —
    are merged into the set and feed the next pass's salience list, so later
    passes can connect chunks to entities first surfaced elsewhere. The loop runs
    up to ``relationship_passes`` times, stopping once a pass surfaces no new
    entities.

    How undeclared endpoints are handled is controlled by ``variant``:
    - ``"v5"`` filters them out: an endpoint never declared as an entity is
      dropped, rather than minted with a fabricated type — every node keeps a
      model-assigned type, at the cost of losing edges to undeclared spans.
    - ``"v4_middle_path"`` instead runs a dedicated classification pass that
      asks the model to infer a type (from the configured ``entity_types``) and
      a short description for each orphan, grounded in the relationship
      snippets that reference it. The classified orphans are merged into the
      entity set so their edges survive the final orphan filter; any orphan the
      classifier fails to recover still drops out.
    - ``"v4_clean_inferred"`` runs the same classification pass but additionally
      promotes the residual orphans the classifier missed with a generic
      ``UNKNOWN`` type, so the final orphan filter drops nothing — matching v4's
      density while keeping inferred (not hardcoded) types for everything the
      model could classify.

    With ``merge_name_variants`` every cross-chunk merge below is preceded by
    a rename of spelling variants to one representative (see
    ``strategies/name_variants``), so "GLOBAL FOUNDRIES" and "GLOBALFOUNDRIES"
    reach the merge, the entity list of the next pass, and summarization as
    one entity. The raw per-chunk records keep the model's spellings; the
    representatives are re-picked from the full record set at each merge.
    """
    entity_extractor = GraphExtractor(
        model=model,
        prompt=entity_prompt,
        max_gleanings=max_gleanings,
        on_error=lambda e, s, d: logger.error(
            "Entity Extraction Error", exc_info=e, extra={"stack": s, "details": d}
        ),
        # Phase 1 keeps only entity records, so when the extraction prompt is
        # entities-only the gleaning continuation must be too — the default one
        # asks for relationships that would contradict the prompt and be
        # discarded anyway.
        continue_prompt=ENTITY_CONTINUE_PROMPT if phase1_entities_only else None,
        stateless_gleanings=stateless_gleanings,
    )

    # ---- Layer-3 recovery: per-chunk pickle checkpoints ---------------------
    # If the endpoint disconnects mid-stage after the retry budget is spent,
    # every completed chunk survives as a pickle in the temp dir and a re-run
    # only re-sends the remainder. The directory is keyed by corpus ids PLUS a
    # config fingerprint (types, variant, prompts, extraction flags), so any
    # config change starts a fresh directory instead of silently reusing stale
    # checkpoints.
    cfg_fp = config_fingerprint(
        entity_types=entity_types,
        variant=variant,
        entity_prompt=entity_prompt,
        relationship_prompt=relationship_prompt,
        max_gleanings=max_gleanings,
        relationship_passes=relationship_passes,
        inline_endpoint_classification=inline_endpoint_classification,
        phase1_entities_only=phase1_entities_only,
        pass_entity_list=pass_entity_list,
        stateless_gleanings=stateless_gleanings,
        self_reference_map=self_reference_map,
        entity_list_max=entity_list_max,
        entity_list_embedder=(embed_model_id if embed_texts is not None else None),
        merge_name_variants=merge_name_variants,
    )
    chunk_ids = [str(i) for i in text_units[id_column]]
    corpus_hash = md5_hex(",".join(sorted(set(chunk_ids))) + cfg_fp)
    ckpt_dir = checkpoint_dir("graphrag_p2", corpus_hash)

    def _p1_path(chunk_id: str) -> Path:
        # Pass index -1 is the phase-1 sentinel.
        return ckpt_dir / f"pass_-1_p1_{cfg_fp}_{safe_name(chunk_id)}.pkl"

    p1_saved: dict[str, pd.DataFrame] = {}
    for chunk_id in chunk_ids:
        cached = load_checkpoint(_p1_path(chunk_id))
        if cached is not None:
            p1_saved[chunk_id] = cached

    async def entities_strategy(row):
        # Reuse the tuned extraction prompt but keep only the entity records.
        entities_df, _relationships_df = await entity_extractor(
            row[text_column].strip(),
            entity_types=entity_types,
            source_id=row[id_column],
        )
        rename_self_references(
            entities_df, ["title"], self_reference_map, str(row[id_column])
        )
        # Checkpoint PRODUCTIVE results only: a failed call is swallowed by the
        # extractor's error handler and returns an empty frame, and freezing
        # that as a checkpoint would make every resume skip the chunk instead
        # of retrying it. A legitimately-empty chunk just re-runs — cheap.
        if not entities_df.empty:
            write_checkpoint(_p1_path(str(row[id_column])), entities_df)
        return entities_df

    p1_pending = text_units[~text_units[id_column].astype(str).isin(p1_saved)]
    if p1_saved:
        logger.info(
            "phase 1: restored %d/%d chunk(s) from checkpoints; %d pending",
            len(p1_saved),
            len(chunk_ids),
            len(p1_pending),
        )
    phase1_results = await derive_from_rows(
        p1_pending,
        entities_strategy,
        callbacks,
        num_threads=num_threads,
        async_type=async_type,
        progress_msg="extract graph (phase 1: entities): ",
    )

    # Canonical filer names win when a group of spelling variants holds one.
    preferred_names = set((self_reference_map or {}).values())

    def merged_entities(
        entity_frames: list[pd.DataFrame], relationship_frames: list[pd.DataFrame]
    ) -> pd.DataFrame:
        """Cross-chunk entity merge, folding spelling variants first if enabled."""
        if merge_name_variants:
            folded, _, _ = fold_name_variants(
                entity_frames, relationship_frames, preferred_names
            )
            entity_frames = folded or entity_frames
        return merge_entities(entity_frames)

    entity_dfs = list(p1_saved.values()) + [e for e in phase1_results if e is not None]
    entities = merged_entities(entity_dfs, [])

    if len(entities) == 0:
        return entities, empty_relationships_df()

    relationship_extractor = GraphExtractor(
        model=model,
        prompt=relationship_prompt,
        max_gleanings=max_gleanings,
        on_error=lambda e, s, d: logger.error(
            "Relationship Extraction Error",
            exc_info=e,
            extra={"stack": s, "details": d},
        ),
        # Conversational gleaning continues the chat asking for missed
        # RELATIONSHIPS only (the default continuation asks for entities).
        continue_prompt=RELATIONSHIP_CONTINUE_PROMPT,
        # A stateless phase-2 gleaning call re-sends the relationship prompt —
        # known-entity list included — plus the relationships found by the
        # previous pass, so the model hunts only for missed edges.
        stateless_gleanings=stateless_gleanings,
    )

    # Per-chunk-shaped entity frames (title/type/description/source_id) so the
    # entity set can be re-merged as later passes surface more entities.
    raw_entity_dfs = list(entity_dfs)
    all_relationship_dfs: list[pd.DataFrame] = []

    # Chunk id -> the effective entity-reference string (identity preamble
    # included) that chunk last ran productively with. At temperature 0 an
    # identical reference means an identical prompt and an identical
    # completion, so the call is skipped instead of re-sent. Keyed per chunk
    # (not per pass) so the guard stays correct if reference selection ever
    # becomes chunk-specific (e.g. top-k lists for small-context endpoints).
    prev_chunk_refs: dict[str, str] = {}

    def _effective_reference(chunk_id: str, ref: str) -> str:
        # Tell the model WHOSE document it is reading. Without this, a
        # corpus-wide salience list invites resolving "we/the Company" to the
        # wrong filer (observed: a predicate-discipline prompt pushed the
        # model to name companies instead of writing THE COMPANY, and it
        # systematically guessed another filer from the list). The filer is
        # known deterministically per chunk, so state it rather than leave it
        # to inference. Prepended to the reference string so the per-chunk
        # skip logic keys on the full effective prompt.
        filer = (self_reference_map or {}).get(chunk_id)
        if not filer:
            return ref
        return (
            f"DOCUMENT IDENTITY: This passage is from {filer}'s filing. "
            f'In this passage, "we", "our", "us", "the Company", and '
            f'"the Registrant" refer to {filer}. Attribute every '
            f"self-referential statement to {filer} — never to another "
            f"company, even one on this list.\n\n{ref}"
        )

    # Cosine-fill support: chunk vectors are constant across passes, so embed
    # them once; title vectors accumulate as passes mint new entities. A
    # failed embedder degrades to frequency fill (logged) rather than
    # failing the pipeline.
    use_cosine = bool(pass_entity_list and entity_list_max and embed_texts)
    chunk_vecs: dict[str, np.ndarray] = {}
    title_vecs: dict[str, np.ndarray] = {}
    if use_cosine and embed_texts is not None:
        try:
            texts = [str(row[text_column]) for _, row in text_units.iterrows()]
            vecs = await _embed_unit_vectors(embed_texts, texts)
            chunk_vecs = dict(zip(chunk_ids, vecs, strict=True))
        except Exception:
            logger.exception(
                "entity-list embedder failed on chunk texts; "
                "falling back to frequency fill"
            )
            use_cosine = False

    for pass_index in range(max(1, relationship_passes)):
        # Ablation hook: with pass_entity_list=False the relationship passes run
        # WITHOUT the document-wide salience list. This also neuters the
        # multi-pass feedback — each pass then re-reads the same chunk with the
        # same (empty) list, so passes 2+ are near-redundant re-extractions
        # rather than connecting chunks to newly-surfaced entities.
        entity_reference = (
            _format_entity_reference(entities) if pass_entity_list else ""
        )
        # Per-chunk salience selection: with entity_list_max set, each chunk
        # carries its own subset of the merged list — every title present in
        # the chunk plus the highest-frequency titles document-wide — instead
        # of the full list, which outgrows the model's context window on a
        # large corpus. Selection is a pure function of the merged set, so
        # hashing the FULL list still distinguishes passes for the checkpoint
        # key; the skip-guard and restore use the per-chunk reference the
        # call actually carried.
        if pass_entity_list and entity_list_max:
            if use_cosine and embed_texts is not None:
                # top up vectors for titles minted since the last pass
                missing = sorted(set(entities["title"].astype(str)) - title_vecs.keys())
                if missing:
                    try:
                        vectors = await _embed_unit_vectors(embed_texts, missing)
                        title_vecs.update(zip(missing, vectors, strict=True))
                    except Exception:
                        logger.exception(
                            "entity-list embedder failed on titles; "
                            "falling back to frequency fill"
                        )
                        use_cosine = False
            chunk_refs = {
                str(row[id_column]): _select_entity_reference(
                    entities,
                    str(row[text_column]),
                    entity_list_max,
                    title_vecs=title_vecs if use_cosine else None,
                    chunk_vec=(
                        chunk_vecs.get(str(row[id_column])) if use_cosine else None
                    ),
                )
                for _, row in text_units.iterrows()
            }
        else:
            chunk_refs = dict.fromkeys(chunk_ids, entity_reference)
        prev_titles = set(entities["title"])
        # Name keys of the known entities: an endpoint that is only another
        # spelling of one of them is not a new endpoint, so it is not sent to
        # inline classification (the merge renames it to the known entity).
        known_keys = (
            frozenset(name_key(str(t)) for t in prev_titles)
            if merge_name_variants
            else frozenset()
        )

        # Per-pass checkpoint key: the entity reference IS this pass's prompt
        # context, so its hash distinguishes passes — when the entity list
        # changes between passes, a prior pass's checkpoints are not reused.
        ref_hash = md5_hex(entity_reference)[:8]

        def _p2_path(chunk_id: str, pass_idx=pass_index, ref=ref_hash) -> Path:
            return ckpt_dir / f"pass_{pass_idx}_{ref}_{safe_name(chunk_id)}.pkl"

        p2_saved: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
        for chunk_id in chunk_ids:
            cached = load_checkpoint(_p2_path(chunk_id))
            if cached is not None:
                p2_saved[chunk_id] = cached
                # A checkpoint is only ever written after a PRODUCTIVE call
                # with this pass's reference, so restoring it re-establishes
                # the skip-guard state the interrupted run had.
                prev_chunk_refs[chunk_id] = _effective_reference(
                    chunk_id, chunk_refs[chunk_id]
                )

        pass_counts = {"sent": 0, "skipped": 0}

        async def second_pass_strategy(
            row,
            refs=chunk_refs,
            known=frozenset(prev_titles),
            keys=known_keys,
            ckpt_path=_p2_path,
            counts=pass_counts,
        ):
            text = row[text_column].strip()
            chunk_id = str(row[id_column])
            ref = _effective_reference(chunk_id, refs[chunk_id])
            if prev_chunk_refs.get(chunk_id) == ref:
                # Same reference as the last pass this chunk ran with: the
                # prompt is byte-identical, so at temp 0 the output would be a
                # repeat. Contribute nothing instead of re-asking. No
                # checkpoint either — a skip is a deliberate no-contribution,
                # and freezing the prior pass's frames under this pass's key
                # would double-count them on a resume.
                counts["skipped"] += 1
                return empty_entities_df(), empty_relationships_df()
            counts["sent"] += 1
            # Combined extraction: keep BOTH the model's typed entity records and
            # its relationships. Keeping the entities (instead of discarding them
            # and re-minting endpoints) preserves the model-assigned type and
            # removes the redundant drop-then-promote cycle.
            entities_df, relationships_df = await relationship_extractor(
                text,
                entity_types=entity_types,
                source_id=row[id_column],
                entity_reference=ref,
            )
            rename_self_references(entities_df, ["title"], self_reference_map, chunk_id)
            rename_self_references(
                relationships_df, ["source", "target"], self_reference_map, chunk_id
            )
            if not entities_df.empty or not relationships_df.empty:
                # Record the reference only after a PRODUCTIVE call. A failed
                # call (e.g. a network outage) is swallowed by the extractor's
                # error handler and returns empty frames — recording the
                # reference then would make every later pass skip the chunk
                # instead of retrying it.
                prev_chunk_refs[chunk_id] = ref
            if inline_endpoint_classification and not relationships_df.empty:
                # Classify this chunk's new endpoints NOW, with the chunk text in
                # context, so their descriptions are passage-grounded like
                # phase-1 entities. Minted inside the pass loop, they reach the
                # convergence check and unlock subsequent passes.
                declared = known | set(entities_df["title"].astype(str))
                if keys:
                    declared |= {
                        endpoint
                        for column in ("source", "target")
                        for endpoint in relationships_df[column].astype(str)
                        if name_key(endpoint) in keys
                    }
                minted = await classify_chunk_endpoints(
                    text=text,
                    relationships=relationships_df,
                    known_titles=declared,
                    entity_types=entity_types,
                    model=model,
                    source_id=row[id_column],
                )
                if not minted.empty:
                    entities_df = pd.concat([entities_df, minted], ignore_index=True)
            # Checkpoint productive results only — see the phase-1 note. The
            # inline-classified endpoints are already concatenated in, so the
            # checkpoint holds the complete pass result for this chunk.
            if not entities_df.empty or not relationships_df.empty:
                write_checkpoint(
                    ckpt_path(str(row[id_column])), (entities_df, relationships_df)
                )
            return entities_df, relationships_df

        p2_pending = text_units[~text_units[id_column].astype(str).isin(p2_saved)]
        if p2_saved:
            logger.info(
                "phase 2 pass %d: restored %d/%d chunk(s) from checkpoints; %d pending",
                pass_index + 1,
                len(p2_saved),
                len(chunk_ids),
                len(p2_pending),
            )
        pass_results = await derive_from_rows(
            p2_pending,
            second_pass_strategy,
            callbacks,
            num_threads=num_threads,
            async_type=async_type,
            progress_msg=(
                f"extract graph (phase 2 pass {pass_index + 1}/"
                f"{max(1, relationship_passes)}): "
            ),
        )

        raw_entity_dfs.extend(e for e, _ in p2_saved.values() if not e.empty)
        all_relationship_dfs.extend(r for _, r in p2_saved.values() if not r.empty)
        raw_entity_dfs.extend(r[0] for r in pass_results if r is not None)
        all_relationship_dfs.extend(
            r[1] for r in pass_results if r is not None and not r[1].empty
        )

        logger.info(
            "phase 2 pass %d: sent %d chunk call(s), skipped %d "
            "(unchanged entity reference)",
            pass_index + 1,
            pass_counts["sent"],
            pass_counts["skipped"],
        )
        if pass_counts["sent"] == 0 and not p2_saved:
            # Every chunk was skipped by the unchanged-reference guard and
            # nothing was restored: the pass was fully redundant. (A pass that
            # restored checkpoints still advances — the interrupted run may
            # have progressed further, and the next pass's guard keeps its
            # cost at zero.)
            break

        # New entities (with their model types) feed the next pass's salience
        # list so other chunks can connect to them.
        entities = merged_entities(raw_entity_dfs, all_relationship_dfs)
        if set(entities["title"]) == prev_titles:
            break  # converged: this pass surfaced no new entities

    if merge_name_variants:
        # Final fold over the complete record set: entities and relationships
        # are renamed with the same representatives, so every edge lands on
        # the merged node and each merged entity carries all its variants'
        # descriptions and text units into summarization.
        folded_entities, all_relationship_dfs, _ = fold_name_variants(
            raw_entity_dfs, all_relationship_dfs, preferred_names
        )
        if folded_entities:
            raw_entity_dfs = folded_entities
            entities = merge_entities(raw_entity_dfs)

    relationships = (
        merge_relationships(all_relationship_dfs)
        if all_relationship_dfs
        else empty_relationships_df()
    )

    if variant in ("v4_middle_path", "v4_clean_inferred"):
        # Promote orphan endpoints (in some relationship but never declared as
        # an entity) into the entity set with LLM-inferred types, so their
        # edges aren't dropped by the orphan filter below. The v4 design also
        # promoted them, but with a hardcoded `TERMINOLOGY` type; here every
        # classified entity gets a real model-assigned type.
        #
        # v4_clean_inferred additionally mints the residual orphans the
        # classifier could not type (fallback_type) so NO edge is dropped,
        # reproducing v4's density. v4_middle_path leaves that residual to the
        # orphan filter below (cleaner, but slightly sparser than v4).
        promoted = await classify_orphan_endpoints(
            relationships=relationships,
            known_titles=set(entities["title"]),
            entity_types=entity_types,
            model=model,
            fallback_type=(
                ORPHAN_FALLBACK_TYPE if variant == "v4_clean_inferred" else None
            ),
        )
        if not promoted.empty:
            raw_entity_dfs.append(promoted)
            entities = merge_entities(raw_entity_dfs)

    # Endpoints the model used in a relationship but never declared as an entity
    # anywhere drop out here, rather than being minted with a fabricated type.
    # In the v4_middle_path variant most orphans have been promoted above, so
    # this filter only removes the residual unclassifiable endpoints.
    relationships = filter_orphan_relationships(relationships, entities)

    return (entities, relationships)


def _format_entity_reference(entities: pd.DataFrame) -> str:
    """Render the merged entity list as a compact, stable reference block.

    Three deliberate choices:
    - Bare titles only (no `[type]`): weaker models copy a trailing `[type]`
      annotation straight into relationship endpoint names, fragmenting the
      graph ("ACTUARIAL RECOMMENDATION [TERMINOLOGY]" as a separate node).
    - Deduplicated: entities merge on (title, type), so a title the model
      typed two ways would otherwise render as two identical bullets.
    - Sorted: a stable string makes the relationship-pass prompt identical
      across runs, so its cache hits on resume instead of re-issuing every call.
    """
    return "\n".join(f"- {t}" for t in sorted(set(entities["title"].astype(str))))


async def _embed_unit_vectors(
    embed_texts: Callable[[list[str]], Awaitable[list[list[float]]]],
    texts: list[str],
    batch_size: int = 256,
) -> list[np.ndarray]:
    """Embed texts in batches and L2-normalize, so cosine = dot product."""
    out: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        for vec in await embed_texts(texts[i : i + batch_size]):
            v = np.asarray(vec, dtype=np.float64)
            out.append(v / max(float(np.linalg.norm(v)), 1e-12))
    return out


def _select_entity_reference(
    entities: pd.DataFrame,
    chunk_text: str,
    max_titles: int,
    *,
    title_vecs: dict[str, np.ndarray] | None = None,
    chunk_vec: np.ndarray | None = None,
) -> str:
    """Per-chunk salience list, capped at ``max_titles`` entity titles.

    Tier 1 — always kept: every merged title that occurs verbatim in this
    chunk (case-insensitive). The list's job is name canonicalization, and
    a chunk's own entities are non-negotiable.

    Tier 2 — the fill, up to the cap: ranked by cosine similarity between
    title and chunk (unit vectors from the configured embedding model) when
    vectors are provided — putting the semantically relevant referents in
    front of the chunk so paraphrases ("the modem chip") resolve to canonical
    names instead of minting variant nodes. Without vectors the fill falls
    back to document-wide frequency (the corpus's connective tissue). Ties
    break alphabetically and the rendered list is sorted, so identical
    inputs produce byte-identical prompts for the cache and the per-chunk
    skip-guard.
    """
    freq = (
        entities
        .assign(title=entities["title"].astype(str))
        .groupby("title")["frequency"]
        .sum()
        .sort_index()
    )
    upper = chunk_text.upper()
    present = {t for t in freq.index if t.upper() in upper}
    rest = freq.drop(index=list(present))
    budget = max(0, max_titles - len(present))
    if title_vecs is not None and chunk_vec is not None:
        scored = sorted(
            (
                (
                    float(np.dot(title_vecs[t], chunk_vec))
                    if t in title_vecs
                    else -1.0,
                    t,
                )
                for t in rest.index
            ),
            key=lambda st: (-st[0], st[1]),
        )
        fill = [t for _, t in scored[:budget]]
    else:
        fill = list(rest.sort_values(ascending=False, kind="stable").index[:budget])
    return "\n".join(f"- {t}" for t in sorted(present.union(fill)))
