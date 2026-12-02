# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Post-pass orphan endpoint classification (selected by ``extract_graph.variant``).

Used by the ``v4_middle_path`` and ``v4_clean_inferred`` variants after the
relationship passes: orphan endpoints (used in a relationship but never
declared as an entity) are promoted with model-inferred types so their edges
survive the orphan filter.
"""

import asyncio
import logging
from typing import TYPE_CHECKING

import pandas as pd
from graphrag_llm.utils import CompletionMessagesBuilder

from graphrag.index.operations.extract_graph.parser import (
    RECORD_DELIMITER,
    TUPLE_DELIMITER,
    empty_entities_df,
    parse_extraction_results,
)
from graphrag.prompts.index.extract_graph import CLASSIFY_ORPHAN_ENDPOINTS_PROMPT

if TYPE_CHECKING:
    from graphrag_llm.completion import LLMCompletion
    from graphrag_llm.types import LLMCompletionResponse

logger = logging.getLogger(__name__)

# Cap how many relationship-description snippets we feed the classifier per
# orphan endpoint. 5 is enough to ground a type/description without blowing
# the prompt budget when an endpoint appears on many edges.
_MAX_SNIPPETS_PER_ORPHAN = 5
# Batch orphans into groups so a single classification call stays under the
# model's context window. Each block is short (name + ≤5 snippets), so a few
# dozen per batch is comfortable; we run batches in parallel via asyncio.
_ORPHAN_CLASSIFY_BATCH_SIZE = 25
# Type stamped on a residual orphan endpoint that the classifier could not
# assign a type to (v4_clean_inferred only). v4 minted ALL endpoints with a
# hardcoded "TERMINOLOGY"; here only the small residual the model failed to
# classify gets a generic, honest "UNKNOWN" (uppercased to match the parser's
# entity-type casing) so its edge is still retained at v4-level density.
ORPHAN_FALLBACK_TYPE = "UNKNOWN"


async def classify_orphan_endpoints(
    relationships: pd.DataFrame,
    known_titles: set[str],
    entity_types: list[str],
    model: "LLMCompletion",
    fallback_type: str | None = None,
) -> pd.DataFrame:
    """Promote orphan relationship endpoints to entities with inferred types.

    An "orphan" is an endpoint that appears as a source or target in
    ``relationships`` but is not in ``known_titles``. The classifier asks the
    LLM to assign a type (from ``entity_types``) and a short description to
    each orphan, grounded in the relationship-description snippets that
    reference it. Returned rows match the per-chunk entity schema
    (``title/type/description/source_id``) so they merge cleanly with the
    existing extracted entity frames.

    If ``fallback_type`` is set (v4_clean_inferred), any orphan the classifier
    does not return is still promoted with that type and a description built
    from its relationship snippets — so EVERY orphan endpoint is retained and
    no edge is dropped by the downstream orphan filter. When ``fallback_type``
    is None (v4_middle_path), only successfully-classified orphans are returned
    and the rest fall through to the orphan filter.
    """
    if relationships.empty:
        return empty_entities_df()

    sources = set(relationships["source"].astype(str))
    targets = set(relationships["target"].astype(str))
    orphans = sorted((sources | targets) - known_titles)
    if not orphans:
        return empty_entities_df()

    # Build (name → list of snippets) and (name → source_ids) maps once.
    # `_merge_relationships` renames `source_id` to `text_unit_ids` and turns it
    # into a list; honor both shapes so the helper works pre- and post-merge.
    sid_column = (
        "text_unit_ids" if "text_unit_ids" in relationships.columns else "source_id"
    )
    snippets_by_name: dict[str, list[str]] = {name: [] for name in orphans}
    source_ids_by_name: dict[str, list[str]] = {name: [] for name in orphans}
    for _, row in relationships.iterrows():
        for endpoint in (str(row["source"]), str(row["target"])):
            if endpoint not in snippets_by_name:
                continue
            descs = row["description"]
            if isinstance(descs, list):
                snippets_by_name[endpoint].extend(str(d) for d in descs if d)
            elif descs:
                snippets_by_name[endpoint].append(str(descs))
            sids = row[sid_column]
            if isinstance(sids, list):
                source_ids_by_name[endpoint].extend(str(s) for s in sids if s)
            elif sids:
                source_ids_by_name[endpoint].append(str(sids))

    batches = [
        orphans[i : i + _ORPHAN_CLASSIFY_BATCH_SIZE]
        for i in range(0, len(orphans), _ORPHAN_CLASSIFY_BATCH_SIZE)
    ]
    logger.info(
        "v4_middle_path: classifying %d orphan endpoint(s) in %d batch(es)",
        len(orphans),
        len(batches),
    )

    async def _classify_batch(batch: list[str]) -> pd.DataFrame:
        entity_list = "\n\n".join(
            format_orphan_block(name, snippets_by_name[name]) for name in batch
        )
        prompt = CLASSIFY_ORPHAN_ENDPOINTS_PROMPT.format(
            entity_types=",".join(entity_types),
            entity_list=entity_list,
        )
        messages = CompletionMessagesBuilder().add_user_message(prompt).build()
        try:
            response: LLMCompletionResponse = await model.completion_async(
                messages=messages,
            )  # type: ignore
        except Exception:  # pragma: no cover - defensive: skip this batch only
            logger.exception(
                "orphan-endpoint classification batch failed (size=%d); "
                "endpoints in this batch will fall through to the orphan filter",
                len(batch),
            )
            return empty_entities_df()

        entities_df, _ = parse_extraction_results(
            result=response.content,
            source_id="",
            tuple_delimiter=TUPLE_DELIMITER,
            record_delimiter=RECORD_DELIMITER,
            entity_types=entity_types,
        )
        return entities_df

    batch_results = await asyncio.gather(*(_classify_batch(b) for b in batches))

    classified: dict[str, tuple[str, str]] = {}
    for entities_df in batch_results:
        for _, row in entities_df.iterrows():
            name = str(row["title"])
            if name in snippets_by_name and name not in classified:
                classified[name] = (str(row["type"]), str(row["description"]))

    if fallback_type is not None:
        # v4_clean_inferred: mint every orphan the classifier missed so its
        # edge survives the filter, matching v4's density. These get a generic
        # type and a snippet-derived description rather than being dropped.
        residual = [name for name in orphans if name not in classified]
        for name in residual:
            classified[name] = (
                fallback_type,
                _fallback_orphan_description(snippets_by_name[name]),
            )
        logger.info(
            "v4_clean_inferred: %d/%d orphan(s) typed by classifier, "
            "%d promoted with fallback type %r (no edges dropped)",
            len(orphans) - len(residual),
            len(orphans),
            len(residual),
            fallback_type,
        )

    if not classified:
        return empty_entities_df()

    rows: list[dict[str, str]] = []
    for name, (etype, desc) in classified.items():
        # Tag the promoted entity with the source_ids of every chunk that
        # produced a relationship referencing it. _merge_entities groups on
        # (title, type) and aggregates source_id into a list/frequency count,
        # so multiple rows here yield the right document-wide frequency.
        rows.extend(
            {
                "title": name,
                "type": etype,
                "description": desc,
                "source_id": sid,
            }
            for sid in source_ids_by_name[name] or [""]
        )

    return pd.DataFrame(rows)


def _fallback_orphan_description(snippets: list[str]) -> str:
    """Build a description for a residual orphan from its relationship snippets.

    Used only by v4_clean_inferred for endpoints the classifier could not type.
    Joins the first couple of unique snippets so the promoted node carries the
    relationship context that referenced it instead of being description-less.
    """
    seen: list[str] = []
    for s in snippets:
        if s and s not in seen:
            seen.append(s)
        if len(seen) >= 2:
            break
    return "; ".join(seen) if seen else "(promoted relationship endpoint)"


def format_orphan_block(name: str, snippets: list[str]) -> str:
    """Render one orphan endpoint and its grounding snippets for the prompt."""
    seen: list[str] = []
    for s in snippets:
        if s not in seen:
            seen.append(s)
        if len(seen) >= _MAX_SNIPPETS_PER_ORPHAN:
            break
    bullets = "\n".join(f"  - {s}" for s in seen) if seen else "  - (no description)"
    return f"{name}\n{bullets}"
