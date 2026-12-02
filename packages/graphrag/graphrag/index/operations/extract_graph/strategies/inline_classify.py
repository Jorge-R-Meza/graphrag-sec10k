# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Inline endpoint classification (toggle: ``extract_graph.inline_endpoint_classification``).

Runs immediately after a single chunk's relationship pass, with the chunk
text in context, so newly-minted endpoints get passage-grounded types and
descriptions like phase-1 entities. Costs up to one extra model call per
chunk per pass, but keeps every prompt small — suited to models with tight
context windows.
"""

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
from graphrag.index.operations.extract_graph.strategies.orphan_classify import (
    format_orphan_block,
)
from graphrag.prompts.index.extract_graph import CLASSIFY_CHUNK_ENDPOINTS_PROMPT

if TYPE_CHECKING:
    from graphrag_llm.completion import LLMCompletion
    from graphrag_llm.types import LLMCompletionResponse

logger = logging.getLogger(__name__)


async def classify_chunk_endpoints(
    text: str,
    relationships: pd.DataFrame,
    known_titles: frozenset[str] | set[str],
    entity_types: list[str],
    model: "LLMCompletion",
    source_id: str,
) -> pd.DataFrame:
    """Classify one chunk's new relationship endpoints with the chunk in context.

    Inline counterpart to ``_classify_orphan_endpoints``: where that helper runs
    once, document-wide, grounded only in edge snippets, this one runs
    immediately after a single chunk's relationship pass and shows the model
    the passage itself (plus the chunk's relationships for reference), so the
    minted entities get passage-grounded types and descriptions like phase-1
    entities. Only names this call asked about are accepted; endpoints the
    model misses fall through to the post-pass classifier as usual.
    """
    sources = set(relationships["source"].astype(str))
    targets = set(relationships["target"].astype(str))
    new_endpoints = sorted((sources | targets) - set(known_titles))
    if not new_endpoints:
        return empty_entities_df()

    snippets: dict[str, list[str]] = {name: [] for name in new_endpoints}
    for _, row in relationships.iterrows():
        line = f"{row['source']} -> {row['target']}: {row['description']}"
        for endpoint in (str(row["source"]), str(row["target"])):
            if endpoint in snippets:
                snippets[endpoint].append(line)

    endpoint_list = "\n\n".join(
        format_orphan_block(name, snippets[name]) for name in new_endpoints
    )
    prompt = CLASSIFY_CHUNK_ENDPOINTS_PROMPT.format(
        entity_types=",".join(entity_types),
        endpoint_list=endpoint_list,
        input_text=text,
    )
    messages = CompletionMessagesBuilder().add_user_message(prompt).build()
    try:
        response: LLMCompletionResponse = await model.completion_async(
            messages=messages,
        )  # type: ignore
    except Exception:  # pragma: no cover - defensive: skip this chunk only
        logger.exception(
            "inline endpoint classification failed for chunk %s "
            "(%d endpoint(s)); they fall through to the post-pass classifier",
            source_id,
            len(new_endpoints),
        )
        return empty_entities_df()

    entities_df, _ = parse_extraction_results(
        result=response.content,
        source_id=source_id,
        tuple_delimiter=TUPLE_DELIMITER,
        record_delimiter=RECORD_DELIMITER,
        entity_types=entity_types,
    )
    if entities_df.empty:
        return entities_df
    return entities_df[
        entities_df["title"].astype(str).isin(set(new_endpoints))
    ].reset_index(drop=True)
