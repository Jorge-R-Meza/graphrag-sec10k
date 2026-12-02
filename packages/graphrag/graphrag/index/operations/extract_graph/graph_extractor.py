# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Graph extraction helpers that return tabular data."""

import logging
import traceback
from typing import TYPE_CHECKING

import pandas as pd
from graphrag_llm.utils import (
    CompletionMessagesBuilder,
)

from graphrag.index.operations.extract_graph.parser import (
    COMPLETION_DELIMITER,
    RECORD_DELIMITER,
    TUPLE_DELIMITER,
    empty_entities_df,
    empty_relationships_df,
    parse_extraction_results,
)
from graphrag.index.operations.extract_graph.strategies.stateless_gleaning import (
    build_gleaning_addendum,
    found_so_far,
)
from graphrag.index.typing.error_handler import ErrorHandlerFn
from graphrag.prompts.index.extract_graph import (
    CONTINUE_PROMPT,
    LOOP_PROMPT,
)

if TYPE_CHECKING:
    from graphrag_llm.completion import LLMCompletion
    from graphrag_llm.types import LLMCompletionResponse

INPUT_TEXT_KEY = "input_text"
RECORD_DELIMITER_KEY = "record_delimiter"
COMPLETION_DELIMITER_KEY = "completion_delimiter"
ENTITY_TYPES_KEY = "entity_types"
ENTITY_LIST_KEY = "entity_list"

__all__ = [
    "COMPLETION_DELIMITER",
    "RECORD_DELIMITER",
    "TUPLE_DELIMITER",
    "GraphExtractor",
]

logger = logging.getLogger(__name__)


class GraphExtractor:
    """Unipartite graph extractor class definition."""

    _model: "LLMCompletion"
    _extraction_prompt: str
    _continue_prompt: str
    _max_gleanings: int
    _stateless_gleanings: bool
    _on_error: ErrorHandlerFn

    def __init__(
        self,
        model: "LLMCompletion",
        prompt: str,
        max_gleanings: int,
        on_error: ErrorHandlerFn | None = None,
        continue_prompt: str | None = None,
        stateless_gleanings: bool = False,
    ):
        """Init method definition."""
        self._model = model
        self._extraction_prompt = prompt
        self._continue_prompt = continue_prompt or CONTINUE_PROMPT
        self._max_gleanings = max_gleanings
        self._stateless_gleanings = stateless_gleanings
        self._on_error = on_error or (lambda _e, _s, _d: None)

    async def __call__(
        self,
        text: str,
        entity_types: list[str],
        source_id: str,
        entity_reference: str = "",
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Extract entities and relationships from the supplied text.

        ``entity_reference`` is an optional document-wide entity list injected
        into the prompt as ``{entity_list}`` for two-phase second-pass
        extraction. Prompts that don't reference that placeholder ignore it.
        """
        try:
            # Invoke the entity extraction
            result = await self._process_document(text, entity_types, entity_reference)
        except Exception as e:  # pragma: no cover - defensive logging
            logger.exception("error extracting graph")
            self._on_error(
                e,
                traceback.format_exc(),
                {
                    "source_id": source_id,
                    "text": text,
                },
            )
            return empty_entities_df(), empty_relationships_df()

        return self._process_result(
            result,
            source_id,
            TUPLE_DELIMITER,
            RECORD_DELIMITER,
            entity_types=entity_types,
        )

    async def _process_document(
        self, text: str, entity_types: list[str], entity_reference: str = ""
    ) -> str:
        base_prompt = self._extraction_prompt.format(**{
            INPUT_TEXT_KEY: text,
            ENTITY_TYPES_KEY: ",".join(entity_types),
            ENTITY_LIST_KEY: entity_reference,
        })

        if self._stateless_gleanings:
            return await self._process_document_stateless(base_prompt, entity_types)

        messages_builder = CompletionMessagesBuilder().add_user_message(base_prompt)

        response: LLMCompletionResponse = await self._model.completion_async(
            messages=messages_builder.build(),
        )  # type: ignore
        results = response.content
        messages_builder.add_assistant_message(results)

        # if gleanings are specified, enter a loop to extract more entities
        # there are two exit criteria: (a) we hit the configured max, (b) the model says there are no more entities
        if self._max_gleanings > 0:
            for i in range(self._max_gleanings):
                messages_builder.add_user_message(self._continue_prompt)
                response: LLMCompletionResponse = await self._model.completion_async(
                    messages=messages_builder.build(),
                )  # type: ignore
                response_text = response.content
                messages_builder.add_assistant_message(response_text)
                results += response_text

                # if this is the final glean, don't bother updating the continuation flag
                if i >= self._max_gleanings - 1:
                    break

                messages_builder.add_user_message(LOOP_PROMPT)
                response: LLMCompletionResponse = await self._model.completion_async(
                    messages=messages_builder.build(),
                )  # type: ignore
                if response.content != "Y":
                    break

        return results

    async def _process_document_stateless(
        self, base_prompt: str, entity_types: list[str]
    ) -> str:
        """Run gleanings as fresh, independent calls instead of chat turns.

        Each gleaning pass re-sends the ORIGINAL formatted prompt with an
        addendum stating that a previous pass missed items and listing
        everything found so far (entity names, and relationship endpoint
        pairs), so the model hunts only for the misses. Compared with the
        conversational continuation, every pass keeps the full instruction set
        and examples in context and spends no window on accumulated chat
        history. The found-so-far lists are sorted, so at temperature 0 an
        identical extraction state yields an identical prompt and the
        completion cache hits on resume. Passes stop early once one adds no
        new entity or relationship.
        """
        response: LLMCompletionResponse = await self._model.completion_async(
            messages=CompletionMessagesBuilder().add_user_message(base_prompt).build(),
        )  # type: ignore
        results = response.content

        for _ in range(self._max_gleanings):
            found_entities, found_pairs = found_so_far(results, entity_types)
            if not found_entities and not found_pairs:
                # Nothing parseable to anchor a "missed items" pass on — a
                # fresh pass would be a near-verbatim re-run of call 1.
                break
            addendum = build_gleaning_addendum(found_entities, found_pairs)
            response = await self._model.completion_async(
                messages=CompletionMessagesBuilder()
                .add_user_message(base_prompt + addendum)
                .build(),
            )  # type: ignore
            # An explicit record delimiter at the seam keeps the two responses
            # from gluing into one malformed record when the earlier one lacks
            # its completion marker.
            results += "\n" + RECORD_DELIMITER + "\n" + response.content
            new_entities, new_pairs = found_so_far(results, entity_types)
            if new_entities == found_entities and new_pairs == found_pairs:
                break  # converged: the pass surfaced nothing new

        return results

    def _process_result(
        self,
        result: str,
        source_id: str,
        tuple_delimiter: str,
        record_delimiter: str,
        entity_types: list[str] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Parse the result string into entity and relationship data frames.

        Thin delegate kept for callers and tests that address the parser
        through the extractor; the implementation is
        ``parser.parse_extraction_results``.
        """
        return parse_extraction_results(
            result=result,
            source_id=source_id,
            tuple_delimiter=tuple_delimiter,
            record_delimiter=record_delimiter,
            entity_types=entity_types,
        )
