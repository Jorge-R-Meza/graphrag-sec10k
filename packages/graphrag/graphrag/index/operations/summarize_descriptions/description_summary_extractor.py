# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""A module containing 'SummarizationResult' and 'SummarizeExtractor' models."""

import json
import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from graphrag.index.typing.error_handler import ErrorHandlerFn

if TYPE_CHECKING:
    from graphrag_llm.completion import LLMCompletion
    from graphrag_llm.types import LLMCompletionResponse

logger = logging.getLogger(__name__)

# these tokens are used in the prompt
ENTITY_NAME_KEY = "entity_name"
DESCRIPTION_LIST_KEY = "description_list"
MAX_LENGTH_KEY = "max_length"
FRAGMENT_LIST_KEY = "fragment_list"
RELATIONSHIP_LIST_KEY = "relationship_list"

CLAIM_LINE_PREFIX = "CLAIM |"
_FRAGMENT_REF = re.compile(r"F(\d+)")


@dataclass
class ScopedFragment:
    """A description fragment with its source-document provenance."""

    text: str
    document_label: str
    text_unit_ids: list[str] = field(default_factory=list)


@dataclass
class ScopedClaim:
    """A scoped factual claim emitted at the merge step."""

    scope: str
    statement: str
    text_unit_ids: list[str] = field(default_factory=list)
    source_text: str = ""


@dataclass
class SummarizationResult:
    """Unipartite graph extraction result class definition."""

    id: str | tuple[str, str]
    description: str
    claims: list[ScopedClaim] = field(default_factory=list)


class SummarizeExtractor:
    """Unipartite graph extractor class definition."""

    _model: "LLMCompletion"
    _summarization_prompt: str
    _on_error: ErrorHandlerFn
    _max_summary_length: int
    _max_input_tokens: int

    def __init__(
        self,
        model: "LLMCompletion",
        max_summary_length: int,
        max_input_tokens: int,
        summarization_prompt: str,
        on_error: ErrorHandlerFn | None = None,
    ):
        """Init method definition."""
        # TODO: streamline construction
        self._model = model
        self._tokenizer = model.tokenizer
        self._summarization_prompt = summarization_prompt
        self._on_error = on_error or (lambda _e, _s, _d: None)
        self._max_summary_length = max_summary_length
        self._max_input_tokens = max_input_tokens

    async def __call__(
        self,
        id: str | tuple[str, str],
        descriptions: list[str],
    ) -> SummarizationResult:
        """Call method definition."""
        result = ""
        if len(descriptions) == 0:
            result = ""
        elif len(descriptions) == 1:
            result = descriptions[0]
        else:
            result = await self._summarize_descriptions(id, descriptions)

        return SummarizationResult(
            id=id,
            description=result or "",
        )

    async def _summarize_descriptions(
        self, id: str | tuple[str, str], descriptions: list[str]
    ) -> str:
        """Summarize descriptions into a single description."""
        sorted_id = sorted(id) if isinstance(id, list) else id

        # Safety check, should always be a list
        if not isinstance(descriptions, list):
            descriptions = [descriptions]

        # Sort description lists
        if len(descriptions) > 1:
            descriptions = sorted(descriptions)

        # Iterate over descriptions, adding all until the max input tokens is reached
        usable_tokens = self._max_input_tokens - self._tokenizer.num_tokens(
            self._summarization_prompt
        )
        descriptions_collected = []
        result = ""

        for i, description in enumerate(descriptions):
            usable_tokens -= self._tokenizer.num_tokens(description)
            descriptions_collected.append(description)

            # If buffer is full, or all descriptions have been added, summarize
            if (usable_tokens < 0 and len(descriptions_collected) > 1) or (
                i == len(descriptions) - 1
            ):
                # Calculate result (final or partial)
                result = await self._summarize_descriptions_with_llm(
                    sorted_id, descriptions_collected
                )

                # If we go for another loop, reset values to new
                if i != len(descriptions) - 1:
                    descriptions_collected = [result]
                    usable_tokens = (
                        self._max_input_tokens
                        - self._tokenizer.num_tokens(self._summarization_prompt)
                        - self._tokenizer.num_tokens(result)
                    )

        return result

    async def _summarize_descriptions_with_llm(
        self, id: str | tuple[str, str] | list[str], descriptions: list[str]
    ):
        """Summarize descriptions using the LLM."""
        response: LLMCompletionResponse = await self._model.completion_async(
            messages=self._summarization_prompt.format(**{
                ENTITY_NAME_KEY: json.dumps(id, ensure_ascii=False),
                DESCRIPTION_LIST_KEY: json.dumps(
                    sorted(descriptions), ensure_ascii=False
                ),
                MAX_LENGTH_KEY: self._max_summary_length,
            }),
        )  # type: ignore
        # Calculate result
        return response.content

    async def summarize_scoped(
        self,
        id: str | tuple[str, str],
        fragments: list[ScopedFragment],
        relationship_context: str = "",
        emit_claims: bool = True,
    ) -> SummarizationResult:
        """Scope-aware summarization: doc-tagged fragments in, description + claims out.

        Single LLM call when the rendered prompt fits the input budget (the
        common case); otherwise fragments are batched WITHIN each document
        group (so partial summaries never blend scopes) and a final call
        composes the per-group partials.
        """
        if len(fragments) == 0:
            return SummarizationResult(id=id, description="")
        if len(fragments) == 1:
            return SummarizationResult(id=id, description=fragments[0].text)

        if self._scoped_prompt_fits(id, fragments, relationship_context):
            description, claims = await self._scoped_llm_call(
                id, fragments, relationship_context, emit_claims
            )
            return SummarizationResult(id=id, description=description, claims=claims)

        # Over budget: roll up each document group separately, then compose.
        all_claims: list[ScopedClaim] = []
        group_fragments: list[ScopedFragment] = []
        labels = sorted({f.document_label for f in fragments})
        for label in labels:
            group = [f for f in fragments if f.document_label == label]
            partial, group_claims = await self._summarize_group(
                id, label, group, emit_claims
            )
            all_claims.extend(group_claims)
            group_fragments.append(
                ScopedFragment(
                    text=partial,
                    document_label=label,
                    text_unit_ids=sorted({tu for f in group for tu in f.text_unit_ids}),
                )
            )

        if len(group_fragments) == 1:
            description = group_fragments[0].text
        else:
            description, compose_claims = await self._scoped_llm_call(
                id, group_fragments, relationship_context, emit_claims
            )
            all_claims.extend(compose_claims)

        seen: set[tuple[str, str]] = set()
        deduped: list[ScopedClaim] = []
        for claim in all_claims:
            key = (claim.scope, claim.statement)
            if key not in seen:
                seen.add(key)
                deduped.append(claim)
        return SummarizationResult(id=id, description=description, claims=deduped)

    async def _summarize_group(
        self,
        id: str | tuple[str, str],
        label: str,
        group: list[ScopedFragment],
        emit_claims: bool,
    ) -> tuple[str, list[ScopedClaim]]:
        """Roll a single document group up to one partial summary."""
        claims: list[ScopedClaim] = []
        remaining = list(group)
        carry: ScopedFragment | None = None
        partial = remaining[0].text
        while remaining:
            batch: list[ScopedFragment] = [carry] if carry is not None else []
            while remaining:
                candidate = [*batch, remaining[0]]
                if len(candidate) > 1 and not self._scoped_prompt_fits(
                    id, candidate, ""
                ):
                    break
                batch.append(remaining.pop(0))
            if len(batch) == 1:
                partial = batch[0].text
                break
            partial, batch_claims = await self._scoped_llm_call(
                id, batch, "", emit_claims
            )
            claims.extend(batch_claims)
            carry = ScopedFragment(
                text=partial,
                document_label=label,
                text_unit_ids=sorted({tu for f in batch for tu in f.text_unit_ids}),
            )
        return partial, claims

    def _scoped_prompt_fits(
        self,
        id: str | tuple[str, str],
        fragments: list[ScopedFragment],
        relationship_context: str,
    ) -> bool:
        """Check whether the fully rendered scoped prompt fits the input budget."""
        prompt = self._render_scoped_prompt(id, fragments, relationship_context)
        return self._tokenizer.num_tokens(prompt) <= self._max_input_tokens

    def _render_scoped_prompt(
        self,
        id: str | tuple[str, str],
        fragments: list[ScopedFragment],
        relationship_context: str,
    ) -> str:
        """Render the scoped prompt for the given fragments."""
        return self._summarization_prompt.format(**{
            ENTITY_NAME_KEY: json.dumps(id, ensure_ascii=False),
            FRAGMENT_LIST_KEY: render_fragments(fragments),
            RELATIONSHIP_LIST_KEY: relationship_context or "(none)",
            MAX_LENGTH_KEY: self._max_summary_length,
        })

    async def _scoped_llm_call(
        self,
        id: str | tuple[str, str],
        fragments: list[ScopedFragment],
        relationship_context: str,
        emit_claims: bool,
    ) -> tuple[str, list[ScopedClaim]]:
        """One scoped LLM call over the given fragments, parsed."""
        response: LLMCompletionResponse = await self._model.completion_async(
            messages=self._render_scoped_prompt(id, fragments, relationship_context),
        )  # type: ignore
        description, claims = parse_scoped_output(response.content or "", fragments)
        if not emit_claims:
            claims = []
        return description, claims


def render_fragments(fragments: list[ScopedFragment]) -> str:
    """Render fragments as 'F<n> [<label>] <text>' lines (1-based)."""
    return "\n".join(
        f"F{i} [{fragment.document_label}] {fragment.text}"
        for i, fragment in enumerate(fragments, start=1)
    )


def parse_scoped_output(
    content: str,
    fragments: list[ScopedFragment],
) -> tuple[str, list[ScopedClaim]]:
    """Split scoped-prompt output into (description, claims).

    Everything before the first CLAIM | line is the description. Malformed
    claim lines are dropped and counted. If no description text survives,
    the parsed claims are rendered back into a description so the entity
    never ends up blank; if nothing parses at all, the raw content is the
    description (today's behavior).
    """
    lines = content.splitlines()
    claim_start = next(
        (
            i
            for i, line in enumerate(lines)
            if line.strip().startswith(CLAIM_LINE_PREFIX)
        ),
        None,
    )
    if claim_start is None:
        return content.strip(), []

    description = "\n".join(lines[:claim_start]).strip()
    claims: list[ScopedClaim] = []
    malformed = 0
    for line in lines[claim_start:]:
        stripped = line.strip()
        if not stripped:
            continue
        if not stripped.startswith(CLAIM_LINE_PREFIX):
            malformed += 1
            continue
        parts = [part.strip() for part in stripped.split("|")]
        if len(parts) < 3 or not parts[1] or not parts[2]:
            malformed += 1
            continue
        scope, statement = parts[1], parts[2]
        text_unit_ids: list[str] = []
        source_parts: list[str] = []
        if len(parts) > 3:
            for ref in _FRAGMENT_REF.findall(parts[3]):
                index = int(ref) - 1
                if 0 <= index < len(fragments):
                    source_parts.append(fragments[index].text)
                    for tu in fragments[index].text_unit_ids:
                        if tu not in text_unit_ids:
                            text_unit_ids.append(tu)
        claims.append(
            ScopedClaim(
                scope=scope,
                statement=statement,
                text_unit_ids=text_unit_ids,
                source_text=" / ".join(source_parts)[:1000],
            )
        )
    if malformed:
        logger.info("scoped summarize: dropped %d malformed claim line(s)", malformed)
    if not description:
        if claims:
            description = " ".join(
                f"[{claim.scope}] {claim.statement}" for claim in claims
            )
        else:
            description = content.strip()
    return description, claims
