# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Scope-aware description summarization with merge-time claims.

Replaces the plain fragment-list summarization when scoped_facts is
enabled: fragments arrive tagged with their source document, the model
is instructed to keep the description a general scope-neutral portrait,
and hard scope-driven conflicts are emitted as `CLAIM | scope |
statement | F#` lines that map back to text units through the fragment
indices.
"""

import json
import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from graphrag_llm.completion import LLMCompletion
    from graphrag_llm.types import LLMCompletionResponse

logger = logging.getLogger(__name__)

UNKNOWN_DOCUMENT_LABEL = "UNKNOWN DOCUMENT"

# these tokens are used in the scoped prompt
ENTITY_NAME_KEY = "entity_name"
FRAGMENT_LIST_KEY = "fragment_list"
RELATIONSHIP_LIST_KEY = "relationship_list"
MAX_LENGTH_KEY = "max_length"

_CLAIM_LINE = re.compile(r"^\s*(?:[-*]\s*)?CLAIM\s*\|", re.IGNORECASE)
_FRAGMENT_REF = re.compile(r"F(\d+)")

# Named extraction control tokens (e.g. `<|COMPLETE|>`) that leak out of
# fragment descriptions. The bare tuple delimiter `<|>` carries no letter
# after `<|`, so it is deliberately left intact.
_CONTROL_TOKEN = re.compile(r"<\|[A-Za-z][^|>]*\|>")
# All-caps tokens are candidate acronyms; a run of 2+ Capitalized words is a
# candidate expansion whose initials are matched against them.
_ACRONYM = re.compile(r"\b[A-Z]{2,6}\b")
_TITLE_RUN = re.compile(r"[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)+")


def strip_control_tokens(text: str) -> str:
    """Remove named extraction control tokens (e.g. ``<|COMPLETE|>``).

    They leak from fragment descriptions into the summary, claim
    statements, and claim ``source_text``. The bare tuple delimiter
    ``<|>`` is preserved (it has no letter after ``<|``).
    """
    return _CONTROL_TOKEN.sub("", text)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def _label_match(scope_doc: str, label: str) -> bool:
    """Match a scope's leading token against a document label.

    Whitespace/case-insensitive with bidirectional containment, so the
    model abbreviating a long title (or echoing it verbatim) still lines up.
    """
    norm = _normalize(label)
    return bool(norm) and (scope_doc == norm or scope_doc in norm or norm in scope_doc)


def scope_matches_source(
    scope: str, supporting_labels: list[str], document_labels: set[str]
) -> bool:
    """Whether a claim's scope is consistent with its supporting source.

    A scope has two axes (prompt rules 4-5): a source **document** and/or a
    stated **condition** ("for sales through distributors...",
    "outside the United States..."). A condition-driven conflict can
    live inside one document, so a scope need not name a document at all.

    A claim is only a mis-scope when its leading token names a *real,
    different* document — one present in the corpus but not among the claim's
    supporting fragments (e.g. an AAPL fact emitted under a QCOM document's
    scope). When the leading token matches a supporting fragment's document,
    or matches no corpus document at all (a pure condition scope), the claim
    is kept. Missing provenance (an UNKNOWN DOCUMENT source) also passes.
    """
    if UNKNOWN_DOCUMENT_LABEL in supporting_labels:
        return True
    scope_doc = _normalize(scope.split("/")[0])
    if not scope_doc:
        return True
    if any(_label_match(scope_doc, label) for label in supporting_labels):
        return True
    names_other_document = any(
        _label_match(scope_doc, label)
        for label in document_labels
        if label != UNKNOWN_DOCUMENT_LABEL
    )
    return not names_other_document


def has_unsourced_acronym_expansion(
    statement: str, source_text: str, entity_name: str = ""
) -> bool:
    """Whether the statement asserts an acronym expansion absent from source.

    Weak models invent full forms for acronyms (e.g. RFFE ->
    "Radio Frequency Filter Element"). A run of Capitalized words whose
    initials spell an acronym present in the statement or entity name, yet
    which does not appear verbatim in the supporting source text, is a
    hallucinated expansion and the claim is rejected.
    """
    acronyms = set(_ACRONYM.findall(f"{statement} {entity_name}"))
    if not acronyms:
        return False
    source_norm = _normalize(source_text)
    for run in _TITLE_RUN.findall(statement):
        initials = "".join(word[0] for word in run.split())
        if initials.upper() in acronyms and _normalize(run) not in source_norm:
            return True
    return False


@dataclass
class ScopedFragment:
    """One deduplicated description fragment with its provenance."""

    text: str
    label: str
    text_unit_ids: list[str] = field(default_factory=list)


@dataclass
class ScopedClaim:
    """A scoped factual claim minted at the merge."""

    scope: str
    statement: str
    text_unit_ids: list[str]
    source_text: str


@dataclass
class ScopedSummarizationResult:
    """Scoped summarization result: description plus any claims."""

    id: str | tuple[str, str]
    description: str
    claims: list[ScopedClaim]
    fallback: bool = False
    """True when the model call failed or returned nothing and the description
    is the raw fragments joined together. Such a result must not be
    checkpointed: a resumed run should retry the call, not keep the stand-in."""


def sanitize_scope_label(title: str) -> str:
    """Make a document title safe for fragment tags and claim scopes.

    Claim lines are pipe-delimited, so a pipe inside a document title
    (e.g. "Annual Report | Apple Inc. | ...") would truncate the parsed scope
    and shift the statement. Newlines would break line-based rendering.
    """
    return re.sub(r"\s+", " ", str(title).replace("|", "/")).strip()


def build_fragments(
    descriptions: list[str],
    text_unit_ids: list[str],
    labels: dict[str, str],
) -> list[ScopedFragment]:
    """Pair aligned description/text-unit lists into labeled fragments.

    The extraction merge aggregates both columns from the same records,
    so descriptions[i] was written from text_unit_ids[i]. Identical
    (text, label) pairs are deduplicated with their text units merged;
    order is (label, first occurrence) for deterministic rendering.
    """
    if len(descriptions) != len(text_unit_ids):
        logger.warning(
            "scoped summarize: description/text_unit alignment mismatch "
            "(%d vs %d); pairing up to the shorter list",
            len(descriptions),
            len(text_unit_ids),
        )
    by_key: dict[tuple[str, str], ScopedFragment] = {}
    order: list[tuple[str, str]] = []
    for text, text_unit in zip(descriptions, text_unit_ids, strict=False):
        label = labels.get(text_unit, UNKNOWN_DOCUMENT_LABEL)
        clean = strip_control_tokens(str(text))
        key = (clean, label)
        fragment = by_key.get(key)
        if fragment is None:
            fragment = ScopedFragment(text=clean, label=label)
            by_key[key] = fragment
            order.append(key)
        if text_unit not in fragment.text_unit_ids:
            fragment.text_unit_ids.append(text_unit)
    first_occurrence = {key: i for i, key in enumerate(order)}
    ordered = sorted(order, key=lambda key: (key[1], first_occurrence[key]))
    return [by_key[key] for key in ordered]


def _supporting_fragments(
    fragments: list[ScopedFragment], refs: list[int]
) -> list[ScopedFragment]:
    """Resolve a claim's 1-based fragment refs, falling back to all."""
    return [fragments[ref - 1] for ref in refs if 1 <= ref <= len(fragments)] or list(
        fragments
    )


def render_fragment_list(fragments: list[ScopedFragment]) -> str:
    """Render fragments as numbered, document-tagged lines."""
    return "\n".join(
        f"F{i + 1} [{fragment.label}] {fragment.text}"
        for i, fragment in enumerate(fragments)
    )


def parse_scoped_output(
    output: str,
    first_field_optional: bool = False,
) -> tuple[str, list[tuple[str, str, list[int]]], int]:
    """Split model output into description and raw claim tuples.

    Everything before the first CLAIM line is the description. Each
    valid claim line yields (first_field, statement, fragment_indices) —
    the first field is the scope (legacy) or the condition (derived
    mode). Malformed claim lines and stray trailing content are counted,
    not fatal. An empty description means the output didn't follow the
    contract — the caller falls back to the raw output with no claims.

    In derived mode the first field (condition) may legitimately be empty
    (``CLAIM |  | statement | F#``); set ``first_field_optional`` so those
    lines are not counted malformed.
    """
    output = strip_control_tokens(output)
    description_lines: list[str] = []
    raw_claims: list[tuple[str, str, list[int]]] = []
    malformed = 0
    in_claims = False
    for line in output.splitlines():
        if _CLAIM_LINE.match(line):
            in_claims = True
            parts = [part.strip() for part in line.split("|")]
            if len(parts) >= 3 and parts[2] and (first_field_optional or parts[1]):
                # the statement itself may contain pipes (formulas, echoed
                # titles) — treat the last part as refs only when it looks
                # like refs, and rejoin everything in between
                last = parts[-1]
                has_refs = len(parts) >= 4 and bool(_FRAGMENT_REF.search(last))
                refs = [int(m) for m in _FRAGMENT_REF.findall(last)] if has_refs else []
                statement_parts = parts[2:-1] if has_refs else parts[2:]
                statement = " | ".join(p for p in statement_parts if p).strip()
                if statement:
                    raw_claims.append((parts[1], statement, refs))
                else:
                    malformed += 1
            else:
                malformed += 1
        elif in_claims:
            if line.strip():
                malformed += 1
        else:
            description_lines.append(line)
    description = "\n".join(description_lines).strip()
    if not description:
        return output.strip(), [], malformed + len(raw_claims)
    return description, raw_claims, malformed


class ScopedSummarizeExtractor:
    """Scope-aware sibling of SummarizeExtractor.

    Single-fragment records pass through verbatim (no call). When the
    doc-tagged fragment list fits the token budget, one claims-capable
    call handles the whole record; otherwise fragments are reduced
    within each document group first (never across groups, so scope is
    never blended by batching) and a final claims-capable call composes
    the per-group partials.
    """

    def __init__(
        self,
        model: "LLMCompletion",
        summarization_prompt: str,
        max_summary_length: int,
        max_input_tokens: int,
        emit_claims: bool = False,
        document_labels: set[str] | None = None,
        derive_scope: bool = False,
    ):
        """Init method definition."""
        self._model = model
        self._tokenizer = model.tokenizer
        self._prompt = summarization_prompt
        self._max_summary_length = max_summary_length
        self._max_input_tokens = max_input_tokens
        self._emit_claims = emit_claims
        # the corpus document-label universe, used to tell a mis-scoped claim
        # (names a real other document) from a legitimate condition scope
        self._document_labels = document_labels or set()
        # derived-scope mode: the model's first claim field is a condition, not
        # a scope; the document half of the scope is assigned from the cited
        # fragments' labels (see _build_claims_derived)
        self._derive_scope = derive_scope

    async def __call__(
        self,
        id: str | tuple[str, str],
        fragments: list[ScopedFragment],
        context_lines: list[str] | None = None,
    ) -> ScopedSummarizationResult:
        """Summarize one entity's (or edge's) fragments."""
        if not fragments:
            return ScopedSummarizationResult(id=id, description="", claims=[])
        if len(fragments) == 1:
            return ScopedSummarizationResult(
                id=id, description=fragments[0].text, claims=[]
            )

        context_block = "\n".join(context_lines) if context_lines else "(none)"
        budget = (
            self._max_input_tokens
            - self._tokenizer.num_tokens(self._prompt)
            - self._tokenizer.num_tokens(context_block)
        )

        if self._fragment_tokens(fragments) <= budget:
            return await self._summarize_call(
                id, fragments, context_block, collect_claims=True
            )

        # over budget: reduce each document group to one partial fragment,
        # then compose. Batching never crosses a group boundary.
        groups: dict[str, list[ScopedFragment]] = {}
        for fragment in fragments:
            groups.setdefault(fragment.label, []).append(fragment)
        reduced = [
            await self._reduce_group(id, label, groups[label], budget)
            for label in sorted(groups)
        ]
        return await self._summarize_call(
            id, reduced, context_block, collect_claims=True
        )

    def _fragment_tokens(self, fragments: list[ScopedFragment]) -> int:
        return self._tokenizer.num_tokens(render_fragment_list(fragments))

    async def _reduce_group(
        self,
        id: str | tuple[str, str],
        label: str,
        fragments: list[ScopedFragment],
        budget: int,
    ) -> ScopedFragment:
        """Roll a single document group up into one partial fragment."""
        all_text_units = sorted({
            text_unit for fragment in fragments for text_unit in fragment.text_unit_ids
        })
        collected: list[ScopedFragment] = []
        result_text = fragments[0].text
        for i, fragment in enumerate(fragments):
            collected.append(fragment)
            over = self._fragment_tokens(collected) > budget and len(collected) > 1
            if over or i == len(fragments) - 1:
                if len(collected) == 1:
                    result_text = collected[0].text
                else:
                    partial = await self._summarize_call(
                        id, collected, "(none)", collect_claims=False
                    )
                    result_text = partial.description
                if i != len(fragments) - 1:
                    collected = [
                        ScopedFragment(
                            text=result_text,
                            label=label,
                            text_unit_ids=list(all_text_units),
                        )
                    ]
        return ScopedFragment(
            text=result_text, label=label, text_unit_ids=list(all_text_units)
        )

    async def _summarize_call(
        self,
        id: str | tuple[str, str],
        fragments: list[ScopedFragment],
        context_block: str,
        collect_claims: bool,
    ) -> ScopedSummarizationResult:
        """One LLM call; parse failure or an error degrades gracefully."""
        output = ""
        try:
            response: LLMCompletionResponse = await self._model.completion_async(
                messages=self._prompt.format(**{
                    ENTITY_NAME_KEY: json.dumps(id, ensure_ascii=False),
                    FRAGMENT_LIST_KEY: render_fragment_list(fragments),
                    RELATIONSHIP_LIST_KEY: context_block,
                    MAX_LENGTH_KEY: self._max_summary_length,
                })
            )  # type: ignore
            output = response.content or ""
        except Exception:
            logger.exception(
                "scoped summarize call failed for %s; using attributed fallback", id
            )
        if not output.strip():
            fallback = " ".join(
                f"[{fragment.label}] {fragment.text}" for fragment in fragments
            )
            return ScopedSummarizationResult(
                id=id, description=fallback, claims=[], fallback=True
            )

        description, raw_claims, malformed = parse_scoped_output(
            output, first_field_optional=self._derive_scope
        )
        if malformed:
            logger.debug(
                "scoped summarize: %d malformed/stray claim line(s) for %s",
                malformed,
                id,
            )
        claims: list[ScopedClaim] = []
        if collect_claims and self._emit_claims:
            entity_name = id if isinstance(id, str) else " ".join(id)
            claims, rejected = (
                self._build_claims_derived(raw_claims, fragments, entity_name)
                if self._derive_scope
                else self._build_claims_scoped(raw_claims, fragments, entity_name)
            )
            if rejected:
                logger.debug(
                    "scoped summarize: rejected %d invalid claim(s) for %s "
                    "(scope/source mismatch or unsourced acronym expansion)",
                    rejected,
                    id,
                )
        elif raw_claims:
            logger.debug(
                "scoped summarize: dropped %d claim(s) for %s (claims not "
                "collected for this call)",
                len(raw_claims),
                id,
            )
        return ScopedSummarizationResult(id=id, description=description, claims=claims)

    def _build_claims_scoped(
        self,
        raw_claims: list[tuple[str, str, list[int]]],
        fragments: list[ScopedFragment],
        entity_name: str,
    ) -> tuple[list[ScopedClaim], int]:
        """Legacy mode: the model authored the scope; validate it.

        Drops a claim whose scope names a different real document than its
        sources (mis-attribution) or that invents an unsourced acronym
        expansion. Returns (claims, rejected_count).
        """
        claims: list[ScopedClaim] = []
        rejected = 0
        for scope, statement, refs in raw_claims:
            supporting = _supporting_fragments(fragments, refs)
            source_text = "\n".join(f.text for f in supporting)
            labels = [f.label for f in supporting]
            if not scope_matches_source(scope, labels, self._document_labels):
                rejected += 1
                continue
            if has_unsourced_acronym_expansion(statement, source_text, entity_name):
                rejected += 1
                continue
            text_units = sorted({
                text_unit
                for fragment in supporting
                for text_unit in fragment.text_unit_ids
            })
            claims.append(
                ScopedClaim(
                    scope=scope,
                    statement=statement,
                    text_unit_ids=text_units,
                    source_text=source_text,
                )
            )
        return claims, rejected

    def _build_claims_derived(
        self,
        raw_claims: list[tuple[str, str, list[int]]],
        fragments: list[ScopedFragment],
        entity_name: str,
    ) -> tuple[list[ScopedClaim], int]:
        """Assign each claim's document scope from its cited fragments.

        Derived mode: the model supplied only a condition, so the document
        is never guessed and there is no scope-mismatch drop. A claim citing
        fragments from several documents is split into one claim per document
        (no fact dropped, no document invented); the scope is ``<document>``
        or ``<document> / <condition>``. The unsourced-acronym-expansion
        guard still applies. Returns (claims, rejected_count).
        """
        claims: list[ScopedClaim] = []
        rejected = 0
        for condition, statement, refs in raw_claims:
            supporting = _supporting_fragments(fragments, refs)
            source_text = "\n".join(f.text for f in supporting)
            if has_unsourced_acronym_expansion(statement, source_text, entity_name):
                rejected += 1
                continue
            condition = condition.strip()
            by_document: dict[str, list[ScopedFragment]] = {}
            for fragment in supporting:
                by_document.setdefault(fragment.label, []).append(fragment)
            for document in sorted(by_document):
                doc_fragments = by_document[document]
                scope = f"{document} / {condition}" if condition else document
                text_units = sorted({
                    text_unit
                    for fragment in doc_fragments
                    for text_unit in fragment.text_unit_ids
                })
                claims.append(
                    ScopedClaim(
                        scope=scope,
                        statement=statement,
                        text_unit_ids=text_units,
                        source_text="\n".join(f.text for f in doc_fragments),
                    )
                )
        return claims, rejected
