# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Stateless gleaning support (toggle: ``extract_graph.stateless_gleanings``).

Instead of continuing a chat conversation, each gleaning pass re-sends the
original extraction prompt plus an addendum listing everything found so far,
so the model hunts only for the misses. A relationship prompt that makes every
description open with a predicate label (``[CUSTOMER_OF] ...``) gets those
labels listed beside each pair, so a pair already found under one label can
still receive a record under another. The found-so-far lists are sorted, so
at temperature 0 an identical extraction state yields an identical prompt and
the completion cache hits on resume. The model-call loop itself lives in
``GraphExtractor._process_document_stateless``; this module holds the pure
parsing/formatting halves.
"""

import re

from graphrag.index.operations.extract_graph.parser import (
    RECORD_DELIMITER,
    TUPLE_DELIMITER,
    parse_extraction_results,
)
from graphrag.prompts.index.extract_graph import STATELESS_GLEANING_ADDENDUM

# A predicate label opening a relationship description. The parser strips the
# opening bracket from the field, so both `[CUSTOMER_OF] ...` and
# `CUSTOMER_OF] ...` must be read.
_PREDICATE_LABEL_RE = re.compile(r"^\s*\[?\s*([A-Z][A-Z0-9_]{1,39})\s*\]")

# (source, target) -> the predicate labels recorded for that pair (empty when
# the relationship prompt does not use labels).
FoundPairs = dict[tuple[str, str], frozenset[str]]


def predicate_label(description: str) -> str | None:
    """Return the predicate label a relationship description opens with."""
    match = _PREDICATE_LABEL_RE.match(description)
    return match.group(1) if match else None


def found_so_far(results: str, entity_types: list[str]) -> tuple[set[str], FoundPairs]:
    """Parse accumulated output into (entity titles, relationship pairs).

    Each pair maps to the predicate labels seen on its records, so two passes
    compare equal only when neither a pair nor a label was added.
    """
    entities_df, relationships_df = parse_extraction_results(
        result=results,
        source_id="",
        tuple_delimiter=TUPLE_DELIMITER,
        record_delimiter=RECORD_DELIMITER,
        entity_types=entity_types,
    )
    labels: dict[tuple[str, str], set[str]] = {}
    for source, target, description in zip(
        relationships_df["source"],
        relationships_df["target"],
        relationships_df["description"],
        strict=True,
    ):
        found = labels.setdefault((str(source), str(target)), set())
        label = predicate_label(str(description))
        if label:
            found.add(label)
    pairs = {pair: frozenset(found) for pair, found in labels.items()}
    return set(entities_df["title"].astype(str)), pairs


def format_found_so_far(entities: set[str], pairs: FoundPairs) -> str:
    """Render the found-so-far lists for the stateless-gleaning addendum.

    Bare entity names (no `[type]` annotation) for the same reason as
    `_format_entity_reference`: weak models copy trailing annotations into new
    records. Relationship pairs carry endpoints plus the predicate labels
    already recorded for them, one line per pair — descriptions would blow
    the prompt budget. With labels shown, the header tells the model a listed
    pair is still open for a relationship type it does not have yet; without
    them (a prompt that uses no labels) the list is endpoints only. Both
    lists, and the labels on each line, are sorted so the prompt is
    deterministic and cache-stable.
    """
    sections: list[str] = []
    if entities:
        sections.append(
            "Entities found so far:\n" + "\n".join(f"- {t}" for t in sorted(entities))
        )
    if pairs:
        labelled = any(pairs.values())
        header = (
            "Relationships found so far (source -> target [relationship types "
            "already recorded]). A pair listed here may still get a NEW record, "
            "but only for a relationship type that is not in its brackets:"
            if labelled
            else "Relationships found so far (source -> target):"
        )
        lines = [
            f"- {s} -> {t} [{', '.join(sorted(pairs[s, t]))}]"
            if pairs[s, t]
            else f"- {s} -> {t}"
            for s, t in sorted(pairs)
        ]
        sections.append(header + "\n" + "\n".join(lines))
    return "\n\n".join(sections)


def build_gleaning_addendum(entities: set[str], pairs: FoundPairs) -> str:
    """Build the fresh-call addendum from the found-so-far state."""
    return STATELESS_GLEANING_ADDENDUM.format(
        found_so_far=format_found_so_far(entities, pairs)
    )
