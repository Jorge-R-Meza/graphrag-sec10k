# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Vocabulary-anchored parsing of graph-extraction LLM output.

The single public entry point is ``parse_extraction_results``, which turns a
raw completion into ``(entities, relationships)`` dataframes. Parsing is
defensive against the recurring failure modes of weak models: degenerate
tuple delimiters, missing record delimiters, template-placeholder mimicry,
merged or swapped fields, and pipe-quoted output. When the caller supplies
the entity-type vocabulary that was in the prompt, garbled type fields are
resolved against it (reverse parsing) — the intended type is almost always
present inside the field, surrounded by delimiter debris, so the record is
reconstructed by anchoring on the vocabulary instead of trusting delimiters.
"""

import re
from typing import Any

import pandas as pd

from graphrag.index.utils.string import clean_str

TUPLE_DELIMITER = "<|>"
RECORD_DELIMITER = "##"
COMPLETION_DELIMITER = "<|COMPLETE|>"

# Literal placeholders weak models copy verbatim from the prompt's format spec
# (`("entity"<|><entity_name><|><entity_type><|><entity_description>)`), either
# abbreviated (`NAME`) or in full (`ENTITY_NAME`). Normalized via
# `_norm_type_key` before comparison.
_TEMPLATE_PLACEHOLDERS = {
    "NAME",
    "TYPE",
    "DESCRIPTION",
    "ENTITY NAME",
    "ENTITY TYPE",
    "ENTITY DESCRIPTION",
    "SOURCE ENTITY",
    "TARGET ENTITY",
    "RELATIONSHIP DESCRIPTION",
    "RELATIONSHIP STRENGTH",
}

# The name placeholders are the reliable signature of template mimicry — a
# record is only treated as template-contaminated when one of these appears
# (or when several placeholders appear together).
_NAME_PLACEHOLDERS = {"NAME", "ENTITY NAME", "SOURCE ENTITY", "TARGET ENTITY"}

# A record opener appearing anywhere marks a record boundary, even when the
# model forgot the `##` record delimiter between records.
_RECORD_START_RE = re.compile(
    r'\(\s*"?(?:entity|relationship)"?\s*(?=<)', re.IGNORECASE
)

# Degenerate spellings of the `<|>` tuple delimiter observed from weak models:
# `<!>`, `<>`, `|>` (dropped `<`), and `<|` (dropped `>`). The `<|COMPLETE|>`
# marker is protected — it is handled at the response level.
_DEGENERATE_TUPLE_DELIMITERS = re.compile(
    r"<!>|<>|(?<!<)(?<!COMPLETE)\|>|<\|(?!>)(?!COMPLETE\|>)"
)


def _norm_type_key(value: str) -> str:
    """Normalize a type string for vocabulary lookup (case/underscores/junk)."""
    return re.sub(r"[^A-Z0-9]+", " ", value.upper()).strip()


def _build_type_vocab(entity_types: list[str] | None) -> dict[str, str]:
    """Map normalized lookup keys to canonical (cleaned, uppercased) types."""
    if not entity_types:
        return {}
    return {
        _norm_type_key(t): clean_str(t).upper() for t in entity_types if t and t.strip()
    }


def _resolve_entity_type(raw_type: str, vocab: dict[str, str]) -> tuple[str, str, bool]:
    """Resolve a possibly-garbled type field against the known type vocabulary.

    Returns ``(entity_type, salvaged_description, matched)``. The model rarely
    hallucinates types — garbled fields almost always contain the intended
    type plus delimiter debris — so anchor on the vocabulary:

    - exact match (modulo case/underscores/punctuation) -> canonical type
    - a junk-bearing field (`TECHNOLOGY|Technology driving change...`) whose
      head anchors a known type -> canonical type, with the tail salvaged as
      the description (the field is a type+description merge, not garbage)
    - junk-bearing but unanchorable -> ``UNKNOWN``
    - clean but unknown -> kept as-is (the vocabulary is not exhaustive)
    """
    cleaned = clean_str(raw_type)
    if not vocab:
        return cleaned.upper(), "", False
    key = _norm_type_key(cleaned)
    if key in vocab:
        return vocab[key], "", True
    has_junk = any(c in cleaned for c in "|<>") or len(cleaned) > 40
    if not has_junk:
        return cleaned.upper(), "", False
    for norm_key in sorted(vocab, key=len, reverse=True):
        pattern = r"[\s_\-]+".join(re.escape(w) for w in norm_key.split())
        match = re.match(
            rf"{pattern}\b[\s|<>:,.\-]*(.*)$", cleaned, re.IGNORECASE | re.DOTALL
        )
        if match:
            return vocab[norm_key], match.group(1).strip(), True
    return "UNKNOWN", "", False


def parse_extraction_results(
    result: str,
    source_id: str,
    tuple_delimiter: str = TUPLE_DELIMITER,
    record_delimiter: str = RECORD_DELIMITER,
    entity_types: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse an extraction result string into entity and relationship frames.

    ``entity_types`` is the type vocabulary given to the model in the
    prompt. When provided, garbled type fields are resolved against it
    (reverse parsing): the intended type is almost always present inside
    the field — surrounded by delimiter debris — so we anchor on the known
    vocabulary and reconstruct the record instead of trusting delimiters.
    """
    entities: list[dict[str, Any]] = []
    relationships: list[dict[str, Any]] = []

    vocab = _build_type_vocab(entity_types)

    # The completion marker is a record boundary, and a record opener
    # (`("entity"<|>`) glued mid-record means the model dropped the `##`
    # record delimiter — re-split on both so a malformed record corrupts
    # only itself, not its neighbors.
    text = result.replace(COMPLETION_DELIMITER, record_delimiter)
    text = _RECORD_START_RE.sub(lambda m: record_delimiter + m.group(0), text)

    records = [r.strip() for r in text.split(record_delimiter)]

    for raw_record in records:
        record = re.sub(r"^\(|\)$", "", raw_record.strip())
        if not record or record == COMPLETION_DELIMITER:
            continue

        # Weak models garble the `<|>` tuple delimiter in several ways —
        # `<|` (dropped `>`), `|>` (dropped `<`), `<>` (dropped `|`), and
        # `<!>` — which merge or shift the surrounding fields after split.
        # Rewrite every degenerate spelling back into the real delimiter.
        record = _DEGENERATE_TUPLE_DELIMITERS.sub(tuple_delimiter, record)

        fields = record.split(tuple_delimiter)
        # Some responses abandon `<|>` entirely for a pipe-quoted format
        # (`("entity"|"X"|"organization"|"desc")`). Splitting on `"|"`
        # (not bare `|`) keeps unquoted pipes inside field text intact.
        if len(fields) < 3 and '"|"' in record:
            fields = record.split('"|"')
        # Models also copy the literal placeholders from the prompt's
        # format spec (`("entity"<|>NAME<|>TYPE<|>DESCRIPTION)`) — either
        # as a whole record or as extra fields prepended to real values,
        # shifting every field one slot. Dropping placeholder fields
        # re-aligns the real ones. Only records bearing the template
        # signature (a name placeholder, or several placeholders) are
        # filtered, so a lone field that merely coincides with a
        # placeholder word is left alone.
        placeholder_keys = [
            _norm_type_key(_strip_placeholder_brackets(a)) for a in fields
        ]
        n_placeholders = sum(k in _TEMPLATE_PLACEHOLDERS for k in placeholder_keys)
        if n_placeholders >= 2 or any(
            k in _NAME_PLACEHOLDERS for k in placeholder_keys
        ):
            fields = [
                a
                for a, k in zip(fields, placeholder_keys, strict=True)
                if k not in _TEMPLATE_PLACEHOLDERS
            ]
        record_attributes = fields
        if not record_attributes:
            continue
        # Weaker models frequently drop the quotes and/or the wrapping
        # parentheses around the record type, emitting `entity<|>...` or
        # `relationship<|>...` instead of `("entity"<|>...)`. Normalize the
        # leading token (strip quotes, lowercase) so these still parse rather
        # than being silently discarded.
        record_type = record_attributes[0].strip().strip('"').strip("'").lower()

        if record_type == "entity" and len(record_attributes) >= 3:
            entity_name = clean_str(
                _strip_placeholder_brackets(record_attributes[1]).upper()
            )
            raw_type = _strip_placeholder_brackets(record_attributes[2])
            entity_description = (
                clean_str(_strip_placeholder_brackets(record_attributes[3]))
                if len(record_attributes) >= 4
                else ""
            )
            entity_type, salvaged_description, type_matched = _resolve_entity_type(
                raw_type, vocab
            )
            if salvaged_description and not entity_description:
                entity_description = clean_str(salvaged_description)
            # Swapped field order (`("entity"<|>FINANCIAL METRIC<|>NET
            # INCOME<|>...`): the name slot holds a known type and the type
            # slot doesn't — swap them back.
            if (
                vocab
                and not type_matched
                and entity_type
                and entity_type != "UNKNOWN"
                and _norm_type_key(entity_name) in vocab
            ):
                entity_name, entity_type = (
                    entity_type,
                    vocab[_norm_type_key(entity_name)],
                )
            # A residual `|` means the `<|>` delimiter was mis-split and two
            # fields merged into one — skip rather than mint a garbage node.
            if not entity_name or "|" in entity_name:
                continue
            entities.append({
                "title": entity_name,
                "type": entity_type,
                "description": entity_description,
                "source_id": source_id,
            })

        if record_type == "relationship" and len(record_attributes) >= 5:
            source = clean_str(
                _strip_placeholder_brackets(record_attributes[1]).upper()
            )
            target = clean_str(
                _strip_placeholder_brackets(record_attributes[2]).upper()
            )
            edge_description = clean_str(
                _strip_placeholder_brackets(record_attributes[3])
            )
            if not source or not target or "|" in source or "|" in target:
                continue
            try:
                weight = float(record_attributes[-1])
            except ValueError:
                weight = 1.0

            relationships.append({
                "source": source,
                "target": target,
                "description": edge_description,
                "source_id": source_id,
                "weight": weight,
            })

    entities_df = pd.DataFrame(entities) if entities else empty_entities_df()
    relationships_df = (
        pd.DataFrame(relationships) if relationships else empty_relationships_df()
    )

    return entities_df, relationships_df


def _strip_placeholder_brackets(value: str) -> str:
    # LLMs leak several kinds of formatting junk into parsed fields:
    #  - placeholder angle brackets from the prompt (`<GOVERNMENT_ENTITY`)
    #  - a trailing `[TYPE]` annotation copied from the injected entity list
    #    (`ACTUARIAL RECOMMENDATION [TERMINOLOGY]`)
    #  - stray tuple-delimiter remnants at the ends (`>NATURAL DISASTERS`, `]X`)
    # Strip all of these so an endpoint name matches its canonical entity rather
    # than fragmenting into a near-duplicate node.
    v = value.strip()
    v = re.sub(r"\s*\[[^\]]*\]\s*$", "", v)  # trailing [TYPE] annotation
    return v.strip(" <>[]|!\"'").strip()


def empty_entities_df() -> pd.DataFrame:
    """Return an empty frame with the per-chunk entity schema."""
    return pd.DataFrame(columns=["title", "type", "description", "source_id"])


def empty_relationships_df() -> pd.DataFrame:
    """Return an empty frame with the per-chunk relationship schema."""
    return pd.DataFrame(
        columns=["source", "target", "weight", "description", "source_id"]
    )
