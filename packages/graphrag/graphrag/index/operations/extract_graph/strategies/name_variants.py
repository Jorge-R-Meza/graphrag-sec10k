# Copyright (C) 2026 Microsoft Corporation.
# Licensed under the MIT License

"""Name-variant folding (toggle: ``extract_graph.merge_name_variants``).

The cross-chunk merge groups records on the exact title, so one company under
two spellings ("GLOBALFOUNDRIES" in one chunk, "Global Foundries" in another)
becomes two nodes, each with half the descriptions and half the edges. This
strategy renames every spelling variant to one representative on the raw
per-chunk records, BEFORE that merge. The merged entity then carries every
variant's descriptions and text units into summarization and claim extraction
exactly as if the model had used one spelling throughout.

Two titles are variants when they share a name key: the title upper-cased,
legal suffixes removed, and everything except letters, digits and a few
meaning-bearing symbols dropped. No model call and no similarity threshold is
involved, and neither entity type nor source document restricts a merge.
"""

import logging
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import pandas as pd

logger = logging.getLogger(__name__)

_SUFFIX_RE = re.compile(
    r"[,.]?\s*\b(INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY|LTD|LIMITED|LLC"
    r"|PLC|PTE|N\.?V)\.?$",
    re.IGNORECASE,
)
# Characters a name key keeps besides A-Z and 0-9: they change what a figure
# or product means ("$10" vs "10%", "APPLE TV+" vs "APPLE TV").
_KEY_KEEP = "$%+"
_DECIMAL_POINT_RE = re.compile(r"(?<=\d)\.(?=\d)")
# Keys shorter than this are left alone: too little text to call two names
# the same thing.
_MIN_KEY_LENGTH = 3
# Types that carry no information; a real type always wins over them when a
# merged name was typed more than one way.
PLACEHOLDER_TYPES = frozenset({"", "UNKNOWN"})


def strip_legal_suffixes(title: str) -> str:
    """Strip trailing legal forms, repeatedly.

    'SAMSUNG ELECTRONICS CO., LTD.' -> 'SAMSUNG ELECTRONICS'. A title that is
    nothing but a suffix is returned unchanged.
    """
    t = title.strip()
    while True:
        stripped = _SUFFIX_RE.sub("", t).strip().rstrip(",.").strip()
        if stripped == t or not stripped:
            return t
        t = stripped


def name_key(title: str) -> str:
    """Spelling-insensitive key for a title.

    Legal suffixes go first, then everything that is not a letter or digit:
    spacing ('GLOBAL FOUNDRIES' / 'GLOBALFOUNDRIES'), hyphenation, and stray
    punctuation the model leaves on a name ('/QUALCOMM', '`APPLE`'). Decimal
    points and the symbols in ``_KEY_KEEP`` stay, so '$1.5 BILLION' and
    '$15 BILLION' keep different keys.
    """
    base = _DECIMAL_POINT_RE.sub("\0", strip_legal_suffixes(str(title)).upper())
    kept = "".join(
        ch
        for ch in base
        if ch == "\0" or ch in _KEY_KEEP or ("A" <= ch <= "Z") or ch.isdigit()
    )
    return kept.replace("\0", ".")


def _opens_with_punctuation(title: str) -> bool:
    """Whether a title starts with a stray mark: '(X)', '`X`', '{X}', '/X', ': X'."""
    first = title.strip()[:1]
    return bool(first) and not (first.isalnum() or first == "$")


@dataclass
class FoldReport:
    """What one fold did, for logs and for experiments."""

    groups: dict[str, list[str]] = field(default_factory=dict)
    """Representative -> the other spellings folded into it."""
    self_loops_dropped: int = 0
    """Relationship records dropped because both ends folded to one name."""
    types_unified: dict[str, list[str]] = field(default_factory=dict)
    """Title -> the types it carried before one was chosen (2+ only)."""

    @property
    def variants_renamed(self) -> int:
        """Number of distinct spellings renamed to a representative."""
        return sum(len(v) for v in self.groups.values())


def build_representatives(
    entity_dfs: Iterable[pd.DataFrame],
    relationship_dfs: Iterable[pd.DataFrame],
    preferred: Iterable[str] | None = None,
) -> dict[str, str]:
    """Map every spelling that has a different representative to it.

    The representative of a group is a spelling the model actually produced:
    a preferred name if one is in the group (the canonical filer names), else
    a spelling that does not open with stray punctuation (so 'U.K. GDPR'
    beats '(U.K. GDPR)' however often each was used), then the spelling on
    the most records (entity records plus relationship endpoints), then the
    one with the fewest non-alphanumeric characters, then the shortest, then
    alphabetical.
    Titles that are already the representative are not in the returned map.
    """
    counts: Counter[str] = Counter()
    for df in entity_dfs:
        if df is not None and not df.empty:
            counts.update(df["title"].astype(str))
    for df in relationship_dfs:
        if df is not None and not df.empty:
            counts.update(df["source"].astype(str))
            counts.update(df["target"].astype(str))

    groups: dict[str, list[str]] = {}
    for title in counts:
        key = name_key(title)
        if len(key) >= _MIN_KEY_LENGTH:
            groups.setdefault(key, []).append(title)

    preferred_set = set(preferred or ())

    def rank(title: str) -> tuple:
        clutter = sum(not (ch.isalnum() or ch == " ") for ch in title)
        return (
            title not in preferred_set,
            _opens_with_punctuation(title),
            -counts[title],
            clutter,
            len(title),
            title,
        )

    mapping: dict[str, str] = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        representative = min(members, key=rank)
        for title in members:
            if title != representative:
                mapping[title] = representative
    return mapping


def rename_titles(
    df: pd.DataFrame, columns: Sequence[str], mapping: dict[str, str]
) -> pd.DataFrame:
    """Return ``df`` with ``columns`` renamed through ``mapping`` (a copy if changed)."""
    if not mapping or df is None or df.empty:
        return df
    out = df
    for column in columns:
        values = out[column].astype(str)
        mask = values.isin(mapping.keys())
        if mask.any():
            if out is df:
                out = df.copy()
            out.loc[mask, column] = values[mask].map(mapping)
    return out


def unify_types(entities: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Give every title a single type so it merges into one row.

    The cross-chunk merge groups on (title, type): a name typed two ways stays
    two rows, each summarized from only its own share of the descriptions.
    The chosen type is the one on the most records, with placeholder types
    ("UNKNOWN") losing to any real one; ties go to the type seen first.
    Returns the frame (a copy if changed) and title -> the types it had, for
    titles that carried more than one.
    """
    if entities.empty:
        return entities, {}
    titles = entities["title"].astype(str)
    types = entities["type"].astype(str)
    tally: dict[str, Counter[str]] = {}
    for title, type_ in zip(titles, types, strict=True):
        tally.setdefault(title, Counter())[type_] += 1

    chosen: dict[str, str] = {}
    mixed: dict[str, list[str]] = {}
    for title, counter in tally.items():
        if len(counter) < 2:
            continue
        mixed[title] = list(counter)
        real = [t for t in counter if t.upper() not in PLACEHOLDER_TYPES]
        pool = real or list(counter)
        # Counter keeps first-seen order, and max() returns the first maximum.
        chosen[title] = max(pool, key=lambda t: counter[t])
    if not chosen:
        return entities, {}
    out = entities.copy()
    mask = titles.isin(chosen.keys())
    out.loc[mask, "type"] = titles[mask].map(chosen)
    return out, mixed


def fold_name_variants(
    entity_dfs: list[pd.DataFrame],
    relationship_dfs: list[pd.DataFrame],
    preferred: Iterable[str] | None = None,
) -> tuple[list[pd.DataFrame], list[pd.DataFrame], FoldReport]:
    """Fold spelling variants on raw per-chunk records, ready for the merge.

    Returns renamed copies of the entity and relationship frames (inputs are
    left untouched, so a later call can re-pick representatives from the full
    record set) and a report. Entity frames come back as one frame with a
    single type per title. A relationship whose two ends fold to the same
    name is dropped: it only ever said that the two spellings are related.
    """
    mapping = build_representatives(entity_dfs, relationship_dfs, preferred)
    report = FoldReport()
    for variant, representative in sorted(mapping.items()):
        report.groups.setdefault(representative, []).append(variant)

    folded_entities = [
        rename_titles(df, ["title"], mapping)
        for df in entity_dfs
        if df is not None and not df.empty
    ]
    if folded_entities:
        combined, report.types_unified = unify_types(
            pd.concat(folded_entities, ignore_index=True)
        )
        folded_entities = [combined]

    folded_relationships: list[pd.DataFrame] = []
    for df in relationship_dfs:
        if df is None or df.empty:
            continue
        renamed = rename_titles(df, ["source", "target"], mapping)
        if renamed is not df:
            was_loop = df["source"].astype(str) == df["target"].astype(str)
            is_loop = renamed["source"].astype(str) == renamed["target"].astype(str)
            created = is_loop & ~was_loop
            if created.any():
                report.self_loops_dropped += int(created.sum())
                renamed = renamed[~created]
        if not renamed.empty:
            folded_relationships.append(renamed)

    if mapping:
        logger.info(
            "name variants: folded %d spelling(s) into %d name(s); %d title(s) "
            "had their type unified; %d self-referencing relationship record(s) "
            "dropped",
            report.variants_renamed,
            len(report.groups),
            len(report.types_unified),
            report.self_loops_dropped,
        )
    return folded_entities, folded_relationships, report
