# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Filer self-reference renaming (toggle: ``extract_graph.filer_alias_file``).

Deterministically renames the generic self-references a filing chunk's model
output uses ("THE COMPANY", "THE REGISTRANT", ...) to the chunk's canonical
filer name, before the cross-chunk merge. Two-phase extraction only.
"""

import pandas as pd

SELF_REFERENCE_NAMES = frozenset({
    "THE COMPANY",
    "COMPANY",
    "THE REGISTRANT",
    "REGISTRANT",
    "OUR COMPANY",
    "THE CORPORATION",
    "THE FIRM",
    "WE",
    "US",
    "OUR",
})


def rename_self_references(
    df: pd.DataFrame,
    columns: list[str],
    self_reference_map: dict[str, str] | None,
    chunk_id: str,
) -> None:
    """Rename generic self-references to the chunk's canonical filer, in place.

    A filing chunk rarely names its own company — the model emits "THE
    COMPANY" and, merged across a multi-company corpus, every filer's node
    would weld together. The rename is deterministic and per-chunk, so it is
    safe for weak models and does not perturb the completion cache.
    """
    if not self_reference_map or df is None or df.empty:
        return
    canonical = self_reference_map.get(chunk_id)
    if not canonical:
        return
    for col in columns:
        mask = df[col].astype(str).str.strip().str.upper().isin(SELF_REFERENCE_NAMES)
        if mask.any():
            df.loc[mask, col] = canonical
