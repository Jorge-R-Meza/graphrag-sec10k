# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Load alias mappings from a YAML file."""

import logging
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


def load_alias_mapping(path: str | Path) -> dict[str, str]:
    """Load an alias mapping YAML file into an ``alias_title -> canonical_title`` dict.

    The YAML file is a list of mapping entries, each with a ``canonical`` field
    (the canonical entity title) and an ``aliases`` field (a list of alias
    titles that should be merged into the canonical entity).

    Example::

        - canonical: "Broadcom Inc."
          aliases: ["Broadcom", "Avago Technologies", "AVGO"]
        - canonical: "Apple Inc."
          aliases: ["Apple", "AAPL"]
    """
    mapping_path = Path(path)
    if not mapping_path.is_file():
        msg = f"Alias mapping file not found: {mapping_path}"
        raise FileNotFoundError(msg)

    with mapping_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or []

    if not isinstance(raw, list):
        msg = (
            f"Alias mapping file {mapping_path} must contain a YAML list of "
            "entries with 'canonical' and 'aliases' fields."
        )
        raise ValueError(msg)  # noqa: TRY004

    return _flatten_entries(raw, mapping_path)


def _flatten_entries(raw: list[object], source: Path) -> dict[str, str]:
    """Validate raw entries and flatten into an alias -> canonical dict."""
    flat: dict[str, str] = {}
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            msg = (
                f"Alias mapping file {source}: entry {index} must be a mapping "
                "with 'canonical' and 'aliases' fields."
            )
            raise ValueError(msg)  # noqa: TRY004

        canonical = entry.get("canonical")
        aliases = entry.get("aliases", [])
        if not isinstance(canonical, str) or not canonical.strip():
            msg = (
                f"Alias mapping file {source}: entry {index} is missing a "
                "non-empty 'canonical' string."
            )
            raise ValueError(msg)
        if not isinstance(aliases, list):
            msg = (
                f"Alias mapping file {source}: entry {index} 'aliases' must "
                "be a list of strings."
            )
            raise ValueError(msg)  # noqa: TRY004

        for alias in aliases:
            if not isinstance(alias, str) or not alias.strip():
                msg = (
                    f"Alias mapping file {source}: entry {index} contains a "
                    "non-string or empty alias."
                )
                raise ValueError(msg)
            if alias in flat and flat[alias] != canonical:
                msg = (
                    f"Alias mapping file {source}: alias '{alias}' is mapped "
                    f"to both '{flat[alias]}' and '{canonical}'."
                )
                raise ValueError(msg)
            flat[alias] = canonical

    return flat
