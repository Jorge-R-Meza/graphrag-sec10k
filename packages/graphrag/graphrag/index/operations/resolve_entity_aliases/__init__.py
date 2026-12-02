# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Entity alias resolution: merge duplicate entities into a canonical node."""

from graphrag.index.operations.resolve_entity_aliases.alias_mapping import (
    load_alias_mapping,
)
from graphrag.index.operations.resolve_entity_aliases.resolve_entity_aliases import (
    resolve_entity_aliases,
)

__all__ = [
    "load_alias_mapping",
    "resolve_entity_aliases",
]
