# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Parameterization settings for entity alias resolution."""

from pydantic import BaseModel, Field

from graphrag.config.defaults import graphrag_config_defaults


class ResolveEntityAliasesConfig(BaseModel):
    """Configuration section for merging duplicate entities into canonical nodes."""

    enabled: bool = Field(
        description=(
            "Whether to run the alias-resolution workflow. When disabled the "
            "workflow noops even if it is included in the pipeline."
        ),
        default=graphrag_config_defaults.resolve_entity_aliases.enabled,
    )
    mapping_file: str | None = Field(
        description=(
            "Path to a YAML file mapping alias entity titles to canonical "
            "titles. Each entry has a 'canonical' string and an 'aliases' list."
        ),
        default=graphrag_config_defaults.resolve_entity_aliases.mapping_file,
    )
