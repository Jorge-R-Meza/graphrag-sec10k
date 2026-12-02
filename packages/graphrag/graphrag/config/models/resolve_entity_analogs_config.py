# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Parameterization settings for learned cross-document entity resolution."""

from pydantic import BaseModel, Field

from graphrag.config.defaults import graphrag_config_defaults

_d = graphrag_config_defaults.resolve_entity_analogs


class ResolveEntityAnalogsConfig(BaseModel):
    """Configuration for learned cross-document entity resolution (Phase C)."""

    enabled: bool = Field(
        description=(
            "Whether to run learned entity resolution: generate candidate "
            "analog pairs (deterministic + embedding blocking), adjudicate "
            "them with the LLM, and merge confirmed clusters through the "
            "scope-aware summarizer (a merged node is an identity hub with "
            "scoped claims, not a blended description)."
        ),
        default=_d.enabled,
    )
    auto_merge_exact: bool = Field(
        description=(
            "Auto-merge Tier-0 deterministic matches (normalized-title equal, "
            "or acronym whose sourced expansion matches) without adjudication."
        ),
        default=_d.auto_merge_exact,
    )
    similarity_threshold: float = Field(
        description=(
            "Cosine-similarity cutoff on entity-description embeddings for "
            "blocking candidate pairs into adjudication."
        ),
        default=_d.similarity_threshold,
    )
    top_k_candidates: int = Field(
        description="Nearest neighbours considered per entity during blocking.",
        default=_d.top_k_candidates,
    )
    cross_document_only: bool = Field(
        description=(
            "Only adjudicate pairs whose entities' dominant documents differ "
            "(the cross-document analog case; avoids same-doc dedup risk)."
        ),
        default=_d.cross_document_only,
    )
    same_type_only: bool = Field(
        description="Never propose a merge between entities of different type.",
        default=_d.same_type_only,
    )
    max_adjudication_pairs: int = Field(
        description=(
            "Hard cap on adjudicated pairs (LLM budget). Excess is dropped "
            "lowest-similarity-first and logged."
        ),
        default=_d.max_adjudication_pairs,
    )
    max_cluster_size: int = Field(
        description=(
            "Maximum entities merged into one canonical node; larger "
            "transitive clusters are split to avoid over-merging."
        ),
        default=_d.max_cluster_size,
    )
