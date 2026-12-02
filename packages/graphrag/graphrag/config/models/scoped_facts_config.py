# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Parameterization settings for scope-aware fact handling at the entity merge."""

from pydantic import BaseModel, Field

from graphrag.config.defaults import graphrag_config_defaults


class ScopedFactsConfig(BaseModel):
    """Configuration section for scoped facts (document provenance + merge-time claims)."""

    enabled: bool = Field(
        description=(
            "Whether to derive per-record document provenance at the "
            "extraction merge and persist a document_ids column on entities "
            "and relationships. Also enables the scope-aware merge "
            "summarization when implemented."
        ),
        default=graphrag_config_defaults.scoped_facts.enabled,
    )
    emit_claims: bool = Field(
        description=(
            "When scoped facts are enabled, allow the merge summarization "
            "call to emit scoped claims for hard factual conflicts (takes "
            "effect with the scope-aware merge, phase B)."
        ),
        default=graphrag_config_defaults.scoped_facts.emit_claims,
    )
    derive_scope: bool = Field(
        description=(
            "When emitting scoped claims, use the derived-scope contract: the "
            "model supplies only the within-document condition and cites "
            "fragments, and the document half of each claim's scope is "
            "assigned deterministically from those fragments' source "
            "documents. Removes document-labeling (and its mis-attribution) "
            "from the model. No effect unless emit_claims is set."
        ),
        default=graphrag_config_defaults.scoped_facts.derive_scope,
    )
    context_relationships: int = Field(
        description=(
            "Number of strongest relationships (by weight) fed as context "
            "into each entity's merge summarization call (takes effect with "
            "the scope-aware merge, phase B)."
        ),
        default=graphrag_config_defaults.scoped_facts.context_relationships,
    )
    label_pattern: str | None = Field(
        description=(
            "Regex applied to each document title (via re.sub with "
            "label_replacement) to derive the scope label used in fragment "
            "tags and claim scopes, e.g. pattern "
            "'^([A-Z.-]+)_10k_(\\d{4}).*$' + replacement '\\1 FY\\2' turns "
            "'JPM_10k_2023.pdf' into 'JPM FY2023'. Titles that don't match "
            "are left unchanged. None (default) uses the raw title."
        ),
        default=graphrag_config_defaults.scoped_facts.label_pattern,
    )
    label_replacement: str = Field(
        description=(
            "Replacement template for label_pattern (re.sub syntax; "
            "backreferences like '\\1' allowed). Default keeps the first "
            "capture group."
        ),
        default=graphrag_config_defaults.scoped_facts.label_replacement,
    )
