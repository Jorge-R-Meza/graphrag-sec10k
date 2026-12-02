# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Parameterization settings for document-scoped community detection."""

from pydantic import BaseModel, Field

from graphrag.config.defaults import graphrag_config_defaults


class DocumentScopedCommunitiesConfig(BaseModel):
    """Configuration section for scoping communities to their source documents."""

    enabled: bool = Field(
        description=(
            "Whether to partition community detection by source document. "
            "Each entity is assigned to its dominant source document (by "
            "text-unit count) and Leiden clustering runs per document, so no "
            "community ever mixes entities from different documents. "
            "Cross-document relationships remain in the graph for local "
            "search; they are only excluded from community structure."
        ),
        default=graphrag_config_defaults.document_scoped_communities.enabled,
    )
    stamp_reports: bool = Field(
        description=(
            "When document scoping is enabled, prepend a 'SOURCE DOCUMENT' "
            "header to each community's report-generation context and carry "
            "a document_ids column onto communities and community reports, "
            "so reports identify which document they describe."
        ),
        default=graphrag_config_defaults.document_scoped_communities.stamp_reports,
    )
    exclude_documents: list[str] = Field(
        description=(
            "Regex patterns matched against document titles. Matching "
            "documents are excluded from community formation: their text "
            "units don't count toward entity document assignment, and "
            "entities grounded only in excluded documents join no community. "
            "The entities and relationships themselves remain in the graph."
        ),
        default=graphrag_config_defaults.document_scoped_communities.exclude_documents,
    )
    group_pattern: str | None = Field(
        description=(
            "Regex applied to each document title (via re.sub with "
            "group_replacement) to derive the clustering partition key. Lets "
            "several documents share one scope group, e.g. all of a "
            "company's filings: pattern '^([A-Z.-]+)_10k_' + replacement "
            "'\\1' groups JPM_10k_2022/2023/2024 under 'JPM', so communities "
            "may span a company's filings but never mix companies. Titles "
            "that don't match are left unchanged (per-document scoping). "
            "None (default) partitions per document."
        ),
        default=graphrag_config_defaults.document_scoped_communities.group_pattern,
    )
    group_replacement: str = Field(
        description=(
            "Replacement template for group_pattern (re.sub syntax; "
            "backreferences like '\\1' allowed). Default keeps the first "
            "capture group."
        ),
        default=graphrag_config_defaults.document_scoped_communities.group_replacement,
    )
