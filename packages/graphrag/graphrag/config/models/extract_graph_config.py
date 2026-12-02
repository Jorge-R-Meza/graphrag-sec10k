# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Parameterization settings for the default configuration."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from graphrag.config.defaults import graphrag_config_defaults
from graphrag.prompts.index.extract_graph import (
    GRAPH_EXTRACTION_PROMPT,
    SECOND_PHASE_PROMPT,
)


@dataclass
class ExtractGraphPrompts:
    """Graph extraction prompt templates."""

    extraction_prompt: str
    relationship_prompt: str | None = None


class ExtractGraphConfig(BaseModel):
    """Configuration section for entity extraction."""

    completion_model_id: str = Field(
        description="The model ID to use for text embeddings.",
        default=graphrag_config_defaults.extract_graph.completion_model_id,
    )
    model_instance_name: str = Field(
        description="The model singleton instance name. This primarily affects the cache storage partitioning.",
        default=graphrag_config_defaults.extract_graph.model_instance_name,
    )
    prompt: str | None = Field(
        description="The entity extraction prompt to use.",
        default=graphrag_config_defaults.extract_graph.prompt,
    )
    entity_types: list[str] = Field(
        description="The entity extraction entity types to use.",
        default=graphrag_config_defaults.extract_graph.entity_types,
    )
    max_gleanings: int = Field(
        description="The maximum number of entity gleanings to use.",
        default=graphrag_config_defaults.extract_graph.max_gleanings,
    )
    two_phase: bool = Field(
        description=(
            "If true, extract entities from every chunk and merge them into a "
            "document-wide list first, then extract relationships per chunk with "
            "that full list in context. Improves cross-chunk relationship recall "
            "(e.g. relationships to glossary terms referenced before they are "
            "defined). Default false preserves single-pass behavior."
        ),
        default=graphrag_config_defaults.extract_graph.two_phase,
    )
    relationship_prompt: str | None = Field(
        description=(
            "The relationship extraction prompt to use for the second phase of "
            "two-phase extraction. Ignored unless two_phase is true; falls back "
            "to the built-in relationship prompt when unset."
        ),
        default=graphrag_config_defaults.extract_graph.relationship_prompt,
    )
    relationship_passes: int = Field(
        description=(
            "Number of second-phase relationship-extraction passes for two-phase "
            "extraction. After each pass, relationship endpoints not yet in the "
            "entity set are promoted to entities and fed back into the list, so a "
            "subsequent pass lets every chunk connect to newly-discovered nodes. "
            "1 = single pass; the loop stops early once a pass adds no new nodes."
        ),
        default=graphrag_config_defaults.extract_graph.relationship_passes,
    )
    inline_endpoint_classification: bool = Field(
        description=(
            "Classify new relationship endpoints inline, per chunk, during the "
            "second-phase passes (two-phase extraction only). Immediately after "
            "a chunk's relationship pass, endpoints not yet in the entity set "
            "are classified in a separate small call with the CHUNK TEXT in "
            "context, so their types and descriptions are passage-grounded like "
            "phase-1 entities. The minted entities feed the convergence check, "
            "enabling subsequent relationship passes. Costs up to one extra "
            "model call per chunk per pass, but keeps every prompt small — "
            "suited to models with tight context windows. Default false: "
            "endpoints are classified once, document-wide, after the passes, "
            "from relationship snippets only."
        ),
        default=graphrag_config_defaults.extract_graph.inline_endpoint_classification,
    )
    phase1_entities_only: bool = Field(
        description=(
            "Use an entities-only gleaning continuation for the phase-1 entity "
            "pass of two-phase extraction (two-phase only). Pair this with an "
            "entities-only extraction prompt: phase 1 discards relationship "
            "records, so the default continuation — which asks for entities AND "
            "relationships — wastes output-window budget on tuples that are "
            "thrown away and contradicts a prompt that forbids them. Default "
            "false preserves the combined-prompt behavior, where enumerating "
            "relationships may act as a recall aid for entities."
        ),
        default=graphrag_config_defaults.extract_graph.phase1_entities_only,
    )
    variant: Literal["v5", "v4_middle_path", "v4_clean_inferred"] = Field(
        description=(
            "How undeclared relationship endpoints are handled after the "
            "second-phase passes complete (two-phase extraction only). "
            "'v5' (default): drop edges whose endpoints were never declared as "
            "entities — clean graph, every node has a model-assigned type, may "
            "lose load-bearing cross-chunk edges. "
            "'v4_middle_path': promote classified endpoints to entities with "
            "types INFERRED by the model from the relationship snippets that "
            "reference them — recovers most of v4's connectivity without v4's "
            "hardcoded 'TERMINOLOGY' type; endpoints the classifier misses are "
            "still dropped. "
            "'v4_clean_inferred': like v4_middle_path but ALSO promotes the "
            "residual endpoints the classifier missed with a generic 'UNKNOWN' "
            "type, so no edge is dropped — reproduces v4's class-leading "
            "density with inferred (not hardcoded) types for everything the "
            "model could classify."
        ),
        default=graphrag_config_defaults.extract_graph.variant,  # type: ignore[arg-type]
    )
    pass_entity_list: bool = Field(
        description=(
            "If true (default), inject the document-wide entity list into the "
            "second-phase relationship prompt as salience context (two-phase "
            "extraction only). Set false to run the relationship passes WITHOUT "
            "the known-entity list — an ablation that isolates how much the list "
            "contributes (and, since each pass only adds value by growing the "
            "list it feeds forward, how much the multi-pass iteration "
            "contributes) versus the relationship prompt alone."
        ),
        default=graphrag_config_defaults.extract_graph.pass_entity_list,
    )
    entity_list_max: int | None = Field(
        description=(
            "Cap on the phase-2 salience list, in entity titles. When set, "
            "each chunk gets a per-chunk selection instead of the full "
            "document-wide list: every merged title that appears verbatim in "
            "the chunk, then the highest-frequency titles document-wide until "
            "the cap. On a large corpus the full list outgrows the model's "
            "context window (several thousand titles for a corpus of a few "
            "hundred chunks); the cap keeps the connective tissue (companies, "
            "products, recurring terms) while staying inside budget. None "
            "(default) keeps the full-list behavior."
        ),
        default=graphrag_config_defaults.extract_graph.entity_list_max,
    )
    merge_name_variants: bool = Field(
        description=(
            "Fold spelling variants of one name before the cross-chunk merge. "
            "Titles that are equal once case, spacing, punctuation and legal "
            "suffixes (Inc., Corp., Co., Ltd., ...) are ignored are renamed to "
            "one representative spelling on the per-chunk records, and each "
            "name gets a single type, so the merged entity is summarized once "
            "from every variant's descriptions. Applies regardless of entity "
            "type or source document. No model calls. False (default) keeps "
            "exact-title merging."
        ),
        default=graphrag_config_defaults.extract_graph.merge_name_variants,
    )
    stateless_gleanings: bool = Field(
        description=(
            "If true, run each gleaning pass as a FRESH model call instead of "
            "a chat continuation: the original extraction prompt is re-sent "
            "with an addendum stating that items were missed and listing "
            "everything found so far (entity names and relationship endpoint "
            "pairs), so the model hunts only for the misses. In two-phase "
            "extraction this applies to phase-1 entity gleanings and phase-2 "
            "relationship gleanings alike — a phase-2 gleaning call carries "
            "the known-entity list (already in the prompt) plus the "
            "relationships found by the previous pass. Gleaning stops early "
            "once a pass adds nothing new. Default false preserves the "
            "conversational CONTINUE/LOOP gleaning."
        ),
        default=graphrag_config_defaults.extract_graph.stateless_gleanings,
    )
    filer_alias_file: str | None = Field(
        description=(
            "Path to a JSON file mapping document titles to canonical filer "
            "entity names (e.g. {'SWKS_10k_2025.txt': 'SKYWORKS SOLUTIONS'}). "
            "When set, generic self-references extracted from a document's "
            "chunks ('THE COMPANY', 'THE REGISTRANT', ...) are "
            "deterministically renamed to that document's canonical filer "
            "name before the cross-chunk merge, preventing a multi-company "
            "corpus from welding every filer's self-reference into one node. "
            "Two-phase extraction only."
        ),
        default=graphrag_config_defaults.extract_graph.filer_alias_file,
    )

    def resolved_prompts(self) -> ExtractGraphPrompts:
        """Get the resolved graph extraction prompts."""
        return ExtractGraphPrompts(
            extraction_prompt=Path(self.prompt).read_text(encoding="utf-8")
            if self.prompt
            else GRAPH_EXTRACTION_PROMPT,
            relationship_prompt=(
                Path(self.relationship_prompt).read_text(encoding="utf-8")
                if self.relationship_prompt
                else SECOND_PHASE_PROMPT
            )
            if self.two_phase
            else None,
        )
