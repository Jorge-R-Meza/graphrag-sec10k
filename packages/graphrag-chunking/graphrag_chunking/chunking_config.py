# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Parameterization settings for the default configuration."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from graphrag_chunking.chunk_strategy_type import ChunkerType


class ChunkingConfig(BaseModel):
    """Configuration section for chunking."""

    model_config = ConfigDict(extra="allow")
    """Allow extra fields to support custom cache implementations."""

    type: str = Field(
        description="The chunking type to use.",
        default=ChunkerType.Tokens,
    )
    encoding_model: str | None = Field(
        description="The encoding model to use.",
        default=None,
    )
    size: int = Field(
        description="The chunk size to use.",
        default=1200,
    )
    overlap: int = Field(
        description="The chunk overlap to use.",
        default=100,
    )
    prepend_metadata: list[str] | None = Field(
        description="Metadata fields from the source document to prepend on each chunk.",
        default=None,
    )
    max_chunks_per_document: int | None = Field(
        description="Keep at most this many chunks of each document (omit for no limit). "
        "Chunk ids are content hashes, so the kept chunks match a full build's ids.",
        default=None,
    )
    max_total_chunks: int | None = Field(
        description="Keep at most this many chunks across the whole corpus, consumed in "
        "document order (omit for no limit).",
        default=None,
    )
    chunk_selection: Literal["first", "random"] = Field(
        description="When a limit is set, keep the FIRST chunks of each document "
        "(document prefix, roughly the first pages) or a RANDOM sample of them "
        "(kept in document order).",
        default="first",
    )
    chunk_sample_seed: int = Field(
        description="Seed for chunk_selection: random — the same seed draws the same "
        "chunks, so a sampled build is reproducible and its prompts cache-stable.",
        default=42,
    )
