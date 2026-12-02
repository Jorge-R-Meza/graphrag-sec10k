# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""A module containing run_workflow method definition."""

import logging
import random
from typing import Any, Literal

from graphrag_chunking.chunker import Chunker
from graphrag_chunking.chunker_factory import create_chunker
from graphrag_chunking.transformers import add_metadata
from graphrag_input import TextDocument
from graphrag_llm.tokenizer import Tokenizer
from graphrag_storage.tables.table import Table

from graphrag.callbacks.workflow_callbacks import WorkflowCallbacks
from graphrag.config.models.graph_rag_config import GraphRagConfig
from graphrag.index.typing.context import PipelineRunContext
from graphrag.index.typing.workflow import WorkflowFunctionOutput
from graphrag.index.utils.hashing import gen_sha512_hash
from graphrag.logger.progress import progress_ticker
from graphrag.tokenizer.get_tokenizer import get_tokenizer

logger = logging.getLogger(__name__)


async def run_workflow(
    config: GraphRagConfig,
    context: PipelineRunContext,
) -> WorkflowFunctionOutput:
    """All the steps to transform base text_units."""
    logger.info("Workflow started: create_base_text_units")

    tokenizer = get_tokenizer(encoding_model=config.chunking.encoding_model)
    chunker = create_chunker(config.chunking, tokenizer.encode, tokenizer.decode)

    async with (
        context.output_table_provider.open("documents") as documents_table,
        context.output_table_provider.open("text_units") as text_units_table,
    ):
        total_rows = await documents_table.length()
        sample_rows = await create_base_text_units(
            documents_table,
            text_units_table,
            total_rows,
            context.callbacks,
            tokenizer=tokenizer,
            chunker=chunker,
            prepend_metadata=config.chunking.prepend_metadata,
            max_chunks_per_document=config.chunking.max_chunks_per_document,
            max_total_chunks=config.chunking.max_total_chunks,
            chunk_selection=config.chunking.chunk_selection,
            chunk_sample_seed=config.chunking.chunk_sample_seed,
        )

    logger.info("Workflow completed: create_base_text_units")
    return WorkflowFunctionOutput(result=sample_rows)


async def create_base_text_units(
    documents_table: Table,
    text_units_table: Table,
    total_rows: int,
    callbacks: WorkflowCallbacks,
    tokenizer: Tokenizer,
    chunker: Chunker,
    prepend_metadata: list[str] | None = None,
    max_chunks_per_document: int | None = None,
    max_total_chunks: int | None = None,
    chunk_selection: Literal["first", "random"] = "first",
    chunk_sample_seed: int = 42,
) -> list[dict[str, Any]]:
    """Transform documents into chunked text units via streaming read/write.

    Reads documents row-by-row from an async iterable and writes text units
    directly to the output table, avoiding loading all data into memory.

    With ``max_chunks_per_document`` and/or ``max_total_chunks`` set, only a
    subset of each document's chunks is written — the document prefix
    (``chunk_selection="first"``) or a seeded random sample kept in document
    order (``"random"``). The cut happens BEFORE hashing, so the kept chunks
    carry the same content-hash ids as in a full build. The total cap is
    consumed in document order.

    Args
    ----
        documents_table: Table
            Table instance for reading documents. Supports async iteration.
        text_units_table: Table
            Table instance for writing text units row by row.
        total_rows: int
            Total number of documents for progress reporting.
        callbacks: WorkflowCallbacks
            Callbacks for progress reporting.
        tokenizer: Tokenizer
            Tokenizer for measuring chunk token counts.
        chunker: Chunker
            Chunker instance for splitting document text.
        prepend_metadata: list[str] | None
            Optional list of metadata fields to prepend to
            each chunk.
        max_chunks_per_document: int | None
            Keep at most this many chunks per document.
        max_total_chunks: int | None
            Keep at most this many chunks overall.
        chunk_selection: "first" | "random"
            Which chunks to keep when a limit applies.
        chunk_sample_seed: int
            Seed for the random selection.
    """
    tick = progress_ticker(callbacks.progress, total_rows)
    limited = max_chunks_per_document is not None or max_total_chunks is not None
    rng = (
        random.Random(chunk_sample_seed)  # noqa: S311
        if limited and chunk_selection == "random"
        else None
    )
    total_written = 0
    total_seen = 0

    logger.info(
        "Starting chunking process for %d documents",
        total_rows,
    )

    doc_index = 0
    sample_rows: list[dict[str, Any]] = []
    sample_size = 5

    async for doc in documents_table:
        chunks = [
            c for c in chunk_document(doc, chunker, prepend_metadata) if c is not None
        ]
        total_seen += len(chunks)
        if limited:
            remaining = (
                None
                if max_total_chunks is None
                else max(0, max_total_chunks - total_written)
            )
            keep = select_chunk_indices(
                len(chunks), max_chunks_per_document, remaining, chunk_selection, rng
            )
            chunks = [chunks[i] for i in keep]
        for chunk_text in chunks:
            total_written += 1
            row = {
                "id": "",
                "document_id": doc["id"],
                "text": chunk_text,
                "n_tokens": len(tokenizer.encode(chunk_text)),
            }
            row["id"] = gen_sha512_hash(row, ["text"])
            await text_units_table.write(row)

            if len(sample_rows) < sample_size:
                sample_rows.append(row)

        doc_index += 1
        tick()
        logger.info(
            "chunker progress:  %d/%d",
            doc_index,
            total_rows,
        )

    if limited:
        logger.info(
            "chunk limits (%s selection): kept %d of %d chunks "
            "(max_chunks_per_document=%s, max_total_chunks=%s, seed=%s)",
            chunk_selection,
            total_written,
            total_seen,
            max_chunks_per_document,
            max_total_chunks,
            chunk_sample_seed if chunk_selection == "random" else "n/a",
        )
    return sample_rows


def select_chunk_indices(
    n_chunks: int,
    max_per_document: int | None,
    remaining_total: int | None,
    selection: Literal["first", "random"],
    rng: random.Random | None,
) -> list[int]:
    """Choose the indices of the chunks to keep for one document, in document order.

    ``k`` is the document's chunk count capped by the per-document limit and by
    what is left of the total budget. ``first`` keeps ``range(k)``; ``random``
    draws ``k`` indices without replacement from ``rng`` and sorts them, so the
    kept chunks still read in document order.
    """
    k = n_chunks
    if max_per_document is not None:
        k = min(k, max_per_document)
    if remaining_total is not None:
        k = min(k, remaining_total)
    k = max(0, k)
    if selection == "random":
        if rng is None:
            msg = "random chunk selection requires a seeded random.Random"
            raise ValueError(msg)
        return sorted(rng.sample(range(n_chunks), k))
    return list(range(k))


def chunk_document(
    doc: dict[str, Any],
    chunker: Chunker,
    prepend_metadata: list[str] | None = None,
) -> list[str]:
    """Chunk a single document row into text fragments.

    Args
    ----
        doc: dict[str, Any]
            A single document row as a dictionary.
        chunker: Chunker
            Chunker instance for splitting text.
        prepend_metadata: list[str] | None
            Optional metadata fields to prepend.

    Returns
    -------
        list[str]:
            List of chunk text strings.
    """
    transformer = None
    if prepend_metadata:
        document = TextDocument(
            id=doc["id"],
            title=doc.get("title", ""),
            text=doc["text"],
            creation_date=doc.get("creation_date", ""),
            raw_data=doc.get("raw_data"),
        )
        metadata = document.collect(prepend_metadata)
        transformer = add_metadata(metadata=metadata, line_delimiter=".\n")

    return [chunk.text for chunk in chunker.chunk(doc["text"], transform=transformer)]
