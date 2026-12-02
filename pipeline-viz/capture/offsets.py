"""Deterministic re-chunk -> exact char offsets per chunk (no LLM).

Replays split_text_on_tokens (graphrag-chunking/token_chunker.py:44) over each
document and maps every token window [start_idx, cur_idx) to character
positions by decoding token prefixes. The stock create_chunk_results offsets
are cumulative and WRONG under token overlap; these are exact.

Self-validating: each re-derived chunk is matched to text_units.parquet by the
chunk id (sha512 of chunk text — create_base_text_units.py:110). Mismatches
(e.g. prepend_metadata builds, changed chunk config) are reported, not hidden.
"""

from __future__ import annotations

from hashlib import sha512
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from pathlib import Path


def _chunk_id(text: str) -> str:
    return sha512(text.encode("utf-8"), usedforsecurity=False).hexdigest()


def derive_offsets(config, index_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Returns (chunks_df, stats). chunks_df: chunk_id, document_id, n_tokens,
    char_start, char_end, matched."""
    import tiktoken

    docs = pd.read_parquet(index_dir / "documents.parquet")
    tus = pd.read_parquet(index_dir / "text_units.parquet")
    known = set(tus["id"])

    chunks_cfg = config.chunking  # GraphRagConfig field (graph_rag_config.py:104)
    size = chunks_cfg.size
    overlap = chunks_cfg.overlap
    enc = tiktoken.get_encoding(
        getattr(chunks_cfg, "encoding_model", None) or "cl100k_base"
    )

    rows = []
    for _, doc in docs.iterrows():
        text = doc["text"]
        tokens = enc.encode(text)
        start_idx = 0
        cur_idx = min(size, len(tokens))
        while start_idx < len(tokens):
            chunk_text = enc.decode(tokens[start_idx:cur_idx])
            cid = _chunk_id(chunk_text)
            char_start = len(enc.decode(tokens[:start_idx]))
            char_end = char_start + len(chunk_text)
            rows.append({
                "chunk_id": cid,
                "document_id": doc["id"],
                "n_tokens": cur_idx - start_idx,
                "char_start": char_start,
                "char_end": char_end,
                "matched": cid in known,
            })
            if cur_idx == len(tokens):
                break
            start_idx += size - overlap
            cur_idx = min(start_idx + size, len(tokens))

    df = pd.DataFrame(rows)
    stats = {
        "derived": len(df),
        "matched": int(df["matched"].sum()) if len(df) else 0,
        "index_chunks": len(known),
        "note": (
            "matched == index_chunks means offsets are exact for every chunk; "
            "a shortfall usually means prepend_metadata or changed chunk config"
        ),
    }
    return df, stats
