#!/usr/bin/env python
"""Rebuild the GraphRAG lancedb vector tables from the index parquets.

Embeds exactly what graphrag's generate_text_embeddings workflow embeds:
  entity_description      <- entities.parquet        "{title}:{description}"
  text_unit_text          <- text_units.parquet      "text"
  community_full_content  <- community_reports.parquet "full_content"

Run from the graphrag repo root so graphrag_vectors is importable:

    uv run --no-sync python rebuild_lancedb.py --index-dir my-project/experiments/sec10k_pred

Default backend embeds LOCALLY with sentence-transformers BAAI/bge-m3 — the
exact model these indexes were built with (1024-dim), so vectors are consistent
with the settings.yaml query-time embedder out of the box. No API needed.
First run downloads the model from HuggingFace (~2.3GB); if the work network
blocks that, fall back to an OpenAI-compatible endpoint:

    --backend api  with env EMBED_API_BASE, EMBED_API_KEY, EMBED_MODEL

If you use --backend api, you MUST also switch the embedding_models block in
the index's settings.yaml to that same model, or search scores are garbage.

Self-test without any API calls (deterministic fake vectors, separate db dir):

    uv run --no-sync python rebuild_lancedb.py --index-dir <dir> --self-test
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from graphrag_vectors.lancedb import LanceDBVectorStore
from graphrag_vectors.vector_store import VectorStoreDocument

TABLES = [
    # (index_name, parquet, text builder)
    (
        "entity_description",
        "entities.parquet",
        lambda r: f"{r.get('title') or ''}:{r.get('description') or ''}",
    ),
    ("text_unit_text", "text_units.parquet", lambda r: r.get("text") or ""),
    (
        "community_full_content",
        "community_reports.parquet",
        lambda r: r.get("full_content") or "",
    ),
]


def embed_batch_api(
    texts: list[str], base: str, key: str, model: str
) -> list[list[float]]:
    req = urllib.request.Request(
        base.rstrip("/") + "/embeddings",
        data=json.dumps({"model": model, "input": texts}).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read())
            rows = sorted(data["data"], key=lambda d: d["index"])
            return [r["embedding"] for r in rows]
        except Exception as e:
            if attempt == 4:
                raise
            wait = 2**attempt
            print(f"  embed batch failed ({e}); retry in {wait}s", flush=True)
            time.sleep(wait)
    msg = "unreachable"
    raise RuntimeError(msg)


def embed_batch_fake(texts: list[str], dim: int = 64) -> list[list[float]]:
    out = []
    for t in texts:
        h = hashlib.sha256(t.encode()).digest()
        v = [(b - 127.5) / 127.5 for b in (h * math.ceil(dim / len(h)))[:dim]]
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / norm for x in v])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", required=True)
    ap.add_argument("--db-dir", default=None, help="default: <index-dir>/lancedb")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument(
        "--backend",
        choices=["st", "api"],
        default="st",
        help="st = local sentence-transformers (default, matches index build); api = OpenAI-compatible endpoint",
    )
    ap.add_argument(
        "--st-model",
        default="BAAI/bge-m3",
        help="sentence-transformers model for --backend st",
    )
    ap.add_argument(
        "--device", default="cpu", help="device for --backend st (cpu, cuda, mps)"
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="fake vectors, writes to <index-dir>/lancedb_selftest",
    )
    args = ap.parse_args()

    index_dir = Path(args.index_dir)
    st_model = None
    if args.self_test:
        db_dir = index_dir / "lancedb_selftest"
    else:
        db_dir = Path(args.db_dir) if args.db_dir else index_dir / "lancedb"
        if args.backend == "st":
            from sentence_transformers import SentenceTransformer

            print(f"loading {args.st_model} on {args.device} ...", flush=True)
            st_model = SentenceTransformer(
                args.st_model, device=args.device, trust_remote_code=True
            )
        else:
            base = os.environ.get("EMBED_API_BASE")
            key = os.environ.get("EMBED_API_KEY")
            model = os.environ.get("EMBED_MODEL")
            if not (base and key and model):
                sys.exit(
                    "set EMBED_API_BASE, EMBED_API_KEY, EMBED_MODEL for --backend api"
                )

    now = datetime.now(timezone.utc).isoformat()

    for index_name, parquet, make_text in TABLES:
        pq = index_dir / parquet
        if not pq.exists():
            print(f"SKIP {index_name}: {pq} missing")
            continue
        df = pd.read_parquet(pq)
        rows = df.to_dict("records")
        ids = [str(r["id"]) for r in rows]
        texts = [make_text(r) for r in rows]
        print(f"{index_name}: embedding {len(texts)} rows from {parquet}", flush=True)

        vectors: list[list[float]] = []
        for i in range(0, len(texts), args.batch_size):
            chunk = texts[i : i + args.batch_size]
            if args.self_test:
                vectors.extend(embed_batch_fake(chunk))
            elif st_model is not None:
                # same call path as graphrag_llm's SentenceTransformersEmbedding
                vectors.extend(v.tolist() for v in st_model.encode(chunk))
            else:
                vectors.extend(embed_batch_api(chunk, base, key, model))
            done = min(i + args.batch_size, len(texts))
            if done % (args.batch_size * 10) < args.batch_size or done == len(texts):
                print(f"  {done}/{len(texts)}", flush=True)

        dim = len(vectors[0])
        store = LanceDBVectorStore(
            db_uri=str(db_dir), index_name=index_name, vector_size=dim
        )
        store.connect()
        store.create_index()  # mode=overwrite: replaces any existing table
        for i in range(0, len(ids), 500):
            store.load_documents([
                VectorStoreDocument(
                    id=ids[j], vector=vectors[j], create_date=now, update_date=now
                )
                for j in range(i, min(i + 500, len(ids)))
            ])
        print(f"  wrote {index_name} ({dim}-dim) -> {db_dir}")

    # verify
    import lancedb

    db = lancedb.connect(str(db_dir))
    ok = True
    for index_name, parquet, _ in TABLES:
        pq = index_dir / parquet
        if not pq.exists():
            continue
        n_pq = len(pd.read_parquet(pq))
        n_db = db.open_table(index_name).count_rows()
        status = "OK" if n_db == n_pq else "MISMATCH"
        ok &= n_db == n_pq
        print(f"verify {index_name}: lancedb={n_db} parquet={n_pq} {status}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
