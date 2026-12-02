"""The ONE data-loading module for query-side code.

Three loaders, one index:

- ``get_config()``      — env setup (trust store, .env) + settings.yaml
- ``load_dataframes()`` — the parquet tables the public graphrag API needs
- ``load_graph()``      — the hop engines' in-memory graph view of output/

This replaces the per-script copies of config bootstrapping, the private
``_resolve_output_files`` block (contained here, at ONE documented call
site), and the triplicated ``load_graph`` from the old hop engines. The old
``_apply_variant_paths`` mechanism is gone entirely — settings.yaml already
points at the single ``output/`` directory.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from graphrag.config.models.graph_rag_config import GraphRagConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "output"

DESC_CAP = 220

_CORPUS_PATH = Path(__file__).resolve().parent / "corpus.json"


def load_corpus() -> dict:
    """Corpus-specific data: {"filers": {ticker: company}, "pred_questions": [...]}."""
    return json.loads(_CORPUS_PATH.read_text(encoding="utf-8"))


def get_config() -> GraphRagConfig:
    """Set up the environment and load the workspace settings.yaml.

    Corp trust store first (MITM'd TLS), then my-project/.env
    BEFORE the config loader resolves ${VAR} references. Note load_config
    chdirs into my-project (set_cwd=True) — that is what makes every relative
    path in settings.yaml resolve correctly, so don't fight it.
    """
    try:
        import truststore  # type: ignore[import-untyped]

        truststore.inject_into_ssl()
    except ImportError:
        pass
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env", override=True)
    except ImportError:
        pass

    from graphrag.config.load_config import load_config

    return load_config(root_dir=PROJECT_ROOT)


def load_dataframes(config: GraphRagConfig | None = None) -> dict[str, pd.DataFrame]:
    """Load the output tables the public graphrag API search functions need.

    Wraps the private ``graphrag.cli.query._resolve_output_files`` — the one
    place in this workspace allowed to touch it, so an upstream move breaks
    exactly one function.
    """
    from graphrag.cli.query import _resolve_output_files

    if config is None:
        config = get_config()
    dataframe_dict = _resolve_output_files(
        config=config,
        output_list=[
            "communities",
            "community_reports",
            "text_units",
            "relationships",
            "entities",
        ],
        optional_list=["covariates"],
    )
    return {
        "communities": dataframe_dict["communities"],
        "community_reports": dataframe_dict["community_reports"],
        "text_units": dataframe_dict["text_units"],
        "relationships": dataframe_dict["relationships"],
        "entities": dataframe_dict["entities"],
        "covariates": dataframe_dict.get("covariates"),
    }


# ---------------------------------------------------------------------------
# Hop-engine graph loading (deduped from hop_v3/hop_v4, formerly per-variant)
# ---------------------------------------------------------------------------

_SUFFIX_RE = re.compile(
    r"[,.]?\s*(INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY|LTD|LIMITED|PLC|PTE|N\.?V)\.?$",
    re.I,
)
# Characters a fold key keeps besides A-Z and 0-9: they change what a figure
# means ("$10" vs "10%", "APPLE TV+" vs "APPLE TV").
_KEY_KEEP = "$%+"
_DECIMAL_POINT_RE = re.compile(r"(?<=\d)\.(?=\d)")

# fold key -> the title every spelling variant in the loaded index folds to.
# Filled by load_graph(); empty until then, so canonical_title() is plain
# suffix stripping before a graph is loaded.
_REPRESENTATIVE: dict[str, str] = {}


def _strip_suffixes(title: str) -> str:
    """Iteratively strip legal suffixes: 'SAMSUNG ELECTRONICS CO., LTD.' ->
    'SAMSUNG ELECTRONICS'."""
    t = title.strip()
    while True:
        stripped = _SUFFIX_RE.sub("", t).strip().rstrip(",.").strip()
        if stripped == t or not stripped:
            return t
        t = stripped


def fold_key(title: str) -> str:
    """Spelling-insensitive key for a title.

    Legal suffixes go first, then everything that is not a letter or digit:
    spacing ('GLOBAL FOUNDRIES' / 'GLOBALFOUNDRIES'), hyphenation
    ('QUAL-COMM'), and stray punctuation the model leaves on a name
    ('/QUALCOMM', '`APPLE`', '{CUSTOMERS}', ': SKYWORKS SOLUTIONS'). Decimal
    points and the symbols in _KEY_KEEP stay, so '$1.5 BILLION' and
    '$15 BILLION' keep different keys.
    """
    base = _DECIMAL_POINT_RE.sub("\0", _strip_suffixes(title).upper())
    kept = "".join(
        ch for ch in base if ch == "\0" or ch in _KEY_KEEP or ("A" <= ch <= "Z") or ch.isdigit()
    )
    return kept.replace("\0", ".")


def canonical_title(title: str) -> str:
    """Query-time alias folding: the node a title belongs to.

    Strips legal suffixes; once load_graph() has run, also folds titles that
    differ only by spacing or stray punctuation onto one representative
    spelling (the variant with the most edges in the loaded index).
    """
    base = _strip_suffixes(str(title))
    return _REPRESENTATIVE.get(fold_key(base), base)


def clear_title_folding() -> None:
    """Forget the loaded index's spelling table (back to suffix stripping only)."""
    _REPRESENTATIVE.clear()


def _build_representatives(entities: pd.DataFrame, relationships: pd.DataFrame) -> int:
    """Pick one spelling per fold key; returns how many keys cover 2+ spellings.

    The representative is the suffix-stripped spelling with the most
    relationship rows, then the one with the fewest non-alphanumeric
    characters (so 'QUALCOMM' beats '/QUALCOMM'), then the shortest, then
    alphabetical. Keys under 3 characters are left unfolded: too little text
    to call two names the same thing.
    """
    degree: dict[str, int] = {}
    for column in ("source", "target"):
        for name, n in relationships[column].astype(str).value_counts().items():
            base = _strip_suffixes(name)
            degree[base] = degree.get(base, 0) + int(n)
    variants: dict[str, set[str]] = {}
    names = set(entities["title"].astype(str)) | set(degree)
    for name in names:
        base = _strip_suffixes(name)
        key = fold_key(base)
        if len(key) >= 3:
            variants.setdefault(key, set()).add(base)

    def rank(base: str) -> tuple:
        clutter = sum(not (ch.isalnum() or ch == " ") for ch in base)
        return (-degree.get(base, 0), clutter, len(base), base)

    _REPRESENTATIVE.clear()
    for key, group in variants.items():
        _REPRESENTATIVE[key] = min(group, key=rank)
    return sum(len(group) > 1 for group in variants.values())


def load_graph(base: Path | None = None):
    """Build the hop engines' in-memory graph view from the output parquets.

    Returns (entities_df, adj, desc, edge_sources, chunks, chunk_doc,
    edge_claims_map) — the tuple both hop engines consume.
    """
    base = base or OUTPUT_DIR
    e = pd.read_parquet(base / "entities.parquet")
    r = pd.read_parquet(base / "relationships.parquet")
    tu = pd.read_parquet(base / "text_units.parquet")

    spelling_groups = _build_representatives(e, r)
    canon = {str(t): canonical_title(str(t)) for t in e["title"]}

    adj: dict[str, list[tuple[str, str, float]]] = {}
    edge_sources: dict[frozenset, list[str]] = {}
    for _, row in r.iterrows():
        s = canon.get(str(row["source"])) or canonical_title(str(row["source"]))
        t = canon.get(str(row["target"])) or canonical_title(str(row["target"]))
        d = str(row["description"])[:DESC_CAP]
        w = float(row.get("weight", 1.0) or 1.0)
        if s != t:
            adj.setdefault(s, []).append((t, d, w))
            adj.setdefault(t, []).append((s, d, w))
        ids = row.get("text_unit_ids")
        if ids is not None and len(ids):
            edge_sources.setdefault(frozenset((s, t)), []).extend(str(i) for i in ids)

    for node, es in adj.items():
        best: dict[str, tuple[str, str, float]] = {}
        for other, d, w in es:
            cur = best.get(other)
            if cur is None or w > cur[2] or (w == cur[2] and len(d) > len(cur[1])):
                best[other] = (other, d, w)
        adj[node] = list(best.values())

    desc: dict[str, str] = {}
    folded = 0
    for _, row in e.iterrows():
        c = canon[str(row["title"])]
        d = str(row["description"] or "")[:DESC_CAP]
        if c in desc:
            folded += 1
            if len(adj.get(c, [])) and len(d) > len(desc[c]):
                desc[c] = d
        else:
            desc[c] = d
    if folded:
        print(
            f"(alias folding merged {folded} variant node(s): legal suffixes, plus "
            f"{spelling_groups} name(s) spelled more than one way)"
        )

    edge_claims_map: dict[frozenset, dict[str, list[tuple[str, str]]]] = {}
    claims_path = base / "edge_claims.parquet"
    if claims_path.exists():
        ec = pd.read_parquet(claims_path)
        for row in ec.itertuples(index=False):
            if row.predicate == "UNTYPED":
                continue
            cs, ct = canonical_title(str(row.source)), canonical_title(str(row.target))
            if cs == ct:
                continue
            stmt = str(row.statement)
            if row.value and str(row.value) not in stmt:
                stmt = f"{stmt} [{row.value}]"
            edge_claims_map.setdefault(frozenset((cs, ct)), {}).setdefault(
                row.predicate, []
            ).append((stmt, str(row.scope)))
        print(f"(edge-claims: {len(edge_claims_map)} pairs carry typed facts)")

    docs = pd.read_parquet(base / "documents.parquet")
    doc_title = dict(
        zip(docs["id"].astype(str), docs["title"].astype(str), strict=True)
    )
    chunks = dict(zip(tu["id"].astype(str), tu["text"].astype(str), strict=True))
    chunk_doc = {
        str(i): doc_title.get(str(d), "?")
        for i, d in zip(tu["id"], tu["document_id"], strict=True)
    }
    return e, adj, desc, edge_sources, chunks, chunk_doc, edge_claims_map


# ---------------------------------------------------------------------------
# Shared vector-store helpers (deduped from hop_v3/hop_v4)
# ---------------------------------------------------------------------------


def excerpt(text: str, terms: list[str], cap: int = 750) -> str:
    """Sentences mentioning any term or containing figures, up to cap chars."""
    sents = re.split(r"(?<=[.;])\s+", text)
    keep = [
        s.strip()
        for s in sents
        if any(t.lower() in s.lower() for t in terms if t)
        or re.search(r"\d+(\.\d+)?\s*(%|percent|million|billion)", s)
    ]
    out = " [...] ".join(keep) if keep else text
    return out[:cap]


def load_entity_store(config):
    """(vector store, embed_fn) over the entity_description table."""
    from graphrag.config.embeddings import entity_description_embedding
    from graphrag.utils.api import get_embedding_store
    from graphrag_llm.embedding import create_embedding

    store = get_embedding_store(
        config=config.vector_store, embedding_name=entity_description_embedding
    )
    emb = create_embedding(config.get_embedding_model_config("default_embedding_model"))
    return store, (lambda t: emb.embedding(input=[t]).first_embedding)


_STORE_CACHE: dict = {}


def text_recover(config, query, chunks, chunk_doc) -> str:
    """Vector search over text-unit chunks (the hop engines' TEXT verb)."""
    if "s" not in _STORE_CACHE:
        from graphrag.config.embeddings import text_unit_text_embedding
        from graphrag.utils.api import get_embedding_store
        from graphrag_llm.embedding import create_embedding

        _STORE_CACHE["s"] = get_embedding_store(
            config=config.vector_store, embedding_name=text_unit_text_embedding
        )
        _STORE_CACHE["e"] = create_embedding(
            config.get_embedding_model_config("default_embedding_model")
        )
    try:
        hits = _STORE_CACHE["s"].similarity_search_by_text(
            query,
            text_embedder=lambda t: (
                _STORE_CACHE["e"].embedding(input=[t]).first_embedding
            ),
            k=3,
        )
    except Exception as ex:
        return f"TEXT failed ({type(ex).__name__}). Use READ or EDGES."
    if not hits:
        return f'TEXT "{query}": no chunks found.'
    terms = [w for w in query.split() if len(w) > 3]
    lines = [f'TEXT "{query}": top {len(hits)} chunk(s):']
    for h in hits:
        cid = str(h.document.id)
        text = chunks.get(cid, "")
        lines.append(
            f"  CHUNK {cid[:8]} [from {chunk_doc.get(cid, '?')}]: "
            f'"{excerpt(text, terms)}"'
        )
    return "\n".join(lines)
