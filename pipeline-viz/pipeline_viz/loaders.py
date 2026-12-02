"""Index + trace-sidecar loading. Pure pandas — no graphrag, no streamlit.

An "index dir" is any directory holding GraphRAG output parquets
(text_units.parquet at minimum). Optional companions: lancedb/, stats.json,
settings.yaml, and the pipeline_trace/ sidecar written by the capture harness.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

PARQUET_TABLES = [
    "documents",
    "text_units",
    "entities",
    "relationships",
    "communities",
    "community_reports",
    "covariates",
]

EMBEDDING_TABLES = ["text_unit_text", "entity_description", "community_full_content"]

TRACE_DIR = "pipeline_trace"


def as_list(v) -> list:
    """Parquet list columns arrive as np.ndarray / list / None — normalize."""
    if v is None:
        return []
    if isinstance(v, float):  # NaN
        return []
    try:
        return list(v)
    except TypeError:
        return []


@dataclass
class IndexData:
    root: Path
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    stats: dict = field(default_factory=dict)

    def __getattr__(self, name: str) -> pd.DataFrame:
        # ix.entities / ix.text_units / ... -> table (empty frame if absent)
        if name in PARQUET_TABLES:
            return self.tables.get(name, pd.DataFrame())
        raise AttributeError(name)

    def has(self, name: str) -> bool:
        return name in self.tables and not self.tables[name].empty

    @property
    def name(self) -> str:
        return self.root.name

    @property
    def trace_dir(self) -> Path:
        return self.root / TRACE_DIR


def discover_indexes(roots: list[str | Path], max_depth: int = 2) -> list[Path]:
    """Find index dirs (containing text_units.parquet) up to max_depth below roots."""
    found: set[Path] = set()
    for root in roots:
        root = Path(root).expanduser()
        if not root.is_dir():
            continue
        if (root / "text_units.parquet").exists():
            found.add(root)
        for depth in range(1, max_depth + 1):
            pattern = "/".join(["*"] * depth) + "/text_units.parquet"
            for p in root.glob(pattern):
                found.add(p.parent)
    return sorted(found)


def label_indexes(indexes: list[Path], roots: list[str | Path]) -> dict[str, str]:
    """Sidebar label per index dir (keyed by ``str(index)``).

    The label is the index's path relative to the scanned root that contains
    it, prefixed with that root's name when more than one root is scanned —
    two workspaces both have an ``output/``. Containment is a real path test,
    not a string prefix: ``my-project-2/output`` is NOT under ``my-project``
    (a prefix test says it is, and ``relative_to`` then raises). An index
    under no root keeps its full path.
    """
    root_paths = [Path(r).expanduser().resolve() for r in roots]
    prefix = len(root_paths) > 1
    labels: dict[str, str] = {}
    for index in indexes:
        resolved = Path(index).resolve()
        for root in root_paths:
            if resolved.is_relative_to(root):
                rel = resolved.relative_to(root)
                if rel == Path("."):
                    labels[str(index)] = root.name
                else:
                    labels[str(index)] = f"{root.name}/{rel}" if prefix else str(rel)
                break
        else:
            labels[str(index)] = str(index)
    return labels


def _normalize(tables: dict[str, pd.DataFrame]) -> None:
    """Tolerate pre-finalize / partial-build parquets (schema drift across
    experiment dirs): synthesize the display/join columns the views rely on.

    - human_readable_id: sequential position when absent (what finalize does)
    - text_units.n_tokens: NA-filled when absent (never fabricated)
    - communities.size / level: derived from entity_ids / zeroed when absent
    """
    for df in tables.values():
        if df.empty:
            continue
        if "human_readable_id" not in df.columns:
            df["human_readable_id"] = range(len(df))
        if "id" not in df.columns:  # pre-finalize graph tables have no uuid yet
            df["id"] = (
                df["title"].astype(str)
                if "title" in df.columns
                else pd.Series(range(len(df)), index=df.index).astype(str)
            )
    tus = tables.get("text_units")
    if tus is not None and not tus.empty and "n_tokens" not in tus.columns:
        tus["n_tokens"] = pd.NA
    comms = tables.get("communities")
    if comms is not None and not comms.empty:
        if "size" not in comms.columns and "entity_ids" in comms.columns:
            comms["size"] = comms["entity_ids"].apply(lambda lst: len(as_list(lst)))
        if "level" not in comms.columns:
            comms["level"] = 0


def load_index(index_dir: str | Path) -> IndexData:
    d = Path(index_dir)
    tables = {}
    for name in PARQUET_TABLES:
        p = d / f"{name}.parquet"
        if p.exists():
            tables[name] = pd.read_parquet(p)
    _normalize(tables)
    stats = {}
    sp = d / "stats.json"
    if sp.exists():
        try:
            stats = json.loads(sp.read_text())
        except (OSError, json.JSONDecodeError):
            stats = {}
    return IndexData(root=d, tables=tables, stats=stats)


def consistency(ix: IndexData) -> dict:
    """Do the downstream tables reference the CURRENT upstream ids?

    finalize_graph regenerates entity/relationship uuids, so a partial rebuild
    (extraction replayed, communities not) leaves communities.entity_ids
    pointing at ids that no longer exist — every community/report join then
    silently comes back empty. Chunk ids are content hashes and survive.
    """
    out: dict = {}
    if ix.has("communities") and ix.has("entities"):
        ref = {x for lst in ix.communities["entity_ids"] for x in as_list(lst)}
        out["community_entity_ids"] = {
            "referenced": len(ref),
            "found": len(ref & set(ix.entities["id"])),
        }
    if ix.has("entities") and ix.has("text_units"):
        ref = {x for lst in ix.entities["text_unit_ids"] for x in as_list(lst)}
        out["entity_text_unit_ids"] = {
            "referenced": len(ref),
            "found": len(ref & set(ix.text_units["id"])),
        }
    out["ok"] = all(v["found"] == v["referenced"] for k, v in out.items() if k != "ok")
    return out


def load_vectors(index_dir: str | Path, table: str) -> pd.DataFrame:
    """id -> vector from a lancedb embedding table. Empty frame if absent."""
    try:
        import lancedb  # local import: keeps loaders importable without lancedb

        tbl = lancedb.connect(str(Path(index_dir) / "lancedb")).open_table(table)
        df = tbl.to_pandas()
        cols = [c for c in ("id", "text", "vector") if c in df.columns]
        return df[cols]
    except Exception:
        return pd.DataFrame()


def list_embedding_tables(index_dir: str | Path) -> list[str]:
    ldb = Path(index_dir) / "lancedb"
    if not ldb.is_dir():
        return []
    return sorted(p.stem for p in ldb.glob("*.lance"))


# --------------------------------------------------------------------------- #
# Trace sidecar (pipeline_trace/) — all optional; the app degrades gracefully.
# --------------------------------------------------------------------------- #
def _read_jsonl(p: Path) -> pd.DataFrame:
    if not p.exists():
        return pd.DataFrame()
    rows = []
    with p.open() as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return pd.DataFrame(rows)


@dataclass
class TraceData:
    root: Path
    manifest: dict = field(default_factory=dict)
    chunks: pd.DataFrame = field(default_factory=pd.DataFrame)  # re-derived offsets
    extraction: pd.DataFrame = field(default_factory=pd.DataFrame)
    summarize: pd.DataFrame = field(default_factory=pd.DataFrame)
    reports: pd.DataFrame = field(default_factory=pd.DataFrame)
    query_traces: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def exists(self) -> bool:
        return bool(self.manifest) or not self.extraction.empty

    def has(self, name: str) -> bool:
        df = getattr(self, name, pd.DataFrame())
        return isinstance(df, pd.DataFrame) and not df.empty


def load_trace(index_dir: str | Path) -> TraceData:
    d = Path(index_dir) / TRACE_DIR
    t = TraceData(root=d)
    if not d.is_dir():
        return t
    mp = d / "manifest.json"
    if mp.exists():
        try:
            t.manifest = json.loads(mp.read_text())
        except (OSError, json.JSONDecodeError):
            t.manifest = {}
    cp = d / "chunks.parquet"
    if cp.exists():
        t.chunks = pd.read_parquet(cp)
    t.extraction = _read_jsonl(d / "extraction.jsonl")
    t.summarize = _read_jsonl(d / "summarize.jsonl")
    t.reports = _read_jsonl(d / "reports.jsonl")
    t.query_traces = _read_jsonl(d / "query_traces.jsonl")
    return t


# --------------------------------------------------------------------------- #
# Query runs (query_runs/) — per-question logs written by
# my-project/query/query_log.py (the hop engine's CLI, batch and UI). Plain
# JSON: one folder per run holding run.json + qNNN.json; read here without
# importing anything from the graphrag side.
# --------------------------------------------------------------------------- #
QUERY_RUNS_DIR = "query_runs"


@dataclass
class QueryRunData:
    root: Path
    meta: dict = field(default_factory=dict)  # run.json
    records: list[dict] = field(default_factory=list)  # qNNN.json, by number

    @property
    def name(self) -> str:
        return self.root.name

    @property
    def ok(self) -> int:
        return sum(1 for r in self.records if r.get("status") == "ok")

    def overview(self) -> pd.DataFrame:
        """One row per question: id, status, seconds, rows per context table, question."""
        rows = []
        for r in self.records:
            row = {
                "id": r.get("id"),
                "status": r.get("status"),
                "s": r.get("seconds"),
                "method": r.get("method"),
            }
            extra = r.get("extra") or {}
            if str(r.get("method") or "").startswith("hop"):
                # hop engines: the step budget and the outcome, not table sizes
                row["steps"] = extra.get("steps")
                row["calls"] = extra.get("calls")
                row["outcome"] = extra.get("outcome") or extra.get("determination")
                row["forced"] = bool(extra.get("forced_answer"))
            else:
                for table, counts in (r.get("context_summary") or {}).items():
                    n, k = counts.get("rows", 0), counts.get("in_context", 0)
                    row[table] = f"{k}/{n}" if k != n else n
            row["question"] = r.get("question", "")
            rows.append(row)
        return pd.DataFrame(rows)


def list_query_runs(index_dir: str | Path) -> list[Path]:
    """Run folders (those holding a run.json), newest first."""
    d = Path(index_dir) / QUERY_RUNS_DIR
    if not d.is_dir():
        return []
    return sorted(
        (p for p in d.iterdir() if p.is_dir() and (p / "run.json").is_file()),
        key=lambda p: p.name,
        reverse=True,
    )


def query_run_signature(run_dir: str | Path) -> tuple:
    """Cheap change signature of a run folder: (name, mtime, size) of run.json
    and every qNNN.json. A run still in progress changes it on every record,
    so a cache keyed on it refreshes exactly when the folder does."""
    root = Path(run_dir)
    sig = []
    for p in sorted([root / "run.json", *root.glob("q*.json")]):
        try:
            stat = p.stat()
        except OSError:
            continue
        sig.append((p.name, stat.st_mtime_ns, stat.st_size))
    return tuple(sig)


def load_query_run(run_dir: str | Path) -> QueryRunData:
    root = Path(run_dir)
    run = QueryRunData(root=root)
    try:
        run.meta = json.loads((root / "run.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        run.meta = {}
    for p in sorted(root.glob("q*.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(rec, dict):
            rec.setdefault("id", p.stem)
            run.records.append(rec)
    run.records.sort(key=lambda r: (r.get("number") or 0, r.get("id") or ""))
    return run
