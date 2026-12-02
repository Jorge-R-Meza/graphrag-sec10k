"""Per-chunk lineage over a loaded index.

The chunk (text_units.id = sha512 of chunk text) is the stable spine.
Canonical chunk->X maps are built by INVERTING the provenance lists that the
downstream tables carry (entities.text_unit_ids, relationships.text_unit_ids,
covariates.text_unit_id) — this works even on indexes whose text_units table
lacks the reverse columns, and `verify_chunk` cross-checks the two directions.

Graph edges join on entity TITLE (relationships.source/target), communities on
the integer `community` key — never on the uuid ids, which are regenerated at
finalize time.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass

import pandas as pd

from .loaders import IndexData, as_list


def _invert_list_column(
    df: pd.DataFrame, id_col: str, list_col: str
) -> dict[str, list[str]]:
    """{list element -> [row ids]} preserving row order."""
    out: dict[str, list[str]] = defaultdict(list)
    if df.empty or list_col not in df.columns:
        return out
    for rid, lst in zip(df[id_col], df[list_col], strict=False):
        for el in as_list(lst):
            out[el].append(rid)
    return out


class Lineage:
    """Precomputed id maps for one index; cheap lookups per selection."""

    def __init__(self, ix: IndexData):
        self.ix = ix
        ents, rels, covs = ix.entities, ix.relationships, ix.covariates

        # chunk -> downstream ids (canonical: inverted provenance lists)
        self.chunk_entities = _invert_list_column(ents, "id", "text_unit_ids")
        self.chunk_relationships = _invert_list_column(rels, "id", "text_unit_ids")
        self.chunk_covariates: dict[str, list[str]] = defaultdict(list)
        if not covs.empty and "text_unit_id" in covs.columns:
            for cid, tuid in zip(covs["id"], covs["text_unit_id"], strict=False):
                if tuid:
                    self.chunk_covariates[tuid].append(cid)

        # entity id <-> title (graph edges join on title)
        self.entity_by_id = (
            ents.set_index("id", drop=False) if not ents.empty else pd.DataFrame()
        )
        self.title_to_entity_id: dict[str, str] = (
            dict(zip(ents["title"], ents["id"], strict=False)) if not ents.empty else {}
        )

        # entity id -> [(level, community int)] via communities.entity_ids
        self.entity_communities: dict[str, list[tuple[int, int]]] = defaultdict(list)
        comms = ix.communities
        if not comms.empty:
            for _, row in comms.iterrows():
                key = (int(row["level"]), int(row["community"]))
                for eid in as_list(row.get("entity_ids")):
                    self.entity_communities[eid].append(key)

        # documents: chunk order within each doc (documents.text_unit_ids is ordered)
        self.doc_chunk_order: dict[str, list[str]] = {}
        docs = ix.documents
        if not docs.empty and "text_unit_ids" in docs.columns:
            for did, tuids in zip(docs["id"], docs["text_unit_ids"], strict=False):
                self.doc_chunk_order[did] = as_list(tuids)

    # ------------------------------------------------------------------ #
    def for_chunks(self, chunk_ids: list[str]) -> ChunkLineage:
        ix = self.ix
        sel = [c for c in chunk_ids if c]  # keep order, drop empties
        sel_set = set(sel)

        tus = ix.text_units
        chunks = (
            tus[tus["id"].isin(sel_set)].copy() if not tus.empty else pd.DataFrame()
        )

        # entities attributed to the selection
        eids: list[str] = []
        seen = set()
        for c in sel:
            for e in self.chunk_entities.get(c, []):
                if e not in seen:
                    seen.add(e)
                    eids.append(e)
        ents = pd.DataFrame()
        if eids and not ix.entities.empty:
            ents = self.entity_by_id.loc[
                [e for e in eids if e in self.entity_by_id.index]
            ].copy()
            ents["n_sel_chunks"] = ents["text_unit_ids"].apply(
                lambda lst: len(set(as_list(lst)) & sel_set)
            )
            ents["n_other_chunks"] = ents["text_unit_ids"].apply(
                lambda lst: len(set(as_list(lst)) - sel_set)
            )

        # relationships attributed to the selection
        rids = {r for c in sel for r in self.chunk_relationships.get(c, [])}
        rels = pd.DataFrame()
        if rids and not ix.relationships.empty:
            rels = ix.relationships[ix.relationships["id"].isin(rids)].copy()

        # context edges: among the selection's entity titles but NOT attributed
        # to any selected chunk (i.e. contributed by co-mentioning chunks)
        context_rels = pd.DataFrame()
        if not ents.empty and not ix.relationships.empty:
            titles = set(ents["title"])
            r = ix.relationships
            among = r[r["source"].isin(titles) & r["target"].isin(titles)]
            context_rels = among[~among["id"].isin(rids)].copy()

        # covariates (claims)
        cids = {v for c in sel for v in self.chunk_covariates.get(c, [])}
        covs = pd.DataFrame()
        if cids and not ix.covariates.empty:
            covs = ix.covariates[ix.covariates["id"].isin(cids)].copy()

        # communities touched by the selection's entities, per level
        comms = pd.DataFrame()
        if not ix.communities.empty and eids:
            eset = set(eids)
            c = ix.communities.copy()
            c["n_sel_entities"] = c["entity_ids"].apply(
                lambda lst: len(set(as_list(lst)) & eset)
            )
            comms = c[c["n_sel_entities"] > 0].copy()
            if not comms.empty:
                comms["sel_share"] = comms["n_sel_entities"] / comms["size"].clip(
                    lower=1
                )
                comms = comms.sort_values(
                    ["level", "n_sel_entities"], ascending=[True, False]
                )

        # reports for those communities (join on integer community key)
        reports = pd.DataFrame()
        if not comms.empty and not ix.community_reports.empty:
            wanted = set(comms["community"].astype(int))
            rep = ix.community_reports
            reports = rep[rep["community"].astype(int).isin(wanted)].copy()

        return ChunkLineage(
            chunk_ids=sel,
            chunks=chunks,
            entities=ents,
            relationships=rels,
            context_relationships=context_rels,
            covariates=covs,
            communities=comms,
            reports=reports,
        )

    # ------------------------------------------------------------------ #
    def verify_chunk(self, chunk_id: str) -> dict:
        """Cross-check inverted maps against text_units' own reverse columns."""
        tus = self.ix.text_units
        row = tus[tus["id"] == chunk_id]
        out = {"chunk_id": chunk_id, "ok": True, "detail": {}}
        if row.empty:
            return {
                "chunk_id": chunk_id,
                "ok": False,
                "detail": {"error": "chunk not found"},
            }
        row = row.iloc[0]
        pairs = [
            ("entity_ids", self.chunk_entities),
            ("relationship_ids", self.chunk_relationships),
            ("covariate_ids", self.chunk_covariates),
        ]
        for col, inverted in pairs:
            if col not in tus.columns:
                # the reverse column only exists after create_final_text_units;
                # its absence is a build-stage fact, not a provenance mismatch
                out["detail"][col] = {"absent": True}
                continue
            stored = set(as_list(row.get(col)))
            derived = set(inverted.get(chunk_id, []))
            if stored or derived:
                match = stored == derived
                out["detail"][col] = {
                    "match": match,
                    "only_stored": sorted(stored - derived),
                    "only_derived": sorted(derived - stored),
                }
                out["ok"] &= match
        return out


@dataclass
class ChunkLineage:
    chunk_ids: list[str]
    chunks: pd.DataFrame
    entities: pd.DataFrame
    relationships: pd.DataFrame
    context_relationships: pd.DataFrame
    covariates: pd.DataFrame
    communities: pd.DataFrame
    reports: pd.DataFrame

    @property
    def stage_counts(self) -> dict[str, int]:
        return {
            "chunks": len(self.chunk_ids),
            "entities": len(self.entities),
            "relationships": len(self.relationships),
            "claims": len(self.covariates),
            "communities": len(self.communities),
            "reports": len(self.reports),
        }


@dataclass
class ChunkSpan:
    chunk_id: str
    start: int
    end: int
    found: bool


def approx_chunk_spans(
    doc_text: str, ordered: list[tuple[str, str]]
) -> list[ChunkSpan]:
    """Best-effort char spans of chunks (id, text) within their parent document.

    Chunks may overlap (token-overlap chunking), so successive starts increase
    but spans can re-cover text. Exact token-window offsets come from the
    capture sidecar (chunks.parquet); this substring search covers the common
    case where chunk text appears verbatim in the document.
    """
    spans: list[ChunkSpan] = []
    search_from = 0
    for cid, text in ordered:
        if not text:
            spans.append(ChunkSpan(cid, -1, -1, False))
            continue
        pos = doc_text.find(text, search_from)
        if pos < 0:
            pos = doc_text.find(text)  # overlap can start before prior start
        if pos < 0:
            spans.append(ChunkSpan(cid, -1, -1, False))
        else:
            spans.append(ChunkSpan(cid, pos, pos + len(text), True))
            search_from = pos + 1  # next chunk starts strictly later
    return spans


def overlap_regions(spans: list[ChunkSpan]) -> list[tuple[int, int]]:
    """Char ranges covered by more than one chunk (adjacent-overlap shading)."""
    found = sorted((s for s in spans if s.found), key=lambda s: s.start)
    out = []
    for a, b in itertools.pairwise(found):
        if b.start < a.end:
            out.append((b.start, min(a.end, b.end)))
    return out
