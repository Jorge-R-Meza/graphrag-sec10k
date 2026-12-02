"""M1 verification: lineage math vs hand-decoded parquet joins on a real index.

Run (from pipeline-viz/):  .venv/bin/python tests/test_m1_smoke.py
Defaults to the repo's my-project/experiments/sec10k_pred index; override
with GRAPHRAG_VIZ_INDEX=<index dir>.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

VIZ_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = VIZ_ROOT.parent
sys.path.insert(0, str(VIZ_ROOT))

from pipeline_viz.lineage import Lineage, approx_chunk_spans  # noqa: E402
from pipeline_viz.loaders import as_list, load_index, load_vectors  # noqa: E402
from pipeline_viz.projections import (  # noqa: E402
    nearest_neighbors,
    project_2d,
    to_matrix,
)

INDEX = Path(
    os.environ.get(
        "GRAPHRAG_VIZ_INDEX",
        REPO_ROOT / "my-project" / "experiments" / "sec10k_pred",
    )
)


def _ix():
    assert (INDEX / "text_units.parquet").exists(), f"missing test index {INDEX}"
    return load_index(INDEX)


def test_tables_load():
    ix = _ix()
    for t in (
        "documents",
        "text_units",
        "entities",
        "relationships",
        "communities",
        "community_reports",
    ):
        assert ix.has(t), f"{t} missing/empty"


def test_chunk_entity_bidirectional_consistency():
    """Inverted entities.text_unit_ids must equal text_units.entity_ids per chunk."""
    ix = _ix()
    lin = Lineage(ix)
    mismatches = [c for c in ix.text_units["id"] if not lin.verify_chunk(c)["ok"]]
    assert not mismatches, (
        f"provenance mismatch on {len(mismatches)} chunks: {mismatches[:3]}"
    )


def test_lineage_matches_hand_decode():
    """for_chunks() must equal a hand-written pandas join for every chunk."""
    ix = _ix()
    lin = Lineage(ix)
    ents = ix.entities
    for cid in ix.text_units["id"]:
        cl = lin.for_chunks([cid])
        hand = set(
            ents[ents["text_unit_ids"].apply(lambda lst, c=cid: c in as_list(lst))][
                "id"
            ]
        )
        got = set(cl.entities["id"]) if not cl.entities.empty else set()
        assert got == hand, f"chunk {cid[:12]}: lineage {len(got)} != hand {len(hand)}"


def test_relationships_join_on_titles():
    """Every relationship endpoint must be a known entity title (title join)."""
    ix = _ix()
    titles = set(ix.entities["title"])
    r = ix.relationships
    bad = r[~(r["source"].isin(titles) & r["target"].isin(titles))]
    assert bad.empty, f"{len(bad)} relationships with unknown endpoints"


def test_communities_cover_selection():
    ix = _ix()
    lin = Lineage(ix)
    cid = ix.text_units["id"].iloc[0]
    cl = lin.for_chunks([cid])
    if cl.entities.empty or ix.communities.empty:
        return
    eset = set(cl.entities["id"])
    hand = ix.communities[
        ix.communities["entity_ids"].apply(lambda lst: bool(set(as_list(lst)) & eset))
    ]
    assert len(cl.communities) == len(hand)
    # reports join 1:1 on the integer community key
    got_reports = (
        set(cl.reports["community"].astype(int)) if not cl.reports.empty else set()
    )
    want = set(hand["community"].astype(int)) & set(
        ix.community_reports["community"].astype(int)
    )
    assert got_reports == want


def test_vectors_and_projection():
    ix = _ix()
    vec = load_vectors(INDEX, "text_unit_text")
    assert not vec.empty, "text_unit_text.lance missing"
    assert set(vec["id"]) == set(ix.text_units["id"]), "vector ids != chunk ids"
    xy = project_2d(to_matrix(vec["vector"]), method="pca")
    assert xy.shape == (len(vec), 2)
    nn = nearest_neighbors(vec, [ix.text_units["id"].iloc[0]], k=3)
    assert len(nn) == 3
    assert nn["similarity"].is_monotonic_decreasing


def test_chunk_spans_found_in_doc():
    ix = _ix()
    lin = Lineage(ix)
    doc = ix.documents.iloc[0]
    order = lin.doc_chunk_order[doc["id"]]
    texts = dict(zip(ix.text_units["id"], ix.text_units["text"], strict=False))
    spans = approx_chunk_spans(doc["text"], [(c, texts[c]) for c in order])
    found = [s for s in spans if s.found]
    assert len(found) >= len(spans) * 0.8, (
        f"only {len(found)}/{len(spans)} chunks located"
    )
    starts = [s.start for s in found]
    assert starts == sorted(starts), "chunk starts must increase in doc order"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} checks passed")
