"""Exercise the Streamlit app end-to-end with AppTest (no browser).

Drives all three views against my-project/experiments/sec10k_pred, including
a chunk selection that renders all nine Follow-chunks panels, then the
partial-build index (my-project/output_live) as the degraded-schema case.
Override either with GRAPHRAG_VIZ_INDEX / GRAPHRAG_VIZ_DEGRADED_INDEX.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

VIZ_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = VIZ_ROOT.parent
sys.path.insert(0, str(VIZ_ROOT))

from pipeline_viz.loaders import load_index  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

INDEX = Path(
    os.environ.get(
        "GRAPHRAG_VIZ_INDEX",
        REPO_ROOT / "my-project" / "experiments" / "sec10k_pred",
    )
)
DEGRADED = Path(
    os.environ.get(
        "GRAPHRAG_VIZ_DEGRADED_INDEX", REPO_ROOT / "my-project" / "output_live"
    )
)


def _fresh() -> AppTest:
    return AppTest.from_file(str(VIZ_ROOT / "app.py"), default_timeout=120)


def _view_radio(at: AppTest):
    # The sidebar's first radio is the index picker (one entry per built
    # graph); the view switch is the one labelled "view".
    return next(r for r in at.sidebar.radio if r.label == "view")


def test_overview_renders():
    at = _fresh()
    at.run()
    assert not at.exception, at.exception
    assert _view_radio(at).value == "Overview"


def test_follow_chunks_all_panels_with_selection():
    ix = load_index(INDEX)
    first_two = list(ix.text_units["id"].iloc[:2])
    at = _fresh()
    at.session_state["selected_chunk_ids"] = first_two
    at.run()
    _view_radio(at).set_value("Follow chunks").run()
    assert not at.exception, at.exception
    # all nine stage panels rendered
    labels = " ".join(e.label for e in at.expander)
    for marker in ("1 ·", "2 ·", "3 ·", "4 ·", "5 ·", "6 ·", "7 ·", "8 ·", "9 ·"):
        assert marker in labels, f"panel {marker} missing (got: {labels})"


def test_query_trace_view_renders():
    at = _fresh()
    at.run()
    _view_radio(at).set_value("Query trace").run()
    assert not at.exception, at.exception


def test_query_runs_view_renders():
    # With runs present the view renders the newest run and its first
    # question; without any it shows where they come from. Both must not raise.
    at = _fresh()
    at.run()
    _view_radio(at).set_value("Query runs").run()
    assert not at.exception, at.exception
    assert any(h.value == "Query runs" for h in at.subheader)


def test_degraded_prefinalize_index():
    """Partial / pre-finalize indexes (no communities, reports, lancedb, or
    reverse provenance columns) must degrade gracefully, not crash
    (regression: KeyError human_readable_id)."""
    degraded = DEGRADED
    if not (degraded / "text_units.parquet").exists():
        return  # index gone; nothing to regress against
    at = _fresh()
    at.run()
    at.sidebar.selectbox[0].set_value(str(degraded)).run()
    assert not at.exception, at.exception
    _view_radio(at).set_value("Follow chunks").run()
    assert not at.exception, at.exception
    # select a chunk on the degraded index too
    ix = load_index(degraded)
    at.session_state["selected_chunk_ids"] = [ix.text_units["id"].iloc[0]]
    at.run()
    assert not at.exception, at.exception


HOP_INDEX = Path(
    os.environ.get("GRAPHRAG_VIZ_HOP_INDEX", REPO_ROOT / "my-project" / "output")
)


def test_query_runs_view_renders_a_hop_run():
    """The hop walkthrough on a real hop run (newest hop run of the hop index):
    phase strip, seed panel, call panels, context-window chart. Returns
    "skipped" when that index has no hop run yet."""
    runs = [
        p
        for p in (HOP_INDEX / "query_runs").glob("*")
        if (p / "run.json").is_file() and "hop" in p.name
    ]
    if not HOP_INDEX.is_dir() or not runs:
        print(f"(no hop run under {HOP_INDEX}/query_runs)")
        return "skipped"
    at = _fresh()
    at.run()
    index_radio = next(r for r in at.sidebar.radio if r.label == "index")
    index_radio.set_value(str(HOP_INDEX)).run()
    _view_radio(at).set_value("Query runs").run()
    assert not at.exception, at.exception
    run_pick = next(s for s in at.selectbox if s.label.startswith("run"))
    newest_hop = str(sorted(runs, key=lambda p: p.name)[-1])
    run_pick.set_value(newest_hop).run()
    assert not at.exception, at.exception
    labels = " ".join(e.label for e in at.expander)
    assert "SEED" in labels, labels
    # the call picker is there and every call panel renders
    call_radio = next(r for r in at.radio if r.label == "call")
    for option in call_radio.options:
        call_radio.set_value(option).run()
        assert not at.exception, at.exception
    return None


if __name__ == "__main__":
    for fn in (
        test_overview_renders,
        test_follow_chunks_all_panels_with_selection,
        test_degraded_prefinalize_index,
        test_query_trace_view_renders,
        test_query_runs_view_renders,
        test_query_runs_view_renders_a_hop_run,
    ):
        outcome = fn()
        print(f"{'SKIP' if outcome == 'skipped' else 'PASS'} {fn.__name__}")
    print("\napp boot checks passed")
