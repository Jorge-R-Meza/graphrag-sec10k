"""label_indexes: sidebar labels for index dirs across one or more roots.

Regression for the sibling-workspace case: my-project/ and my-project-2/ are
both scanned by default, and a string-prefix containment test would put
my-project-2/output "under" my-project and crash on relative_to.

Run (from the repo root):  uv run --no-sync python -m pytest pipeline-viz/tests/test_index_labels.py
"""

from __future__ import annotations

import sys
from pathlib import Path

VIZ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VIZ_ROOT))

from pipeline_viz.loaders import discover_indexes, label_indexes  # noqa: E402


def _index(d: Path) -> Path:
    d.mkdir(parents=True)
    (d / "text_units.parquet").write_bytes(b"")
    return d


def test_single_root_labels_are_relative(tmp_path):
    root = tmp_path / "my-project"
    out = _index(root / "output")
    sample = _index(root / "output_sample")
    assert label_indexes([out, sample], [root]) == {
        str(out): "output",
        str(sample): "output_sample",
    }


def test_sibling_roots_sharing_a_name_prefix(tmp_path):
    a = tmp_path / "my-project"
    b = tmp_path / "my-project-2"
    a_out = _index(a / "output")
    b_out = _index(b / "output")
    indexes = discover_indexes([a, b])
    assert indexes == sorted([a_out, b_out])
    labels = label_indexes(indexes, [a, b])
    assert labels[str(a_out)] == "my-project/output"
    assert labels[str(b_out)] == "my-project-2/output"


def test_root_that_is_itself_an_index():
    here = Path(__file__).resolve().parent
    assert label_indexes([here], [here]) == {str(here): here.name}


def test_index_outside_every_root_keeps_its_path(tmp_path):
    root = tmp_path / "my-project"
    root.mkdir()
    elsewhere = _index(tmp_path / "elsewhere" / "output")
    assert label_indexes([elsewhere], [root]) == {str(elsewhere): str(elsewhere)}
