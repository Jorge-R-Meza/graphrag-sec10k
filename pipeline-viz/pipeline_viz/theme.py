"""Chart theme — validated reference palette (dataviz skill), light mode.

Categorical slots are used in FIXED order, never cycled. Selection highlight is
always slot 6 (orange); "everything else" is muted gray. Parse status uses the
reserved status palette and is always paired with a text label, never color
alone. Validated 2026-07-24 on #ffffff: all checks pass (slots 3-5 carry a
contrast WARN -> charts using them must keep direct labels or a table view).
"""

from __future__ import annotations

# Categorical (fixed order — do not re-sort, do not cycle past 8: fold to Other)
CAT = [
    "#2a78d6",  # 1 blue
    "#008300",  # 2 green
    "#e87ba4",  # 3 magenta (sub-3:1 — needs labels)
    "#eda100",  # 4 yellow  (sub-3:1 — needs labels)
    "#1baf7a",  # 5 aqua    (sub-3:1 — needs labels)
    "#eb6834",  # 6 orange
    "#4a3aa7",  # 7 violet
    "#e34948",  # 8 red
]
BLUE = CAT[0]
ORANGE = CAT[5]  # selection highlight everywhere
GRAY = "#898781"  # muted / non-selected marks
LIGHT_GRAY = "#c3c2b7"

# Sequential blue (magnitude); ordinal use starts no lighter than step 250
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281"]
ORDINAL_BLUE = [
    "#86b6ef",
    "#5598e7",
    "#3987e5",
    "#2a78d6",
    "#256abf",
    "#1c5cab",
    "#104281",
]

# Status (reserved; always icon/label + color, never color alone)
STATUS = {
    "good": "#0ca30c",
    "warning": "#fab219",
    "serious": "#ec835a",
    "critical": "#d03b3b",
}
PARSE_STATUS_COLOR = {
    "clean": STATUS["good"],
    "recovered": STATUS["warning"],
    "dropped": STATUS["critical"],
}

# Chrome & ink (light)
SURFACE = "#ffffff"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def plotly_layout(**overrides) -> dict:
    """Recessive chrome: hairline grid, muted axes, no chartjunk."""
    base = {
        "paper_bgcolor": SURFACE,
        "plot_bgcolor": SURFACE,
        "font": {"family": FONT, "color": INK_2, "size": 12},
        "margin": {"l": 10, "r": 10, "t": 30, "b": 10},
        "xaxis": {
            "gridcolor": GRID,
            "zerolinecolor": AXIS,
            "linecolor": AXIS,
            "tickcolor": AXIS,
        },
        "yaxis": {
            "gridcolor": GRID,
            "zerolinecolor": AXIS,
            "linecolor": AXIS,
            "tickcolor": AXIS,
        },
        "hoverlabel": {"font": {"family": FONT, "size": 12}},
        "showlegend": False,
    }
    base.update(overrides)
    return base
