"""Shared visual identity: palette and matplotlib defaults."""

from __future__ import annotations

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

BLACK = "#1A1A1A"
BURGUNDY = "#5C101F"
GOLD = "#C8A96A"
IVORY = "#F4ECDF"
GREY = "#8C8378"

# Sequential map for "more delay = darker": ivory -> gold -> burgundy -> black.
DELAY_CMAP = LinearSegmentedColormap.from_list("tardis_delay", [IVORY, GOLD, BURGUNDY, BLACK])
# Categorical order used for series (e.g. National / International, causes).
CATEGORICAL = [BURGUNDY, GOLD, BLACK, GREY, "#A3485A", "#E2D3B0"]


def apply_style() -> None:
    """Apply the Tardis matplotlib defaults."""
    mpl.rcParams.update(
        {
            "figure.facecolor": IVORY,
            "axes.facecolor": IVORY,
            "savefig.facecolor": IVORY,
            "axes.edgecolor": BLACK,
            "axes.labelcolor": BLACK,
            "axes.titlecolor": BLACK,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#DDD2C0",
            "grid.linewidth": 0.6,
            "axes.prop_cycle": mpl.cycler(color=CATEGORICAL),
            "xtick.color": BLACK,
            "ytick.color": BLACK,
            "text.color": BLACK,
            "legend.frameon": False,
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )
