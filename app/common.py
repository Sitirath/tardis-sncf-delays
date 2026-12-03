"""Shared helpers for the dashboard: paths, cached loaders, Altair theme, formatting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tardis.cleaning import CLEAN_PATH, RAW_PATH, REPORT_PATH  # noqa: E402
from tardis.data import LICENSE, LICENSE_URL, SOURCE_URL, ensure_clean_data  # noqa: E402
from tardis.features import ROUTE, TARGET, add_n_circulated  # noqa: E402
from tardis.forecast import forecast, load_bundle, replay  # noqa: E402
from tardis.stats import add_route_label  # noqa: E402
from tardis.style import BLACK, BURGUNDY, CATEGORICAL, GOLD, GREY, IVORY  # noqa: E402

MODEL_FILE = ROOT / "model.joblib"
METRICS_FILE = ROOT / "results" / "metrics.json"
GRID = "#DDD2C0"
HEAT_RANGE = [IVORY, GOLD, BURGUNDY, BLACK]

__all__ = [
    "BLACK",
    "BURGUNDY",
    "GOLD",
    "GREY",
    "HEAT_RANGE",
    "IVORY",
    "LICENSE",
    "LICENSE_URL",
    "ROUTE",
    "SOURCE_URL",
    "TARGET",
]


@alt.theme.register("tardis", enable=True)
def tardis_theme() -> alt.theme.ThemeConfig:
    """Altair theme built from tardis/style.py (uses the non-deprecated alt.theme API)."""
    return alt.theme.ThemeConfig(
        {
            "config": {
                "background": IVORY,
                "view": {"stroke": None},
                "font": "sans-serif",
                "axis": {
                    "labelColor": BLACK,
                    "titleColor": BLACK,
                    "gridColor": GRID,
                    "domainColor": BLACK,
                    "tickColor": BLACK,
                    "labelFontSize": 11,
                    "titleFontSize": 12,
                },
                "legend": {"labelColor": BLACK, "titleColor": BLACK, "orient": "bottom"},
                "title": {"color": BLACK, "fontSize": 14, "anchor": "start"},
                "range": {"category": CATEGORICAL},
            }
        }
    )


# --------------------------------------------------------------------------- loaders


@st.cache_data(show_spinner="Preparing SNCF data (download and cleaning on first run)…")
def load_data() -> pd.DataFrame:
    """Clean dataset; downloaded and cleaned automatically if data/processed is missing."""
    path = ensure_clean_data(ROOT / RAW_PATH, ROOT / CLEAN_PATH, ROOT / REPORT_PATH)
    df = pd.read_csv(path, parse_dates=["month"])
    return add_route_label(add_n_circulated(df))


@st.cache_resource(show_spinner="Loading the model…")
def load_model() -> dict:
    return load_bundle(MODEL_FILE)


@st.cache_data
def load_metrics() -> dict:
    return json.loads(METRICS_FILE.read_text())


@st.cache_data
def load_cleaning_report() -> dict | None:
    path = ROOT / REPORT_PATH
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_data(show_spinner="Computing forecasts…")
def get_forecast(horizon: int) -> pd.DataFrame:
    return add_route_label(forecast(load_data(), load_model(), horizon))


@st.cache_data(show_spinner="Replaying past predictions…")
def get_replay(horizon: int) -> pd.DataFrame:
    return add_route_label(replay(load_data(), load_model(), horizon))


# --------------------------------------------------------------------------- helpers


def route_key(row) -> str:
    """Label used in selectors: "DEPARTURE → ARRIVAL (service)"."""
    return f"{row['departure_station']} → {row['arrival_station']} ({row['service']})"


def with_key(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["key"] = df["route"]  # "DEPARTURE → ARRIVAL (service)", see add_route_label
    return df


def fmt_min(x: float) -> str:
    return "–" if pd.isna(x) else f"{x:.1f} min"


def fmt_pct(x: float, digits: int = 1) -> str:
    return "–" if pd.isna(x) else f"{100 * x:.{digits}f} %"


def fmt_month(ts) -> str:
    return pd.Timestamp(ts).strftime("%b %Y")


def show_chart(chart: alt.Chart) -> None:
    """Render with the Altair theme above (not Streamlit's), full container width."""
    st.altair_chart(chart, theme=None, width="stretch")


def source_footer() -> None:
    st.caption(
        f"Data: [SNCF Voyageurs — « Régularité mensuelle TGV par liaisons »]({SOURCE_URL}), "
        f"licensed under the [{LICENSE}]({LICENSE_URL}). "
        "Averages over routes are not the official SNCF regularity."
    )
