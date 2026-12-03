"""The saved model replayed on the test period reproduces results/metrics.json.

Needs the clean dataset: it is downloaded and cleaned on first use
(tardis.data.ensure_clean_data), as the dashboard does.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tardis.cleaning import CLEAN_PATH, RAW_PATH, REPORT_PATH
from tardis.data import ensure_clean_data
from tardis.features import TARGET, add_n_circulated
from tardis.forecast import forecast, load_bundle, missing_history, replay
from tardis.stats import summary, weighted_by

ROOT = Path(__file__).resolve().parents[1]
METRICS = json.loads((ROOT / "results/metrics.json").read_text())
HORIZON_KEYS = {1: "1_month_ahead", 2: "2_month_ahead"}


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    path = ensure_clean_data(ROOT / RAW_PATH, ROOT / CLEAN_PATH, ROOT / REPORT_PATH)
    return add_n_circulated(pd.read_csv(path, parse_dates=["month"]))


@pytest.fixture(scope="module")
def bundle() -> dict:
    return load_bundle(ROOT / "model.joblib")


@pytest.mark.parametrize("horizon", [1, 2])
def test_replay_reproduces_test_metrics(data, bundle, horizon):
    start, end = METRICS["splits"]["test"]
    rep = replay(data, bundle, horizon, start=f"{start}-01")
    rep = rep[rep["complete"] & (rep["month"] <= pd.Timestamp(f"{end}-01"))]
    expected = METRICS["horizons"][HORIZON_KEYS[horizon]]["test"]
    point = expected["point"]["selected_model"]["all_rows"]
    interval = expected["interval"]["all_rows"]

    err = rep["prediction"] - rep[TARGET]
    covered = rep[TARGET].between(rep["lower"], rep["upper"])
    assert len(rep) == point["n"]
    assert round(float(err.abs().mean()), 4) == point["mae"]
    assert round(float(np.sqrt((err**2).mean())), 4) == point["rmse"]
    assert round(float(covered.mean()), 4) == interval["coverage"]


@pytest.mark.parametrize("horizon", [1, 2])
def test_forecast_targets_the_months_after_the_data(data, bundle, horizon):
    fc = forecast(data, bundle, horizon)
    target = data["month"].max() + pd.DateOffset(months=horizon)
    assert (fc["month"] == target).all()
    ok = fc["complete"]
    assert ok.any()
    assert (fc.loc[ok, "lower"] <= fc.loc[ok, "prediction"]).all()
    assert (fc.loc[ok, "prediction"] <= fc.loc[ok, "upper"]).all()
    assert fc.loc[~ok, "prediction"].isna().all()
    for _, row in fc[~ok].iterrows():
        assert missing_history(row, horizon)  # every missing forecast has a reason


def test_weighted_statistics_on_a_small_frame():
    df = pd.DataFrame(
        {
            "route": ["R", "R", "S"],
            TARGET: [2.0, 10.0, 4.0],
            "n_circulated": [300, 100, 100],
            "n_late_arrival": [30, 50, 10],
        }
    )
    out = weighted_by(df, "route")
    assert out.loc["R", "avg_delay_min"] == pytest.approx((2 * 300 + 10 * 100) / 400)
    assert out.loc["R", "punctuality"] == pytest.approx(1 - 80 / 400)
    s = summary(df)
    assert s["trains"] == 500
    assert s["avg_delay_min"] == pytest.approx((600 + 1000 + 400) / 500)
    assert s["punctuality"] == pytest.approx(1 - 90 / 500)
