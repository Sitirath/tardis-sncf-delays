"""Leak-free history features (tardis.features) on small hand-built monthly series."""

import numpy as np
import pandas as pd
import pytest

from tardis.features import (
    ROUTE,
    TARGET,
    RouteStatsEncoder,
    add_history_features,
    add_n_circulated,
    complete_rows,
    history_columns,
    lags_for,
)


def route_series(values, start="2020-01", dep="A", arr="B", service="National", months=None):
    """One route with consecutive monthly target values (or the given months)."""
    months = months or list(pd.date_range(start, periods=len(values), freq="MS"))
    n = len(values)
    return pd.DataFrame(
        {
            "month": months,
            "departure_station": [dep] * n,
            "arrival_station": [arr] * n,
            "service": [service] * n,
            TARGET: values,
            "n_scheduled": [100 + i for i in range(n)],
            "n_cancelled": [1] * n,
            "avg_journey_time_min": [120] * n,
        }
    )


def by_month(feats: pd.DataFrame) -> pd.DataFrame:
    return feats.set_index("month")


VALUES = [float(v) for v in range(1, 16)]  # 15 months, target = 1, 2, ..., 15


def test_lag_1_is_the_target_of_the_previous_month():
    feats = by_month(add_history_features(route_series(VALUES), horizon=1))
    for t in range(1, len(VALUES)):
        assert feats[TARGET].iloc[t - 1] == feats["lag_1"].iloc[t]
    assert np.isnan(feats["lag_1"].iloc[0])


def test_lags_2_3_12_point_to_the_right_months():
    feats = by_month(add_history_features(route_series(VALUES), horizon=1))
    row = feats.loc[pd.Timestamp("2021-03-01")]  # 15th month, target 15
    assert row[TARGET] == 15
    assert (row["lag_2"], row["lag_3"], row["lag_12"]) == (13, 12, 3)


def test_no_feature_contains_the_current_target():
    # A spike in the last month must not change any feature of that month.
    base = add_history_features(route_series(VALUES), horizon=1)
    spiked = add_history_features(route_series([*VALUES[:-1], 999.0]), horizon=1)
    cols = history_columns(1)
    pd.testing.assert_frame_equal(base[cols], spiked[cols])


def test_rolling_means_exclude_the_current_month():
    feats = by_month(add_history_features(route_series(VALUES), horizon=1))
    row = feats.loc[pd.Timestamp("2020-07-01")]  # 7th month, target 7
    assert row["rolling_mean_3"] == pytest.approx(np.mean([4, 5, 6]))
    assert row["rolling_mean_6"] == pytest.approx(np.mean([1, 2, 3, 4, 5, 6]))
    first_full = feats["rolling_mean_3"].first_valid_index()
    assert first_full == pd.Timestamp("2020-04-01")  # needs 3 known months before


def test_horizon_2_uses_only_values_up_to_t_minus_2():
    assert lags_for(2) == [2, 3, 12]
    feats = by_month(add_history_features(route_series(VALUES), horizon=2))
    assert "lag_1" not in feats.columns
    row = feats.loc[pd.Timestamp("2020-08-01")]  # target 8
    assert row["lag_2"] == 6
    assert row["rolling_mean_3"] == pytest.approx(np.mean([4, 5, 6]))
    assert row["n_scheduled_lag_2"] == 100 + 5  # n_scheduled of month 6


def test_lags_count_calendar_months_not_rows():
    months = [pd.Timestamp(m) for m in ("2020-01-01", "2020-02-01", "2020-04-01")]
    feats = by_month(add_history_features(route_series([1.0, 2.0, 4.0], months=months), 1))
    april = feats.loc[pd.Timestamp("2020-04-01")]
    assert np.isnan(april["lag_1"])  # March is missing: no value is borrowed from February
    assert april["lag_2"] == 2
    assert len(feats) == 3  # the filler month is not returned


def test_routes_do_not_leak_into_each_other():
    a = route_series([1.0, 2.0, 3.0], dep="A")
    b = route_series([100.0, 200.0, 300.0], dep="C")
    feats = add_history_features(pd.concat([a, b]), horizon=1)
    lag_b = feats[feats["departure_station"] == "C"].set_index("month")["lag_1"]
    assert np.isnan(lag_b.iloc[0])
    assert lag_b.iloc[1:].tolist() == [100.0, 200.0]


def test_calendar_features_and_invalid_horizon():
    feats = add_history_features(route_series(VALUES, service="International"), horizon=1)
    assert (feats["is_international"] == 1).all()
    assert feats["month_sin"].between(-1, 1).all()
    with pytest.raises(ValueError):
        add_history_features(route_series(VALUES), horizon=0)


def test_complete_rows_need_every_history_feature():
    feats = add_history_features(route_series(VALUES), horizon=1)
    complete = complete_rows(feats, 1)
    # lag_12 needs 12 previous months: only months 13, 14, 15 are complete
    assert complete.sum() == 3
    assert feats.loc[complete, TARGET].tolist() == [13.0, 14.0, 15.0]


def test_add_n_circulated():
    df = add_n_circulated(route_series([1.0, 2.0]))
    assert df["n_circulated"].tolist() == [99, 100]


def test_route_stats_encoder_uses_fit_rows_only_and_falls_back_to_global():
    X = pd.DataFrame(
        {
            "departure_station": ["A", "A", "C"],
            "arrival_station": ["B", "B", "D"],
            "service": ["National"] * 3,
            "lag_1": [1.0, 2.0, 3.0],
        }
    )
    y = [2.0, 4.0, 9.0]
    enc = RouteStatsEncoder().fit(X, y)
    new = pd.DataFrame(
        {
            "departure_station": ["A", "Z"],
            "arrival_station": ["B", "Z"],
            "service": ["National", "National"],
            "lag_1": [0.0, 0.0],
        }
    )
    out = enc.transform(new)
    assert not set(ROUTE) & set(out.columns)
    assert out["route_mean_train"].tolist() == pytest.approx([3.0, 5.0])  # Z -> global mean
    assert out["route_std_train"].iloc[0] == pytest.approx(np.std([2, 4], ddof=1))
    assert out["route_std_train"].iloc[1] == pytest.approx(np.std(y, ddof=1))
    assert enc.is_seen(new).tolist() == [True, False]
    assert list(enc.get_feature_names_out()) == ["lag_1", "route_mean_train", "route_std_train"]
