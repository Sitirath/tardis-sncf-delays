"""Leak-free features for one-month-ahead prediction of route delays.

Problem: predict ``avg_delay_all_arrival_min`` of a route (departure, arrival, service) for
month ``t`` using only information available before ``t``:

- past values of the target for the same route (lags and rolling means, all ending at t-1);
- the calendar month of ``t`` and the service;
- the scheduled journey time of ``t`` (``avg_journey_time_min``, "durée moyenne prévue");
- the number of scheduled trains of the *previous* month (the same-month value is revised
  during disruptions, so it is not treated as known in advance);
- per-route statistics, which must be fitted on the training period only
  (:func:`fit_route_stats` / :func:`add_route_stats`).

No other column measured during month ``t`` is used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "avg_delay_all_arrival_min"
ROUTE = ["departure_station", "arrival_station", "service"]
LAGS = (1, 2, 3, 12)
ROLLING_WINDOWS = (3, 6)

NUMERIC_FEATURES = [
    *(f"lag_{k}" for k in LAGS),
    *(f"rolling_mean_{w}" for w in ROLLING_WINDOWS),
    "n_scheduled_lag_1",
    "avg_journey_time_min",
    "month_sin",
    "month_cos",
    "is_international",
    "route_mean_train",
    "route_std_train",
]


def add_n_circulated(df: pd.DataFrame) -> pd.DataFrame:
    """Trains that actually ran: scheduled minus cancelled (used for weights, not as input)."""
    df = df.copy()
    df["n_circulated"] = df["n_scheduled"] - df["n_cancelled"]
    return df


def _complete_monthly_grid(df: pd.DataFrame) -> pd.DataFrame:
    """One row per route and calendar month between its first and last observation.

    Missing months get NaN values, so that a lag of k always means "k calendar months
    earlier" and never "k rows earlier".
    """
    parts = []
    for route, g in df.groupby(ROUTE, sort=False, observed=True):
        months = pd.date_range(g["month"].min(), g["month"].max(), freq="MS")
        full = g.set_index("month").reindex(months)
        full.index.name = "month"
        full[ROUTE] = list(route)
        full["observed"] = full.index.isin(g["month"])
        parts.append(full.reset_index())
    return pd.concat(parts, ignore_index=True)


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lags, rolling means, previous scheduled trains and calendar features.

    Every history feature for month t only uses values up to t-1.
    """
    grid = _complete_monthly_grid(df).sort_values([*ROUTE, "month"])
    by_route = grid.groupby(ROUTE, sort=False, observed=True)

    for k in LAGS:
        grid[f"lag_{k}"] = by_route[TARGET].shift(k)
    past = by_route[TARGET].shift(1)
    for w in ROLLING_WINDOWS:
        grid[f"rolling_mean_{w}"] = past.groupby(
            [grid[c] for c in ROUTE], sort=False, observed=True
        ).transform(lambda s, w=w: s.rolling(w, min_periods=w).mean())
    grid["n_scheduled_lag_1"] = by_route["n_scheduled"].shift(1)

    month_num = grid["month"].dt.month
    grid["month_of_year"] = month_num
    grid["month_sin"] = np.sin(2 * np.pi * month_num / 12)
    grid["month_cos"] = np.cos(2 * np.pi * month_num / 12)
    grid["is_international"] = (grid["service"] == "International").astype(int)

    out = grid[grid["observed"]].drop(columns="observed")
    return out.sort_values(["month", *ROUTE]).reset_index(drop=True)


def fit_route_stats(train: pd.DataFrame) -> pd.DataFrame:
    """Per-route mean and std of the target, computed on the training rows only."""
    stats = train.groupby(ROUTE, observed=True)[TARGET].agg(
        route_mean_train="mean", route_std_train="std"
    )
    return stats.reset_index()


def add_route_stats(df: pd.DataFrame, stats: pd.DataFrame, fallback: pd.Series) -> pd.DataFrame:
    """Join training-period route statistics; unseen routes get the training fallback."""
    out = df.drop(columns=["route_mean_train", "route_std_train"], errors="ignore")
    out = out.merge(stats, on=ROUTE, how="left")
    return out.fillna({"route_mean_train": fallback["mean"], "route_std_train": fallback["std"]})
