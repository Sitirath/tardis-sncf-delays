"""Leak-free features for h-month-ahead prediction of route delays.

Problem: predict ``avg_delay_all_arrival_min`` of a route (departure, arrival, service) for
month ``t``, using only information available ``h`` months before (``h`` = horizon, 1 or 2):

- past values of the target for the same route (lags >= h, rolling means ending at t-h);
- the calendar month of ``t`` and the service;
- the scheduled journey time of ``t`` (``avg_journey_time_min``, SNCF: "durée moyenne
  prévue du trajet");
- the number of scheduled trains of month ``t-h`` (the same-month value is revised during
  disruptions, so it is not treated as known in advance);
- per-route mean and std of the target, fitted on training rows only by
  :class:`RouteStatsEncoder` (inside a scikit-learn pipeline, so each CV fold refits them).

No other column measured during month ``t`` is used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TARGET = "avg_delay_all_arrival_min"
ROUTE = ["departure_station", "arrival_station", "service"]
ALL_LAGS = (1, 2, 3, 12)
ROLLING_WINDOWS = (3, 6)
CALENDAR_FEATURES = ["avg_journey_time_min", "month_sin", "month_cos", "is_international"]
ROUTE_STATS = ["route_mean_train", "route_std_train"]


def lags_for(horizon: int) -> list[int]:
    """Lags available at a given horizon (a lag k needs k >= horizon)."""
    return [k for k in ALL_LAGS if k >= horizon]


def history_columns(horizon: int) -> list[str]:
    """History features for a horizon; all must be present for a row to be modelled."""
    return [
        *(f"lag_{k}" for k in lags_for(horizon)),
        *(f"rolling_mean_{w}" for w in ROLLING_WINDOWS),
        f"n_scheduled_lag_{horizon}",
    ]


def model_input_columns(horizon: int) -> list[str]:
    """Columns given to the pipeline (route keys are turned into route stats inside it)."""
    return [*ROUTE, *history_columns(horizon), *CALENDAR_FEATURES]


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


def add_history_features(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Add lags, rolling means, scheduled trains at t-h and calendar features.

    Every history feature for month t only uses values up to t-horizon.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    grid = _complete_monthly_grid(df).sort_values([*ROUTE, "month"])
    keys = [grid[c] for c in ROUTE]
    by_route = grid.groupby(keys, sort=False, observed=True)

    for k in lags_for(horizon):
        grid[f"lag_{k}"] = by_route[TARGET].shift(k)
    known = by_route[TARGET].shift(horizon)
    for w in ROLLING_WINDOWS:
        grid[f"rolling_mean_{w}"] = known.groupby(keys, sort=False, observed=True).transform(
            lambda s, w=w: s.rolling(w, min_periods=w).mean()
        )
    grid[f"n_scheduled_lag_{horizon}"] = by_route["n_scheduled"].shift(horizon)

    month_num = grid["month"].dt.month
    grid["month_of_year"] = month_num
    grid["month_sin"] = np.sin(2 * np.pi * month_num / 12)
    grid["month_cos"] = np.cos(2 * np.pi * month_num / 12)
    grid["is_international"] = (grid["service"] == "International").astype(int)

    out = grid[grid["observed"]].drop(columns="observed")
    return out.sort_values(["month", *ROUTE]).reset_index(drop=True)


def complete_rows(df: pd.DataFrame, horizon: int) -> pd.Series:
    """Rows where every history feature of the horizon is present."""
    return df[history_columns(horizon)].notna().all(axis=1)


class RouteStatsEncoder(TransformerMixin, BaseEstimator):
    """Replace the route keys by the route mean and std of the target seen in ``fit``.

    Routes unseen in ``fit`` (or seen once, so without std) get the global training
    mean / std. Used as the first step of a pipeline, so that during cross-validation the
    statistics are computed on the training part of each fold only.
    """

    def fit(self, X: pd.DataFrame, y) -> RouteStatsEncoder:
        y = pd.Series(np.asarray(y, dtype=float), index=X.index)
        g = y.groupby([X[c] for c in ROUTE], observed=True)
        self.stats_ = pd.DataFrame({"route_mean_train": g.mean(), "route_std_train": g.std()})
        self.global_mean_ = float(y.mean())
        self.global_std_ = float(y.std())
        self.feature_names_out_ = [c for c in X.columns if c not in ROUTE] + ROUTE_STATS
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        idx = pd.MultiIndex.from_frame(X[ROUTE])
        stats = self.stats_.reindex(idx)
        out = X.drop(columns=ROUTE).copy()
        out["route_mean_train"] = stats["route_mean_train"].fillna(self.global_mean_).to_numpy()
        out["route_std_train"] = stats["route_std_train"].fillna(self.global_std_).to_numpy()
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)

    def is_seen(self, X: pd.DataFrame) -> np.ndarray:
        """True for rows whose route was present in the fitted data."""
        return pd.MultiIndex.from_frame(X[ROUTE]).isin(self.stats_.index)
