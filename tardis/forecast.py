"""Use the trained bundle: future forecasts, replay of past months and 80 % intervals.

The bundle (``model.joblib``) holds one pipeline per horizon. A horizon-h model predicts
month ``t`` from history known up to ``t-h``:

- with data up to month ``L`` (the last month of the dataset), the 1-month model forecasts
  ``L+1`` and the 2-month model forecasts ``L+2``;
- in "replay" mode, past months are predicted exactly as they would have been at the time.

For a future month the scheduled journey time is unknown, so the last observed value of the
route is used (it changes little from month to month).
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from tardis.features import (
    ROUTE,
    TARGET,
    add_history_features,
    complete_rows,
    history_columns,
)

MODEL_PATH = Path("model.joblib")


def load_bundle(path: Path = MODEL_PATH) -> dict:
    return joblib.load(path)


def predict_with_interval(entry: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Point prediction and conformal interval for complete feature rows."""
    pipeline = entry["pipeline"]
    pred = pipeline.predict(X[entry["input_columns"]])
    params = entry["interval"]
    if params["method"] == "normalized":
        encoder = pipeline.named_steps["route_stats"]
        sigma = np.maximum(
            encoder.transform(X[entry["input_columns"]])["route_std_train"].to_numpy(),
            params["sigma_floor"],
        )
        half = params["q"] * sigma
    else:
        half = np.full(len(X), params["q"])
    return pd.DataFrame(
        {"prediction": pred, "lower": pred - half, "upper": pred + half}, index=X.index
    )


def last_month(df: pd.DataFrame) -> pd.Timestamp:
    return df["month"].max()


def active_routes(df: pd.DataFrame) -> pd.DataFrame:
    """Routes observed in the last month of the dataset (the only ones we can forecast)."""
    return df.loc[df["month"] == last_month(df), ROUTE].drop_duplicates().reset_index(drop=True)


def future_features(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Feature rows for month L+horizon of every active route, with a ``complete`` flag."""
    target_month = last_month(df) + pd.DateOffset(months=horizon)
    last_rows = df[df["month"] == last_month(df)]
    future = last_rows[[*ROUTE, "avg_journey_time_min"]].copy()
    future["month"] = target_month
    extended = pd.concat([df, future], ignore_index=True)
    feats = add_history_features(extended, horizon)
    out = feats[feats["month"] == target_month].copy()
    out["complete"] = complete_rows(out, horizon)
    return out.reset_index(drop=True)


def forecast(df: pd.DataFrame, bundle: dict, horizon: int) -> pd.DataFrame:
    """Forecast of month L+horizon for every active route (NaN when history is missing)."""
    feats = future_features(df, horizon)
    entry = bundle["horizons"][horizon]
    ok = feats["complete"]
    preds = predict_with_interval(entry, feats[ok])
    return feats.join(preds)


def replay(df: pd.DataFrame, bundle: dict, horizon: int, start: str = "2025-01-01") -> pd.DataFrame:
    """Predictions for past months from ``start`` on, as they would have been made then."""
    feats = add_history_features(df, horizon)
    feats = feats[feats["month"] >= start].copy()
    feats["complete"] = complete_rows(feats, horizon)
    entry = bundle["horizons"][horizon]
    preds = predict_with_interval(entry, feats[feats["complete"]])
    return feats.join(preds).reset_index(drop=True)


def missing_history(row: pd.Series, horizon: int) -> list[str]:
    """History features that are missing for a row (why no forecast is possible)."""
    return [c for c in history_columns(horizon) if pd.isna(row[c])]


def seen_in_training(bundle: dict, horizon: int, rows: pd.DataFrame) -> np.ndarray:
    """True for rows whose route existed in the training period (2018–2023)."""
    encoder = bundle["horizons"][horizon]["pipeline"].named_steps["route_stats"]
    return encoder.is_seen(rows)


def route_stats_for(bundle: dict, horizon: int, row: pd.DataFrame) -> dict[str, float]:
    """Training-period route mean / std used by the model for this route."""
    entry = bundle["horizons"][horizon]
    encoded = entry["pipeline"].named_steps["route_stats"].transform(row[entry["input_columns"]])
    return {k: float(encoded[k].iloc[0]) for k in ("route_mean_train", "route_std_train")}


__all__ = [
    "TARGET",
    "active_routes",
    "forecast",
    "future_features",
    "last_month",
    "load_bundle",
    "missing_history",
    "predict_with_interval",
    "replay",
    "route_stats_for",
    "seen_in_training",
]
