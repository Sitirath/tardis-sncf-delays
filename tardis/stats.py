"""Weighted descriptive statistics shared by the EDA and the dashboard.

Every aggregate is a mean weighted by the number of trains that ran (``n_circulated``),
so that a route-month with 3 trains does not weigh as much as one with 400.
"""

from __future__ import annotations

import pandas as pd

from tardis.features import TARGET

MIN_TRAINS = 30


def add_route_label(df: pd.DataFrame) -> pd.DataFrame:
    """Add a readable ``route`` column: "DEPARTURE → ARRIVAL (service)".

    A route is a departure station, an arrival station and a service (National or
    International): the key of the SNCF dataset and the unit the model predicts.
    """
    df = df.copy()
    df["route"] = (
        df["departure_station"]
        + " → "
        + df["arrival_station"]
        + " ("
        + df["service"].astype(str)
        + ")"
    )
    return df


def weighted_by(df: pd.DataFrame, by) -> pd.DataFrame:
    """Weighted average delay, punctuality and trains run per group."""
    work = df.assign(_delay_x_trains=df[TARGET] * df["n_circulated"])
    g = work.groupby(by, observed=True)[["_delay_x_trains", "n_circulated", "n_late_arrival"]].sum()
    return pd.DataFrame(
        {
            "avg_delay_min": g["_delay_x_trains"] / g["n_circulated"],
            "punctuality": 1 - g["n_late_arrival"] / g["n_circulated"],
            "trains": g["n_circulated"],
        }
    )


def summary(df: pd.DataFrame) -> dict[str, float]:
    """Headline indicators for a (filtered) frame."""
    trains = df["n_circulated"].sum()
    if trains == 0:
        return {"avg_delay_min": float("nan"), "punctuality": float("nan"), "trains": 0}
    return {
        "avg_delay_min": float((df[TARGET] * df["n_circulated"]).sum() / trains),
        "punctuality": float(1 - df["n_late_arrival"].sum() / trains),
        "trains": int(trains),
    }


def route_month_heatmap(
    df: pd.DataFrame, top_n: int = 25, min_trains: int = MIN_TRAINS
) -> pd.DataFrame:
    """Long table route × calendar month of the weighted delay, busiest routes first."""
    robust = df[df["n_circulated"] >= min_trains]
    busiest = robust.groupby("route")["n_circulated"].sum().nlargest(top_n).index
    sub = robust[robust["route"].isin(busiest)]
    out = weighted_by(sub, ["route", sub["month"].dt.month.rename("calendar_month")])
    return out.reset_index()


def route_ranking(
    df: pd.DataFrame, min_trains: int = MIN_TRAINS, min_months: int = 1
) -> pd.DataFrame:
    """Punctuality per route over the frame, on route-months with enough trains."""
    robust = df[df["n_circulated"] >= min_trains]
    ranking = weighted_by(robust, "route")
    ranking["months"] = robust.groupby("route")["month"].nunique()
    ranking = ranking[ranking["months"] >= min_months]
    return ranking.sort_values("punctuality", ascending=False).reset_index()
