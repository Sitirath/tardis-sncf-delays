"""Forecast: next months for one route, explanation, and replay of 2025–2026."""

import altair as alt
import pandas as pd
import streamlit as st
from common import (
    BLACK,
    BURGUNDY,
    GOLD,
    TARGET,
    fmt_min,
    fmt_month,
    fmt_pct,
    get_forecast,
    get_replay,
    load_data,
    load_metrics,
    load_model,
    show_chart,
    source_footer,
    with_key,
)

from tardis.features import history_columns
from tardis.forecast import missing_history, route_stats_for, seen_in_training

FEATURE_LABELS = {
    "lag_1": "Delay 1 month before",
    "lag_2": "Delay 2 months before",
    "lag_3": "Delay 3 months before",
    "lag_12": "Delay same month last year",
    "rolling_mean_3": "Mean of the last 3 known months",
    "rolling_mean_6": "Mean of the last 6 known months",
    "n_scheduled_lag_1": "Scheduled trains, last known month",
    "n_scheduled_lag_2": "Scheduled trains, last known month",
    "avg_journey_time_min": "Scheduled journey time (min)",
    "month_sin": "Calendar month (seasonality)",
    "month_cos": "Calendar month (seasonality)",
    "is_international": "Service (National / International)",
    "route (train mean / std)": "Route: its usual level (2018–2023)",
}

df = with_key(load_data())
bundle = load_model()
metrics = load_metrics()
forecasts = {h: with_key(get_forecast(h)) for h in (1, 2)}
replays = {h: with_key(get_replay(h)) for h in (1, 2)}
last = df["month"].max()

st.title("Forecast for a route")
st.caption(
    f"Latest data: {fmt_month(last)}. The 1-month model forecasts "
    f"{fmt_month(last + pd.DateOffset(months=1))}; the 2-month model forecasts "
    f"{fmt_month(last + pd.DateOffset(months=2))}. Intervals are 80 % conformal intervals."
)

recent_keys = sorted(df.loc[df["month"] >= "2025-01-01", "key"].unique())
default = "PARIS LYON → MARSEILLE ST CHARLES (National)"
key = st.selectbox(
    "Route",
    recent_keys,
    index=recent_keys.index(default) if default in recent_keys else 0,
    key="forecast_route",
)
history = df[df["key"] == key].sort_values("month")
if not seen_in_training(bundle, 1, history.tail(1)).all():
    st.warning(
        f"This route did not run during the training years ({metrics['splits']['train'][0]} → "
        f"{metrics['splits']['train'][1]}). The model replaces its usual level by the average of "
        "all routes, and the reliability of its interval could not be measured on such routes."
    )

tab_next, tab_replay = st.tabs(["Next months", "Replay 2025–2026"])

# ----------------------------------------------------------------------------- next months
with tab_next:
    cols = st.columns(2)
    points = []
    for col, h in zip(cols, (1, 2), strict=True):
        f = forecasts[h]
        row = f[f["key"] == key]
        target_month = last + pd.DateOffset(months=h)
        with col:
            st.markdown(f"**{fmt_month(target_month)}** · {h} month(s) ahead")
            if row.empty:
                st.warning(
                    f"No forecast: this route has no data for {fmt_month(last)}, "
                    "so its recent history is unknown."
                )
                continue
            r = row.iloc[0]
            if not r["complete"]:
                missing = ", ".join(FEATURE_LABELS.get(c, c) for c in missing_history(r, h))
                st.warning(f"Insufficient history for this horizon (missing: {missing}).")
                continue
            st.metric("Predicted average arrival delay", fmt_min(r["prediction"]))
            st.caption(f"80 % interval: {r['lower']:.1f} to {r['upper']:.1f} min")
            points.append(
                {
                    "month": target_month,
                    "prediction": r["prediction"],
                    "lower": r["lower"],
                    "upper": r["upper"],
                    "horizon": f"{h} month(s) ahead",
                }
            )

    recent = history[history["month"] >= last - pd.DateOffset(months=23)]
    actual = (
        alt.Chart(recent)
        .mark_line(color=BLACK, point=alt.OverlayMarkDef(color=BLACK))
        .encode(
            x=alt.X("month:T", title="Month"),
            y=alt.Y(f"{TARGET}:Q", title="Avg arrival delay (min)"),
            tooltip=[
                alt.Tooltip("month:T", format="%b %Y", title="Month"),
                alt.Tooltip(f"{TARGET}:Q", format=".2f", title="Actual (min)"),
                alt.Tooltip("n_circulated:Q", title="Trains run"),
            ],
        )
    )
    layers = [actual]
    if points:
        pts = pd.DataFrame(points)
        layers += [
            alt.Chart(pts)
            .mark_rule(color=GOLD, strokeWidth=6)
            .encode(x="month:T", y="lower:Q", y2="upper:Q"),
            alt.Chart(pts)
            .mark_point(color=BURGUNDY, filled=True, size=90)
            .encode(
                x="month:T",
                y="prediction:Q",
                tooltip=[
                    alt.Tooltip("horizon:N", title="Model"),
                    alt.Tooltip("prediction:Q", format=".2f", title="Prediction (min)"),
                    alt.Tooltip("lower:Q", format=".2f", title="80 % low"),
                    alt.Tooltip("upper:Q", format=".2f", title="80 % high"),
                ],
            ),
        ]
    show_chart(alt.layer(*layers).properties(height=300))
    st.caption("Black: actual (last 24 months) · burgundy: forecast · gold: 80 % interval.")

    # ------------------------------------------------------------------------- explanation
    st.subheader("Why this prediction?")
    h = st.radio(
        "Explain the model",
        (1, 2),
        format_func=lambda x: f"{x} month(s) ahead",
        horizontal=True,
        key="explain_h",
    )
    row = forecasts[h][forecasts[h]["key"] == key]
    if row.empty or not row.iloc[0]["complete"]:
        st.info("No forecast to explain for this horizon.")
    else:
        r = row.iloc[0]
        stats = route_stats_for(bundle, h, row)
        st.markdown(
            "The model starts from this route's usual level — "
            f"**{stats['route_mean_train']:.1f} min** "
            f"on average over 2018–2023 (std {stats['route_std_train']:.1f} min) — and adjusts it "
            f"with the recent months and the season. Prediction: **{r['prediction']:.1f} min**."
        )
        values = [
            {"Input": FEATURE_LABELS.get(c, c), "Value used": round(float(r[c]), 2)}
            for c in history_columns(h)
        ]
        values.append(
            {
                "Input": FEATURE_LABELS["avg_journey_time_min"],
                "Value used": round(float(r["avg_journey_time_min"]), 2),
            }
        )
        values.append(
            {
                "Input": "Route usual level, 2018–2023 (min)",
                "Value used": round(stats["route_mean_train"], 2),
            }
        )
        st.dataframe(pd.DataFrame(values), hide_index=True, width="stretch")
        st.caption(
            "Delays are in minutes. For a future month the scheduled journey time is unknown, "
            "so the last observed value is used."
        )

        imp = pd.DataFrame(
            metrics["horizons"][f"{h}_month_ahead"]["permutation_importance_validation"]
        )
        imp["label"] = imp["feature"].map(lambda c: FEATURE_LABELS.get(c, c))
        imp = imp.groupby("label", as_index=False)["mae_increase"].sum()
        imp = imp.sort_values("mae_increase", ascending=False).head(6)
        bars = (
            alt.Chart(imp)
            .mark_bar(color=BURGUNDY)
            .encode(
                x=alt.X("mae_increase:Q", title="Error added when shuffled (min of MAE)"),
                y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
                tooltip=[alt.Tooltip("mae_increase:Q", format=".3f", title="MAE increase")],
            )
            .properties(height=200, title="What the model relies on most")
        )
        show_chart(bars)
        st.caption(
            "All routes, validation year 2024. "
            "Permutation importance: how much the validation error grows "
            "when an input is shuffled. "
            "It describes the model in general, not this single prediction, and is not causal."
        )

# ----------------------------------------------------------------------------- replay
with tab_replay:
    h = st.radio(
        "Horizon",
        (1, 2),
        format_func=lambda x: f"{x} month(s) ahead",
        horizontal=True,
        key="replay_h",
    )
    rep = replays[h][replays[h]["key"] == key].sort_values("month")
    done = rep[rep["complete"]]
    skipped = rep[~rep["complete"]]
    if done.empty:
        st.warning(
            "Insufficient history: this route has no month in 2025–2026 with every required "
            "past value (lags up to 12 months), so the model could not have predicted it."
        )
    else:
        inside = ((done[TARGET] >= done["lower"]) & (done[TARGET] <= done["upper"])).mean()
        mae = (done[TARGET] - done["prediction"]).abs().mean()
        c1, c2 = st.columns(2)
        c1.metric("Mean absolute error on this route", fmt_min(mae))
        c2.metric("Actual inside the 80 % interval", fmt_pct(inside, 0), help=f"{len(done)} months")
        base = alt.Chart(done).encode(x=alt.X("month:T", title="Month"))
        band = base.mark_area(color=GOLD, opacity=0.45).encode(
            y=alt.Y("lower:Q", title="Avg arrival delay (min)"), y2="upper:Q"
        )
        pred = base.mark_line(color=BURGUNDY, strokeWidth=3).encode(y="prediction:Q")
        act = base.mark_line(color=BLACK, point=alt.OverlayMarkDef(color=BLACK)).encode(
            y=f"{TARGET}:Q",
            tooltip=[
                alt.Tooltip("month:T", format="%b %Y", title="Month"),
                alt.Tooltip(f"{TARGET}:Q", format=".2f", title="Actual (min)"),
                alt.Tooltip("prediction:Q", format=".2f", title="Predicted (min)"),
                alt.Tooltip("lower:Q", format=".2f", title="80 % low"),
                alt.Tooltip("upper:Q", format=".2f", title="80 % high"),
            ],
        )
        show_chart(alt.layer(band, pred, act).properties(height=320))
        st.caption(
            "Each month is predicted with the data available at the time "
            f"({h} month(s) before). Black: actual · burgundy: predicted · gold: 80 % interval."
        )
    if not skipped.empty:
        months = ", ".join(fmt_month(m) for m in skipped["month"])
        st.info(f"Insufficient history, no prediction for: {months}.")

source_footer()
