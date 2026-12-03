"""Overview: headline indicators, trend, seasonality heatmap and route ranking."""

import math

import altair as alt
import pandas as pd
import streamlit as st
from common import (
    BLACK,
    BURGUNDY,
    GOLD,
    GREY,
    HEAT_RANGE,
    fmt_min,
    fmt_pct,
    load_data,
    show_chart,
    source_footer,
)

from tardis.stats import MIN_TRAINS, route_month_heatmap, route_ranking, summary, weighted_by

df = load_data()

st.title("TGV delays by route, 2018–2026")
st.caption(
    "Monthly SNCF data per TGV route. Every figure is weighted by the number of trains that "
    "actually ran, so that a route-month with few trains does not distort the averages."
)

# ----------------------------------------------------------------------------- filters
years = sorted(df["month"].dt.year.unique())
with st.sidebar:
    st.header("Filters")
    year_range = st.select_slider(
        "Years", options=years, value=(years[0], years[-1]), key="overview_years"
    )
    services = st.multiselect(
        "Service",
        sorted(df["service"].unique()),
        default=sorted(df["service"].unique()),
        key="overview_services",
    )
    routes = st.multiselect(
        "Routes (optional)",
        sorted(df["route"].unique()),
        key="overview_routes",
        help="Leave empty to include every route.",
    )

mask = df["month"].dt.year.between(*year_range) & df["service"].isin(services)
if routes:
    mask &= df["route"].isin(routes)
view = df[mask]

if view.empty:
    st.warning("No data for these filters.")
    st.stop()

last = df["month"].max()
period = f"{view['month'].min():%b %Y} – {view['month'].max():%b %Y}"
if view["month"].max() == last and last.month != 12:
    period += f" ({last.year} is partial: data up to {last:%B})"

# ----------------------------------------------------------------------------- KPIs
kpi = summary(view)
c1, c2, c3 = st.columns(3)
c1.metric("Average arrival delay", fmt_min(kpi["avg_delay_min"]), help="All trains, weighted.")
c2.metric("Trains run", f"{kpi['trains']:,}".replace(",", " "))
c3.metric(
    "Punctuality",
    fmt_pct(kpi["punctuality"]),
    help="Share of trains on time at arrival (SNCF threshold: 5, 10 or 15 min by trip length).",
)
st.caption(f"Period: {period} · {view['route'].nunique()} routes · {len(view):,} route-months")

# ----------------------------------------------------------------------------- trend
st.subheader("Average arrival delay over time")
monthly = weighted_by(view, "month").reset_index()
monthly["rolling_12"] = monthly["avg_delay_min"].rolling(12, min_periods=12).mean()
base = alt.Chart(monthly).encode(x=alt.X("month:T", title="Month"))
line = base.mark_line(color=GREY, strokeWidth=1).encode(
    y=alt.Y("avg_delay_min:Q", title="Avg arrival delay (min)"),
    tooltip=[
        alt.Tooltip("month:T", title="Month", format="%b %Y"),
        alt.Tooltip("avg_delay_min:Q", title="Avg delay (min)", format=".2f"),
        alt.Tooltip("trains:Q", title="Trains run", format=","),
    ],
)
rolling = base.mark_line(color=BURGUNDY, strokeWidth=3).encode(y="rolling_12:Q")
lockdown = (
    alt.Chart(pd.DataFrame({"start": ["2020-03-01"], "end": ["2020-05-31"]}))
    .mark_rect(color=GOLD, opacity=0.35)
    .encode(x="start:T", x2="end:T")
)
layers = [line, rolling]
if view["month"].min() <= pd.Timestamp("2020-05-31") <= view["month"].max():
    layers.insert(0, lockdown)
show_chart(alt.layer(*layers).properties(height=320))
st.caption(
    "Grey: monthly value · burgundy: 12-month rolling mean · gold band: first COVID-19 "
    "lockdown (March–May 2020)."
)

trains = (
    alt.Chart(monthly)
    .mark_bar(color=BLACK)
    .encode(
        x=alt.X("month:T", title="Month"),
        y=alt.Y("trains:Q", title="Trains run"),
        tooltip=[
            alt.Tooltip("month:T", format="%b %Y", title="Month"),
            alt.Tooltip("trains:Q", format=",", title="Trains run"),
        ],
    )
    .properties(height=140)
)
show_chart(trains)

# ----------------------------------------------------------------------------- heatmap
st.subheader("Seasonality: route × calendar month")
heat = route_month_heatmap(view)
if heat.empty:
    st.info(f"No route-month with at least {MIN_TRAINS} trains for these filters.")
else:
    order = heat.groupby("route")["avg_delay_min"].mean().sort_values(ascending=False).index
    n_routes = len(order)
    chart = (
        alt.Chart(heat)
        .mark_rect()
        .encode(
            x=alt.X("calendar_month:O", title="Calendar month"),
            y=alt.Y("route:N", sort=list(order), title=None, axis=alt.Axis(labelLimit=340)),
            color=alt.Color(
                "avg_delay_min:Q",
                title="Avg delay (min)",
                scale=alt.Scale(range=HEAT_RANGE),
            ),
            tooltip=[
                alt.Tooltip("route:N", title="Route"),
                alt.Tooltip("calendar_month:O", title="Month"),
                alt.Tooltip("avg_delay_min:Q", title="Avg delay (min)", format=".2f"),
                alt.Tooltip("trains:Q", title="Trains run", format=","),
            ],
        )
        .properties(height=max(200, 18 * n_routes))
    )
    show_chart(chart)
    st.caption(
        f"{n_routes} busiest routes of the selection; route-months with fewer than "
        f"{MIN_TRAINS} trains are excluded. Darker = longer delays."
    )

# ----------------------------------------------------------------------------- ranking
st.subheader("Most and least punctual routes")
n_months = view["month"].nunique()
min_months = max(1, math.ceil(n_months / 2))
ranking = route_ranking(view, min_months=min_months)
if ranking.empty:
    st.info("Not enough data to rank routes for these filters.")
else:
    top_n = min(10, len(ranking))
    best = ranking.head(top_n).assign(group="Most punctual")
    worst = ranking.tail(top_n).assign(group="Least punctual")
    tooltip = [
        alt.Tooltip("route:N", title="Route"),
        alt.Tooltip("punctuality:Q", title="Punctuality", format=".1%"),
        alt.Tooltip("avg_delay_min:Q", title="Avg delay (min)", format=".2f"),
        alt.Tooltip("months:Q", title="Months"),
    ]
    for frame, color, title, ascending in (
        (best, GOLD, f"{top_n} most punctual routes", False),
        (worst, BURGUNDY, f"{top_n} least punctual routes", True),
    ):
        order = frame.sort_values("punctuality", ascending=ascending)["route"].tolist()
        bars = (
            alt.Chart(frame)
            .mark_bar(color=color)
            .encode(
                x=alt.X(
                    "punctuality:Q",
                    title="Trains on time at arrival",
                    axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, 1]),
                ),
                y=alt.Y("route:N", sort=order, title=None, axis=alt.Axis(labelLimit=340)),
                tooltip=tooltip,
            )
            .properties(title=title, height=24 * top_n)
        )
        show_chart(bars)
        if ascending and frame["route"].str.contains("ITALIE").any():
            st.caption("ITALIE is a grouped label in the SNCF source, not a station.")
    st.caption(
        f"Routes with at least {min_months} month(s) of ≥ {MIN_TRAINS} trains in the selection "
        f"({len(ranking)} routes ranked)."
    )

source_footer()
