"""Compare two scenarios: two routes, or two months of the same route, side by side."""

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
    get_forecast,
    get_replay,
    load_data,
    show_chart,
    source_footer,
    with_key,
)

COLORS = {"A": BURGUNDY, "B": GOLD}

df = with_key(load_data())
last = df["month"].max()

st.title("Compare two scenarios")
st.caption(
    "Choose two routes for the same month, or two months for the same route, to see which "
    "one is expected to be less delayed. Past months (2025–2026) are replayed as they would "
    "have been predicted at the time, and their actual value is shown."
)

c_mode, c_h = st.columns([2, 1])
mode = c_mode.radio("Compare", ("Two routes", "Two months, same route"), horizontal=True)
h = c_h.radio("Horizon", (1, 2), format_func=lambda x: f"{x} month(s) ahead", horizontal=True)


@st.cache_data
def scenario_table(horizon: int) -> pd.DataFrame:
    past = with_key(get_replay(horizon))
    future = with_key(get_forecast(horizon))
    cols = ["key", "month", "complete", "prediction", "lower", "upper"]
    past = past[[*cols, TARGET]].rename(columns={TARGET: "actual"})
    future = future[cols].assign(actual=float("nan"))
    return pd.concat([past, future], ignore_index=True).sort_values(["key", "month"])


table = scenario_table(h)
keys = sorted(table["key"].unique())
months = sorted(table["month"].unique(), reverse=True)
default_a = "PARIS LYON → MARSEILLE ST CHARLES (National)"
default_b = "PARIS LYON → LYON PART DIEU (National)"


def pick(label: str, options: list, default, fmt=str, key=None):
    index = options.index(default) if default in options else 0
    return st.selectbox(label, options, index=index, format_func=fmt, key=key)


if mode == "Two routes":
    month = pick("Month", months, months[0], fmt=fmt_month, key="cmp_month")
    left, right = st.columns(2)
    with left:
        key_a = pick("Scenario A — route", keys, default_a, key="cmp_route_a")
    with right:
        key_b = pick("Scenario B — route", keys, default_b, key="cmp_route_b")
    scenarios = {"A": (key_a, month), "B": (key_b, month)}
else:
    key = pick("Route", keys, default_a, key="cmp_route")
    left, right = st.columns(2)
    with left:
        m_a = pick("Scenario A — month", months, months[0], fmt=fmt_month, key="cmp_month_a")
    with right:
        default_m = pd.Timestamp(m_a) - pd.DateOffset(months=12)
        m_b = pick("Scenario B — month", months, default_m, fmt=fmt_month, key="cmp_month_b")
    scenarios = {"A": (key, m_a), "B": (key, m_b)}

results = {}
for (name, (k, m)), col in zip(scenarios.items(), (left, right), strict=True):
    row = table[(table["key"] == k) & (table["month"] == m)]
    with col:
        st.markdown(f"**Scenario {name}** · {k} · {fmt_month(m)}")
        if row.empty:
            st.warning("No data for this route and month (route not running or no recent data).")
            continue
        r = row.iloc[0]
        if not r["complete"]:
            st.warning(
                "Insufficient history: the model needs the previous months "
                "and the same month last year."
            )
            continue
        st.metric("Predicted average arrival delay", fmt_min(r["prediction"]))
        st.caption(f"80 % interval: {r['lower']:.1f} to {r['upper']:.1f} min")
        if pd.notna(r["actual"]):
            st.caption(f"Actual: **{r['actual']:.1f} min**")
        results[name] = r

if len(results) == 2:
    a, b = results["A"], results["B"]
    diff = a["prediction"] - b["prediction"]
    overlap = not (a["upper"] < b["lower"] or b["upper"] < a["lower"])
    better = "A" if diff < 0 else "B"
    message = f"Scenario **{better}** has the lower predicted delay ({abs(diff):.1f} min less)."
    if overlap:
        st.info(
            message
            + " The two 80 % intervals overlap: the difference is within the model's uncertainty."
        )
    else:
        st.success(message + " The two 80 % intervals do not overlap.")

# ----------------------------------------------------------------------------- history
st.subheader("History and predictions")
same_route = scenarios["A"][0] == scenarios["B"][0]
frames = []
for name, (k, _month) in scenarios.items():
    hist = df[(df["key"] == k) & (df["month"] >= last - pd.DateOffset(months=23))]
    label = k if same_route else f"{name}: {k}"
    frames.append(hist[["month", TARGET]].assign(scenario=label))
    if same_route:
        break
hist = pd.concat(frames)
domain = list(dict.fromkeys(hist["scenario"]))
line_colors = [BLACK] if same_route else [COLORS["A"], COLORS["B"]]
lines = (
    alt.Chart(hist)
    .mark_line(point=True, strokeWidth=1.5)
    .encode(
        x=alt.X("month:T", title="Month"),
        y=alt.Y(f"{TARGET}:Q", title="Avg arrival delay (min)"),
        color=alt.Color(
            "scenario:N",
            legend=None,
            scale=alt.Scale(domain=domain, range=line_colors[: len(domain)]),
        ),
        tooltip=[
            alt.Tooltip("scenario:N", title="Route"),
            alt.Tooltip("month:T", format="%b %Y", title="Month"),
            alt.Tooltip(f"{TARGET}:Q", format=".2f", title="Actual (min)"),
        ],
    )
)
layers = [lines]
if results:
    pts = pd.DataFrame(
        [
            {
                "label": f"Scenario {n}",
                "month": r["month"],
                "prediction": r["prediction"],
                "lower": r["lower"],
                "upper": r["upper"],
            }
            for n, r in results.items()
        ]
    )
    pcolor = alt.Color(
        "label:N",
        legend=None,
        scale=alt.Scale(
            domain=[f"Scenario {n}" for n in results], range=[COLORS[n] for n in results]
        ),
    )
    layers += [
        alt.Chart(pts)
        .mark_rule(strokeWidth=6, opacity=0.5)
        .encode(x="month:T", y="lower:Q", y2="upper:Q", color=pcolor),
        alt.Chart(pts)
        .mark_point(filled=True, size=110, stroke=BLACK, strokeWidth=0.8)
        .encode(
            x="month:T",
            y="prediction:Q",
            color=pcolor,
            tooltip=[
                alt.Tooltip("label:N", title="Scenario"),
                alt.Tooltip("prediction:Q", format=".2f", title="Prediction (min)"),
                alt.Tooltip("lower:Q", format=".2f", title="80 % low"),
                alt.Tooltip("upper:Q", format=".2f", title="80 % high"),
            ],
        ),
    ]
show_chart(alt.layer(*layers).resolve_scale(color="independent").properties(height=320))
if same_route:
    st.caption(
        "Black line: actual monthly delays of the route (last 24 months) · "
        "burgundy dot: scenario A · gold dot: scenario B · bars: 80 % intervals."
    )
else:
    st.caption(
        "Burgundy: scenario A · gold: scenario B. Lines: actual monthly delays "
        "(last 24 months) · dots and bars: predictions with 80 % intervals."
    )

source_footer()
