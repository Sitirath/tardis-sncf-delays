"""Map: TGV routes between placed stations, coloured by weighted average delay."""

import calendar

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import BLACK, GREY, HEAT_RANGE, ROOT, fmt_min, load_data, source_footer
from plotly.colors import sample_colorscale

from tardis.geo import GARES_URL, STATIONS_PATH, load_stations, route_segments

COLORSCALE = [[i / (len(HEAT_RANGE) - 1), c] for i, c in enumerate(HEAT_RANGE)]


@st.cache_data
def stations() -> pd.DataFrame:
    return load_stations(ROOT / STATIONS_PATH)


df = load_data()
st_table = stations()

st.title("Map of TGV routes")
st.caption(
    "Each line joins two stations. Its colour is the average arrival delay weighted by trains "
    "run, over every route between them (both directions, National and International). "
    "Hover the dot in the middle of a line for the detail of each route."
)

# ----------------------------------------------------------------------------- filters
years = sorted(df["month"].dt.year.unique())
with st.sidebar:
    st.header("Filters")
    year = st.selectbox("Year", ["All years", *years], index=0, key="map_year")
    month = st.selectbox(
        "Month",
        ["All months", *range(1, 13)],
        format_func=lambda m: m if isinstance(m, str) else calendar.month_name[m],
        key="map_month",
    )
    services = st.multiselect(
        "Service",
        sorted(df["service"].unique()),
        default=sorted(df["service"].unique()),
        key="map_services",
    )

view = df[df["service"].isin(services)]
if year != "All years":
    view = view[view["month"].dt.year == year]
if month != "All months":
    view = view[view["month"].dt.month == month]

if view.empty:
    st.warning(
        f"No data for these filters (the last available month is {df['month'].max():%B %Y})."
    )
    st.stop()

seg, counts = route_segments(view, st_table)
placed = st_table.dropna(subset=["latitude", "longitude"])
total = counts["routes_shown"] + counts["routes_excluded"]
st.info(
    f"**{counts['routes_shown']} of {total} routes shown**, drawn as {len(seg)} lines "
    "(one per pair of stations). "
    f"{counts['routes_excluded']} routes excluded because one of their stations is not placed "
    "on the map (foreign stations and the grouped label ITALIE). Routes are defined on the "
    "Method & limits page."
)

# ----------------------------------------------------------------------------- map
lo, hi = float(seg["avg_delay_min"].min()), float(seg["avg_delay_min"].max())
span = hi - lo if hi > lo else 1.0
colors = sample_colorscale(COLORSCALE, ((seg["avg_delay_min"] - lo) / span).clip(0, 1).tolist())

fig = go.Figure()
for row, color in zip(seg.itertuples(), colors, strict=True):
    lats, lons = [row.lat_a, row.lat_b], [row.lon_a, row.lon_b]
    # Grey casing under each line keeps light (ivory) colours visible on the basemap.
    fig.add_trace(
        go.Scattermap(
            lat=lats,
            lon=lons,
            mode="lines",
            hoverinfo="skip",
            line={"width": 6, "color": GREY},
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=lats,
            lon=lons,
            mode="lines",
            hoverinfo="skip",
            line={"width": 3.5, "color": color},
            showlegend=False,
        )
    )

fig.add_trace(
    go.Scattermap(
        lat=(seg["lat_a"] + seg["lat_b"]) / 2,
        lon=(seg["lon_a"] + seg["lon_b"]) / 2,
        mode="markers",
        marker={
            "size": 9,
            "color": seg["avg_delay_min"],
            "colorscale": COLORSCALE,
            "cmin": lo,
            "cmax": hi,
            "colorbar": {
                "title": {"text": "Average arrival delay (min)", "side": "top"},
                "orientation": "h",
                "x": 0.5,
                "xanchor": "center",
                "y": -0.02,
                "yanchor": "top",
                "len": 0.9,
                "thickness": 12,
            },
        },
        customdata=seg[["a", "b", "avg_delay_min", "trains", "detail"]].to_numpy(),
        hovertemplate=(
            "<b>%{customdata[0]} ↔ %{customdata[1]}</b><br>"
            "Average delay: %{customdata[2]:.1f} min<br>"
            "Trains run: %{customdata[3]:,}<br>%{customdata[4]}<extra></extra>"
        ),
        showlegend=False,
    )
)
used = sorted(set(seg["a"]) | set(seg["b"]))
pts = placed[placed["station"].isin(used)]
fig.add_trace(
    go.Scattermap(
        lat=pts["latitude"],
        lon=pts["longitude"],
        mode="markers",
        marker={"size": 6, "color": BLACK},
        text=pts["station"],
        hovertemplate="%{text}<extra></extra>",
        showlegend=False,
    )
)
fig.update_layout(
    map={"style": "carto-positron", "center": {"lat": 46.7, "lon": 2.5}, "zoom": 4.3},
    margin={"l": 0, "r": 0, "t": 0, "b": 70},
    height=700,
    paper_bgcolor="rgba(0,0,0,0)",
)
st.plotly_chart(fig, width="stretch", config={"scrollZoom": True})

# ----------------------------------------------------------------------------- table
st.subheader("Most delayed lines in this selection")
top = seg.sort_values("avg_delay_min", ascending=False).head(10)
st.dataframe(
    pd.DataFrame(
        {
            "Line (both directions, all services)": top["a"] + " ↔ " + top["b"],
            "Average delay": top["avg_delay_min"].map(fmt_min),
            "Trains run": top["trains"],
        }
    ),
    hide_index=True,
    width="stretch",
)
with st.expander(f"Routes not shown ({counts['routes_excluded']})"):
    st.write(", ".join(counts["excluded_routes"]) or "None.")

st.caption(
    f"Station coordinates: [Gares & Connexions — « Gares de voyageurs »]({GARES_URL}), SNCF open "
    "data, Open Database License (ODbL); matching table in `data/reference/stations.csv` "
    "(LILLE is placed between Lille Flandres and Lille Europe, PARIS VAUGIRARD at Paris "
    "Montparnasse, MONTPELLIER at Saint-Roch). Basemap © OpenStreetMap contributors © CARTO."
)
source_footer()
