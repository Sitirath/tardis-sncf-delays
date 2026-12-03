"""Method and limits: every number comes from results/metrics.json or from the data."""

import pandas as pd
import streamlit as st
from common import (
    LICENSE,
    LICENSE_URL,
    SOURCE_URL,
    TARGET,
    fmt_pct,
    get_replay,
    load_cleaning_report,
    load_data,
    load_metrics,
    source_footer,
)

m = load_metrics()
report = load_cleaning_report()
hz = m["horizons"]
h1, h2 = hz["1_month_ahead"], hz["2_month_ahead"]

sp = m["splits"]
covid = m["covid_period"]
cov1 = fmt_pct(h1["test"]["interval"]["all_rows"]["coverage"])
cov2 = fmt_pct(h2["test"]["interval"]["all_rows"]["coverage"])
nominal = fmt_pct(h1["interval"]["nominal_coverage"], 0)
versions = ", ".join(f"{k} {v}" for k, v in m["library_versions"].items())

st.title("Method & limits")

data = load_data()
n_routes = data["route"].nunique()
pairs = data.groupby(["departure_station", "arrival_station"], observed=True)["service"].nunique()
st.info(
    "**Route** — a departure station, an arrival station and a service (National or "
    "International): the key of the SNCF dataset and the unit the model predicts. "
    f"The clean data has **{n_routes} routes** over {len(pairs)} departure → arrival station "
    f"pairs ({int((pairs > 1).sum())} pairs run in both services). Every count of routes in this "
    "dashboard uses this definition; the map draws one line per pair of stations, merging "
    "directions and services."
)

# ----------------------------------------------------------------------------- question
st.header("The question")
st.markdown(
    f"""
For a route and a month *t*, predict
the **average arrival delay of all its trains** (`{TARGET}`), using only information available
**before** *t*: 1 month ahead (history up to *t−1*) and 2 months ahead (history up to *t−2*).

- **Inputs:** past delays of the same route (lags and rolling means), calendar month, service,
  scheduled journey time, scheduled trains of the last known month, and the route's usual level
  computed on the training years only. No value measured during month *t* is used.
- **Split in time, never at random:** training {sp["train"][0]} → {sp["train"][1]},
  validation {sp["validation"][0]} → {sp["validation"][1]},
  test {sp["test"][0]} → {sp["test"][1]} (evaluated once, at the end).
- **Selection:** {m["selection_metric"]}; the Covid period ({covid[0]} → {covid[1]})
  was kept or removed from training and the choice was made on validation.
"""
)

# ----------------------------------------------------------------------------- results
st.header("Results on the test period")


def test_table(entry: dict) -> pd.DataFrame:
    rows = []
    for name, scopes in entry["test"]["point"].items():
        label = (
            "Model: " + entry["selected"]["model"].replace("_", " ")
            if name == "selected_model"
            else ("Baseline: " + name.removeprefix("baseline_").replace("_", " "))
        )
        a = scopes["all_rows"]
        rows.append(
            {
                "Predictor": label,
                "MAE (min)": a["mae"],
                "RMSE (min)": a["rmse"],
                "R²": a["r2"],
                "MAE, ≥ 30 trains": scopes[f"min_{m['min_trains_scope']}_trains"]["mae"],
                "MAE, weighted by trains": scopes["weighted_by_trains"]["mae"],
            }
        )
    return pd.DataFrame(rows)


for title, entry in (("1 month ahead", h1), ("2 months ahead", h2)):
    st.subheader(title)
    table = test_table(entry)
    st.dataframe(table, hide_index=True, width="stretch")
    model_mae = entry["test"]["point"]["selected_model"]["all_rows"]["mae"]
    baselines = {
        k: v["all_rows"]["mae"] for k, v in entry["test"]["point"].items() if k != "selected_model"
    }
    best_name, best_mae = min(baselines.items(), key=lambda kv: kv[1])
    best_label = best_name.removeprefix("baseline_").replace("_", " ")
    verdict = "beats" if model_mae < min(baselines.values()) else "does **not** beat"
    st.markdown(
        f"The model {verdict} every baseline: MAE **{model_mae:.2f} min** against "
        f"{best_mae:.2f} min for the best one ({best_label}), "
        f"i.e. {100 * (best_mae - model_mae) / best_mae:.1f} % lower. "
        f"On the {entry['test']['point']['selected_model']['all_rows']['n']} test route-months."
    )

# ----------------------------------------------------------------------------- intervals
st.header("Uncertainty: 80 % intervals")
rows = []
for title, entry in (("1 month ahead", h1), ("2 months ahead", h2)):
    iv = entry["test"]["interval"]
    rows.append(
        {
            "Horizon": title,
            "Target coverage": fmt_pct(entry["interval"]["nominal_coverage"], 0),
            "Observed coverage (test)": fmt_pct(iv["all_rows"]["coverage"]),
            "Observed, ≥ 30 trains": fmt_pct(iv[f"min_{m['min_trains_scope']}_trains"]["coverage"]),
            "Mean width (min)": round(iv["all_rows"]["mean_width_min"], 2),
            "Width": entry["interval"]["method"],
        }
    )
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
excluded = h1["test"]["excluded_by_history_rule"]
st.markdown(
    f"""
The intervals are split-conformal, calibrated on the validation year; their width scales with
each route's usual variability (chosen on validation over a constant width). **On the test they
are too narrow**: they contain {cov1} (1 month) and {cov2} (2 months) of the actual values
instead of {nominal}. Conformal guarantees assume the future looks like the calibration
period, which was not the case (see below).

{excluded["routes_unseen_in_train"]} routes that did not exist during training
({excluded["rows_on_routes_unseen_in_train"]} test route-months) started in 2025 without
12 months of history: no prediction is made for them, so their coverage cannot be measured.
"""
)

# ----------------------------------------------------------------------------- limits
st.header("Limits")
rep = get_replay(1)  # 2025-01 onward = the test period
done = rep[rep["complete"]]
resid = done[TARGET] - done["prediction"]


def model_spread(entry: dict) -> float:
    maes = [v["validation"]["all_rows"]["mae"] for k, v in entry["validation"].items() if "__" in k]
    return max(maes) - min(maes)


spread = max(model_spread(h1), model_spread(h2))
st.markdown(
    f"""
- **Drift in 2025–2026.** Delays rose sharply; on the test the 1-month model under-predicts on
  average by **{resid.mean():.2f} min** and {fmt_pct((resid > 0).mean())} of route-months were
  under-predicted. Errors are therefore larger on the test (MAE
  {h1["test"]["point"]["selected_model"]["all_rows"]["mae"]:.2f}) than on validation
  ({h1["selected"]["validation_mae"]:.2f}).
- **Optimistic 1-month horizon.** The 1-month model assumes the previous month's figures are
  available at the start of the month; in practice SNCF publishes them later.
- **Noisy averages.** A route-month with few trains gives a very noisy average. Aggregates in
  this dashboard are weighted by trains run, and route views exclude route-months with fewer than
  {m["min_trains_scope"]} trains.
- **Not the official regularity.** One TGV can count in several routes, so averaging routes does
  not give the official SNCF regularity (SNCF says so in the dataset description).
- **What the model can't see.** It only knows past delays of the route and the calendar:
  strikes, weather or works cannot be anticipated. The six tuned models are within
  {spread:.2f} min of each other on validation: most of the signal is the route's usual level
  and the season.
"""
)

# ----------------------------------------------------------------------------- data
st.header("Data and cleaning")
if report:
    removed = report["rows_removed"]
    st.markdown(
        f"Raw file: {report['rows_raw']:,} route-months ({report['month_range'][0]} → "
        f"{report['month_range'][1]}). Removed: "
        + ", ".join(f"{v} ({k.replace('_', ' ')})" for k, v in removed.items() if v)
        + f". Clean: {report['rows_clean']:,} route-months; "
        f"{report['high_flag']['rows_flagged']} unusually high values are flagged, not removed."
    )
st.markdown(
    f"""
**Source:** [SNCF Voyageurs — « Régularité mensuelle TGV par liaisons »]({SOURCE_URL}), SNCF open
data portal. **License:** [{LICENSE}]({LICENSE_URL}). SNCF counts a train as late above 5 min
(trip under 1h30), 10 min (1h30–3h) or 15 min (over 3h).

Library versions of the trained model: {versions}.
"""
)

source_footer()
