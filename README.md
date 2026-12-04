# tardis-sncf-delays

[![CI](https://github.com/Sitirath/tardis-sncf-delays/actions/workflows/ci.yml/badge.svg)](https://github.com/Sitirath/tardis-sncf-delays/actions/workflows/ci.yml)

**Forecasting the average arrival delay of every French TGV route one and two months ahead,
with 80 % intervals whose real coverage is reported, from SNCF open data — explored in a
Streamlit dashboard.**

### ▶ [Live demo: tardis-sitirath.streamlit.app](https://tardis-sitirath.streamlit.app)

> The first visit can take about twenty seconds, and the app may be asleep if nobody has
> opened it recently.

![Dashboard demo](docs/img/dashboard_demo.gif)

This repository is a personal rework (v2) of the Epitech team project "Tardis" (G-AIA-210,
April 12 – May 23, 2025). The team version is kept unchanged under the tag
[`v1.0`](https://github.com/Sitirath/tardis-sncf-delays/tree/v1.0).

**What a route is.** Throughout this project, a *route* is a departure station, an arrival
station and a service (National or International): the key of the SNCF dataset and the unit
the model predicts. The clean data has 146 routes between 130 departure → arrival station
pairs (16 pairs run in both services).

## Contents

- [The dashboard](#the-dashboard)
- [Results](#results)
- [Quick start](#quick-start)
- [Technical decisions](#technical-decisions)
- [Limits](#limits)
- [What I would do differently](#what-i-would-do-differently)
- [Project layout](#project-layout)
- [Data, credits and licenses](#data-credits-and-licenses)

## The dashboard

| Page | What it shows |
|---|---|
| **Overview** | Weighted average delay, trains run and punctuality; trend 2018–2026; route × calendar-month heatmap; most and least punctual routes; filters by years, service and routes |
| **Map** | One line per pair of placed stations (both directions and services merged), coloured by weighted average delay; filters by year, month and service; number of routes shown and excluded |
| **Forecast** | Next month and the month after for any active route, with an 80 % interval; the value of every input used; replay of 2025–2026 (predicted vs actual) |
| **Compare two scenarios** | Two routes for one month, or two months for one route, side by side; says when the intervals overlap |
| **Method & limits** | Test metrics against baselines, real interval coverage, data limits — all read from `results/metrics.json` |

| Overview | Map |
|---|---|
| ![Overview](docs/img/dashboard_overview_desktop.png) | ![Map](docs/img/dashboard_map_desktop.png) |
| **Forecast** | **Compare two scenarios** |
| ![Forecast](docs/img/dashboard_forecast_desktop.png) | ![Compare](docs/img/dashboard_compare_desktop.png) |

The layout also works on a phone: see the
[overview](docs/img/dashboard_overview_mobile.png),
[map](docs/img/dashboard_map_mobile.png) and
[forecast](docs/img/dashboard_forecast_mobile.png) on a 390 px screen.

## Results

The test period runs from **January 2025 to September 2026**. It was never used for any
choice (model, Covid treatment, interval method) and was evaluated once.
- **Target**: the average arrival delay of all trains of a route in a month, in minutes.
- **Rows scored**: every route-month with a complete history, i.e. 2,515 at 1 month and
  2,513 at 2 months.
- **Source** of every number below: `results/metrics.json`.

**1 month ahead**

| Predictor | MAE (min) | RMSE (min) | R² |
|---|---|---|---|
| **Model (random forest)** | **2.55** | **3.66** | **0.41** |
| Previous month | 3.07 | 4.22 | 0.22 |
| Same month last year | 3.27 | 4.55 | 0.09 |
| Training mean | 3.65 | 5.28 | −0.22 |

**2 months ahead**

| Predictor | MAE (min) | RMSE (min) | R² |
|---|---|---|---|
| **Model (random forest)** | **2.75** | **3.95** | **0.32** |
| Same month last year | 3.27 | 4.55 | 0.09 |
| Last known month (t−2) | 3.40 | 4.67 | 0.05 |
| Training mean | 3.66 | 5.29 | −0.22 |

**80 % prediction intervals** (split conformal, width scaled by each route's variability)

| Horizon | Real coverage on test | Mean width |
|---|---|---|
| 1 month | 71.5 % | 6.58 min |
| 2 months | 68.4 % | 6.44 min |

The intervals covered 80.0 % on the validation year (2024) but only 71.5 % and 68.4 % on
2025–2026, so they are too narrow there. Delays rose in the test period: on average the
model under-predicts by 1.31 min at 1 month and 1.71 min at 2 months. The dashboard says
so next to the intervals.

## Quick start

Python 3.12.

```bash
git clone https://github.com/Sitirath/tardis-sncf-delays.git
cd tardis-sncf-delays
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

streamlit run app/dashboard.py
```

The dashboard needs nothing else. On first start it downloads and cleans the SNCF dataset
(cached afterwards), and it loads the versioned `model.joblib`.

Full pipeline and development tools:

```bash
pip install -r requirements-dev.txt

python -m tardis.data             # -> data/raw/regularite-mensuelle-tgv-aqst.csv
python -m tardis.cleaning         # -> data/processed/tgv_regularity_clean.csv
                                  #    data/processed/cleaning_report.json
python -m tardis.model            # -> model.joblib, results/metrics.json
python -m tardis.geo              # -> data/reference/stations.csv (versioned)

ruff format --check . && ruff check .
pytest --cov=tardis               # also replays the model and checks results/metrics.json
```

The notebooks `notebooks/01_eda.ipynb` and `notebooks/02_model.ipynb` contain the analysis
and the model study, with their figures in `docs/img/`. `scripts/screenshots.py` and
`scripts/demo_gif.py` regenerate the images of this README; they need Playwright with a
local Chrome, and ffmpeg.

## Technical decisions

**Cleaning** (`tardis/cleaning.py`). 12,907 raw rows → 12,823 clean rows over
2018-01 – 2026-09, 146 routes, 59 station names.

- Columns are renamed to English. The script stops if the source schema changes.
- The 3 free-text comment columns are dropped.
- Rows removed:
  - months with no scheduled train: 73 rows;
  - averages below −10 min, treated as data errors: 11 rows;
  - duplicate or incomplete rows: none in the current data.
- The other 111 negative averages are kept.
- Unusually high delays are **flagged, not removed**: 77 rows above Q3 + 3 × IQR =
  22.92 min.
- Each rule's effect is written to `cleaning_report.json`.

**Weighting.** A route-month with 3 trains must not count as much as one with 400.
- Every aggregate in the analysis and the dashboard is weighted by the trains actually run
  (scheduled minus cancelled).
- Rankings and heatmaps keep only route-months with at least 30 trains.

**Time-based split.**
- Train 2018–2023, validation 2024, test 2025-01 – 2026-09.
- Cross-validation inside the training set is a time-series split on whole months: a month
  is never shared between fit and evaluation, and the past always predicts the future.
- Keeping or removing the Covid months (March 2020 – June 2021) was decided on validation.
  Keeping them won.

**No leakage** (`tardis/features.py`, tested in `tests/test_features.py`).
- A horizon-h model predicts month *t* only from what is known at *t − h*:
  - target lags of 1, 2, 3 and 12 months, keeping only lags ≥ h;
  - rolling means ending at *t − h*;
  - scheduled trains at *t − h*;
  - the calendar month and the scheduled journey time.
- Lags are computed on a complete monthly grid, so a missing month gives a missing lag, not
  a wrong one.
- The route's usual level (mean and std of its delay) is computed inside the scikit-learn
  pipeline, so it is refitted on the training part of each cross-validation fold.
- No other same-month column (cancellations, causes, late trains…) is used.

**Model choice.**
- Ridge, random forest and histogram gradient boosting were tuned with the time-based
  cross-validation and compared on 2024.
- The random forest won at both horizons: validation MAE 2.10 and 2.02, against 2.60 for
  the best baseline.

**Uncertainty.**
- 80 % intervals use split conformal prediction, calibrated on 2024.
- Each interval is scaled by the route's historical standard deviation, with a floor, so
  volatile routes get wider intervals.
- On validation, this scaling scored better than a constant width.

**Explanation.** Grouped permutation importance on 2024 measures how much the error grows
when an input, or a group such as "route usual level", is shuffled. It describes the model,
not causes.

## Limits

- **Drift.** 2025–2026 is more delayed than the past. The model under-predicts on average,
  and its intervals cover 71.5 % and 68.4 % instead of 80 %.
- **Optimistic 1-month horizon.** The 1-month model assumes last month's figure is already
  known. The data downloaded on 2026-12-03 ends in September 2026, so in practice the
  2-month model is the more realistic one.
- **Noisy averages.** The average of a route-month with few trains is unreliable.
- **Not the official SNCF regularity.**
  - The same train can count in several routes.
  - A train is "late" above 5, 10 or 15 min depending on journey length.
  - Route aggregates are therefore not the official punctuality figure.
- **New routes.**
  - Routes that start in 2025 lack a 12-month history, so 68 test rows (1 month) could not
    be scored.
  - The routes that do get a forecast but were absent from training use the global mean
    instead of their own usual level, and the dashboard warns about it.
- **Stations.**
  - The map leaves out the routes that use a foreign station or ITALIE (a grouped label of
    the source, not a station): 18 of 146 routes.
  - The data does not say whether LILLE means Lille Flandres or Lille Europe, so it is
    drawn between the two.

## What I would do differently

- **Evaluate the way the model would be used.** A single frozen model hides the drift until
  the end. I would use a walk-forward evaluation instead:
  - refit every month;
  - recalibrate the intervals on the latest months (adaptive conformal prediction);
  - report coverage month by month.
- **Model a better-behaved target.** An average over few trains is noisy. I would try
  predicting the number of late trains, or weighting training rows by trains run, and
  compare them on the same protocol.
- **Make the 2-month horizon the headline**, because the figures are published with a
  delay.
- **Ask for station codes.** The delay data identifies stations only by name; UIC codes
  would remove the manual matching and the LILLE ambiguity.
- **Write tests from day one.** The v1 project had none. Here the tests also caught a
  detail: the conformal quantile takes the order statistic just above the textbook one,
  which makes the intervals very slightly wider. It is documented in `tests/test_model.py`;
  the model was not silently retrained.

## Project layout

```
app/                  Streamlit dashboard (dashboard.py + one file per page in views/)
tardis/               Package: data, cleaning, features, model, forecast, stats, geo, style
tests/                pytest suite (cleaning rules, leak-free features, model, replay, stations)
notebooks/            EDA and model study
results/metrics.json  All reported numbers
model.joblib          Trained pipelines for both horizons and their interval parameters
data/reference/       stations.csv (versioned); data/raw and data/processed are not committed
scripts/              Screenshot and demo GIF tools
.github/workflows/    CI: ruff format, ruff check, pytest (Python 3.12)
```

## Data, credits and licenses

**Delay data**
- Source: [« Régularité mensuelle TGV par liaisons »](https://ressources.data.sncf.com/explore/dataset/regularite-mensuelle-tgv-aqst/),
  © SNCF Voyageurs, SNCF open data.
- License: [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).
- The data is not stored in this repository; `tardis.data` downloads it.
- Derived databases that are shared publicly stay under the ODbL, with attribution to SNCF
  Voyageurs.

**Station coordinates**
- Source: [« Gares de voyageurs »](https://ressources.data.sncf.com/explore/dataset/gares-de-voyageurs/),
  © Gares & Connexions, SNCF open data, under the ODbL.
- The matching table `data/reference/stations.csv` is a derived database, released under
  the ODbL, with `source` and `note` columns.
- Of the 59 station names, 51 are placed:
  - 37 match the official name automatically;
  - 13 are manual matches, including PARIS VAUGIRARD → Paris Montparnasse and MONTPELLIER →
    Montpellier Saint-Roch;
  - LILLE is placed at the midpoint of Lille Flandres and Lille Europe.
- The 7 foreign stations and ITALIE are not placed.

**Basemap**: © OpenStreetMap contributors © CARTO.

**Code**: [MIT License](LICENSE).

**Team (v1, Epitech G-AIA-210, 2025)**: Sitirath, 5Hortensia, Eunice409. The original team
work is available unchanged under the tag
[`v1.0`](https://github.com/Sitirath/tardis-sncf-delays/tree/v1.0).
