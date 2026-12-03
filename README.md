# tardis-sncf-delays

Cleaning, analysis and prediction of SNCF TGV delays, presented in an interactive
Streamlit dashboard.

- **v1** (branch `main`): Epitech team project "Tardis" (G-AIA-210), April 12 – May 23, 2025.
- **v2** (this rework, in progress): a personal rewrite with a reproducible data pipeline,
  a time-aware predictive model and a new dashboard.

## Data

**Source:** [« Régularité mensuelle TGV par liaisons »](https://ressources.data.sncf.com/explore/dataset/regularite-mensuelle-tgv-aqst/),
published by **SNCF Voyageurs** on the SNCF open data portal.

**License:** [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).
The data is not stored in this repository: it is downloaded by a script. Any database
derived from it and shared publicly must also be released under the ODbL, with attribution
to SNCF Voyageurs.

One row = one TGV route (departure station, arrival station, service) for one month.

### Station coordinates (map page)

**Source:** [« Gares de voyageurs »](https://ressources.data.sncf.com/explore/dataset/gares-de-voyageurs/),
published by **Gares & Connexions** on the SNCF open data portal, under the
[Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).

The matching table `data/reference/stations.csv` (station name in the delay data → official
station and coordinates, with `source` and `note` columns) is versioned; as a derived
database it is released under the ODbL. It is rebuilt with `python -m tardis.geo` and
checked by `pytest`. Of the 59 station names, 51 are placed: 37 match the official name
automatically, 13 are manual matches (including PARIS VAUGIRARD → Paris Montparnasse and
MONTPELLIER → Montpellier Saint-Roch) and LILLE is placed at the midpoint of Lille Flandres
and Lille Europe, because the data does not say which one is meant. The 7 foreign stations
and ITALIE (a grouped label, not a station) are not placed; routes that use them are left
off the map, and the page says how many. Basemap © OpenStreetMap contributors © CARTO.

### Reproducible pipeline

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

python -m tardis.data            # -> data/raw/regularite-mensuelle-tgv-aqst.csv
python -m tardis.cleaning         # -> data/processed/tgv_regularity_clean.csv
                                  #    data/processed/cleaning_report.json
python -m tardis.model            # -> model.joblib, results/metrics.json
python -m tardis.geo              # -> data/reference/stations.csv (versioned)

streamlit run app/dashboard.py    # dashboard (downloads and cleans the data if missing)
```

### Cleaning rules (`tardis/cleaning.py`)

- French column names are renamed to English (`COLUMN_MAP`); the script stops if the
  source schema changes.
- Target: `avg_delay_all_arrival_min` (source: `retard_moyen_tous_trains_arrivee`), the
  average arrival delay of **all** trains of the route that month, in minutes.
- The 3 free-text comment columns are dropped (94.6 % to 100 % missing).
- Types: `month` parsed as a date, counts as integers, station names stripped and upper-cased.
- Rows removed, in order: exact duplicates, duplicates on the key
  (month, departure, arrival, service), months with no scheduled train, and rows whose
  target is below **-10 min** (an average arrival more than 10 minutes early is treated as
  a data error; smaller negative values are kept).
- Unusually high delays are **flagged, not removed** (`suspect_high_delay`, target above
  Q3 + 3 × IQR).
- The number of rows removed by each rule and the missing-value rate per column (before and
  after) are written to `cleaning_report.json`.

### Legacy v1 files

`tardis_eda.ipynb` and `tardis_model.ipynb` are the original team notebooks, kept for
reference only. They are **not** part of the v2 pipeline and do not run on its output (they
expect the v1 file names and column names). The v1 dashboard (`tardis_dashboard.py`) has
been replaced by `app/dashboard.py`.

## Credits

Epitech team project (G-AIA-210, 2025):

- Sitirath
- 5Hortensia
- Eunice409
