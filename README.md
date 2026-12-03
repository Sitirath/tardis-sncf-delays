# tardis-sncf-delays

Description of the Tardis project:
The project consists of cleaning and analyzing historical data provided by the SNCF regarding train delays, developing a predictive model and presenting the findings using an interactive streamlit dashboard.

The project started on April 12, 2025 and ended on May 23, 2025.

## Data

The dataset is not included in this repository. The project uses the SNCF open data
dataset **"Régularité mensuelle TGV par liaisons"** (license: ODbL):

https://ressources.data.sncf.com/explore/dataset/regularite-mensuelle-tgv-aqst/

1. Export it as CSV (semicolon-separated) from the page above.
2. Save it as `dataset.csv` at the root of the project.
3. The code expects English column names (`Date`, `Service`, `Departure station`,
   `Arrival station`, ...). The open data export uses French field names
   (`date`, `service`, `gare_depart`, `gare_arrivee`, ...), so rename the columns first.

## Usage

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

1. Run `tardis_eda.ipynb` to clean the data; it writes `cleaned_dataset.csv`.
2. Explore the analysis in `tardis_model.ipynb`.
3. Start the dashboard: `streamlit run tardis_dashboard.py`

## Credits

Epitech team project (G-AIA-210, 2025):

- Sitirath
- 5Hortensia
- Eunice409
