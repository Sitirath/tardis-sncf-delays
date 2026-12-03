"""Station coordinates and route segments for the map.

Coordinates come from the SNCF open dataset « Gares de voyageurs » (Gares & Connexions,
Open Database License). ``python -m tardis.geo`` rebuilds ``data/reference/stations.csv``
from that source and the station names of the clean delay dataset; the CSV is versioned so
that the dashboard does not depend on a second download.

Note: ``stations.csv`` is a database derived from an ODbL source; it stays under the ODbL.
"""

from __future__ import annotations

import argparse
import io
import re
import unicodedata
from pathlib import Path

import pandas as pd
import requests

from tardis.features import TARGET

STATIONS_PATH = Path("data/reference/stations.csv")
GARES_ID = "gares-de-voyageurs"
GARES_URL = f"https://ressources.data.sncf.com/explore/dataset/{GARES_ID}/"
GARES_EXPORT = (
    f"https://ressources.data.sncf.com/api/explore/v2.1/catalog/datasets/{GARES_ID}/exports/csv"
)
SOURCE = "Gares & Connexions, « Gares de voyageurs », SNCF open data (ODbL)"

# Manual matches validated by the project owner (dataset name -> official name).
MANUAL = {
    "BELLEGARDE (AIN)": "Bellegarde-sur-Valserine",
    "DIJON VILLE": "Dijon",
    "LA ROCHELLE VILLE": "La Rochelle",
    "LE CREUSOT MONTCEAU MONTCHANIN": "Le Creusot - Montceau-les-Mines - Montchanin TGV",
    "MACON LOCHE": "Mâcon Loché TGV",
    "MARNE LA VALLEE": "Marne-la-Vallée Chessy",
    "MULHOUSE VILLE": "Mulhouse",
    "NICE VILLE": "Nice",
    "PARIS LYON": "Paris Gare de Lyon",
    "PARIS NORD": "Paris Gare du Nord",
    "VALENCE ALIXAN TGV": "Valence TGV Rhône-Alpes Sud",
}
# Ambiguous names, resolved as decided by the project owner.
AMBIGUOUS = {
    "MONTPELLIER": (
        ["Montpellier Saint-Roch"],
        "Placed at Montpellier Saint-Roch; Montpellier Sud de France is a few km away.",
    ),
    "PARIS VAUGIRARD": (
        ["Paris Montparnasse"],
        "Paris Vaugirard is a hall of Paris Montparnasse: Montparnasse coordinates used.",
    ),
    "LILLE": (
        ["Lille Flandres", "Lille Europe"],
        "The dataset does not say whether Lille Flandres or Lille Europe is meant: point "
        "placed at the midpoint of the two stations.",
    ),
}
NOT_PLACED = {
    "BARCELONA": "Foreign station, not in the source: not placed.",
    "FRANCFORT": "Foreign station, not in the source: not placed.",
    "GENEVE": "Foreign station, not in the source: not placed.",
    "LAUSANNE": "Foreign station, not in the source: not placed.",
    "MADRID": "Foreign station, not in the source: not placed.",
    "STUTTGART": "Foreign station, not in the source: not placed.",
    "ZURICH": "Foreign station, not in the source: not placed.",
    "ITALIE": "Grouped label for Italy in the source data, not a station: not placed.",
}
COLUMNS = [
    "station",
    "official_name",
    "latitude",
    "longitude",
    "placement",
    "source",
    "note",
]


def normalize(name: str) -> str:
    """Upper case, no accents or punctuation, SAINT -> ST, single spaces."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().upper()
    s = re.sub(r"[-'’/().]", " ", s)
    s = re.sub(r"\bSAINT\b", "ST", s)
    s = re.sub(r"\bSAINTE\b", "STE", s)
    return re.sub(r"\s+", " ", s).strip()


def download_gares(timeout: int = 120) -> pd.DataFrame:
    """Official station list with ``latitude`` / ``longitude`` columns."""
    params = {"delimiter": ";", "with_bom": "false"}
    response = requests.get(GARES_EXPORT, params=params, timeout=timeout)
    response.raise_for_status()
    gares = pd.read_csv(io.StringIO(response.content.decode("utf-8-sig")), sep=";")
    latlon = gares["position_geographique"].str.split(",", expand=True).astype(float)
    return gares.assign(latitude=latlon[0], longitude=latlon[1])


def build_stations(station_names: list[str], gares: pd.DataFrame) -> pd.DataFrame:
    """One row per station of the delay dataset, placed or not, with the reason."""
    by_name = gares.set_index("nom")
    by_norm = gares.assign(_key=gares["nom"].map(normalize))
    rows = []
    for st in sorted(set(station_names)):
        row = {"station": st, "source": SOURCE, "note": ""}
        if st in NOT_PLACED:
            row |= {"placement": "not_placed", "note": NOT_PLACED[st]}
        elif st in AMBIGUOUS:
            names, note = AMBIGUOUS[st]
            pts = by_name.loc[names, ["latitude", "longitude"]]
            row |= {
                "official_name": " / ".join(names),
                "latitude": round(float(pts["latitude"].mean()), 6),
                "longitude": round(float(pts["longitude"].mean()), 6),
                "placement": "midpoint" if len(names) > 1 else "manual",
                "note": note,
            }
        else:
            if st in MANUAL:
                hit = gares[gares["nom"] == MANUAL[st]]
                placement = "manual"
            else:
                hit = by_norm[by_norm["_key"] == normalize(st)]
                placement = "automatic"
            if len(hit) != 1:
                raise ValueError(f"{st}: {len(hit)} matches in the source")
            h = hit.iloc[0]
            row |= {
                "official_name": h["nom"],
                "latitude": float(h["latitude"]),
                "longitude": float(h["longitude"]),
                "placement": placement,
                "note": "Manual match validated by the project owner (names differ)."
                if placement == "manual"
                else "",
            }
        rows.append(row)
    return pd.DataFrame(rows).reindex(columns=COLUMNS)


def load_stations(path: Path = STATIONS_PATH) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, na_values={"latitude": [""], "longitude": [""]})


def route_segments(df: pd.DataFrame, stations: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Aggregate a (filtered) frame into one map line per pair of placed stations.

    A route is (departure, arrival, service). Both directions and both services of a station
    pair share the same line, so its colour is the delay weighted by trains run over all of
    them; the detail of each route is kept for the tooltip. Returns the lines and the number
    of routes shown / excluded (a route is excluded when one of its stations is not placed).
    """
    placed = stations.dropna(subset=["latitude", "longitude"]).set_index("station")
    work = df.assign(delay_x_trains=df[TARGET] * df["n_circulated"])
    routes = (
        work.groupby(["departure_station", "arrival_station", "service"], observed=True)[
            ["delay_x_trains", "n_circulated"]
        ]
        .sum()
        .reset_index()
    )
    routes = routes[routes["n_circulated"] > 0]
    routes["avg_delay_min"] = routes["delay_x_trains"] / routes["n_circulated"]
    ok = routes["departure_station"].isin(placed.index) & routes["arrival_station"].isin(
        placed.index
    )
    counts = {"routes_shown": int(ok.sum()), "routes_excluded": int((~ok).sum())}
    excluded = routes.loc[~ok, ["departure_station", "arrival_station", "service"]].values
    counts["excluded_routes"] = sorted(f"{a} → {b} ({s})" for a, b, s in excluded)
    shown = routes[ok].copy()
    shown["a"] = shown[["departure_station", "arrival_station"]].min(axis=1)
    shown["b"] = shown[["departure_station", "arrival_station"]].max(axis=1)
    shown["detail"] = (
        shown["departure_station"]
        + " → "
        + shown["arrival_station"]
        + " ("
        + shown["service"].astype(str)
        + "): "
        + shown["avg_delay_min"].map("{:.1f} min".format)
        + " ("
        + shown["n_circulated"].map("{:,}".format)
        + " trains)"
    )
    seg = shown.groupby(["a", "b"]).agg(
        delay_x_trains=("delay_x_trains", "sum"),
        trains=("n_circulated", "sum"),
        detail=("detail", "<br>".join),
    )
    seg["avg_delay_min"] = seg["delay_x_trains"] / seg["trains"]
    seg = seg.drop(columns="delay_x_trains").reset_index()
    for end in ("a", "b"):
        seg[f"lat_{end}"] = seg[end].map(placed["latitude"])
        seg[f"lon_{end}"] = seg[end].map(placed["longitude"])
    return seg.sort_values("avg_delay_min").reset_index(drop=True), counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild data/reference/stations.csv.")
    parser.add_argument(
        "--clean", type=Path, default=Path("data/processed/tgv_regularity_clean.csv")
    )
    parser.add_argument("--output", type=Path, default=STATIONS_PATH)
    args = parser.parse_args()
    df = pd.read_csv(args.clean)
    names = list(df["departure_station"]) + list(df["arrival_station"])
    stations = build_stations(names, download_gares())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stations.to_csv(args.output, index=False)
    print(stations["placement"].value_counts().to_string())
    print(f"Saved {args.output} ({len(stations)} stations)")


if __name__ == "__main__":
    main()
