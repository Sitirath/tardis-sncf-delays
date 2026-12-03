"""Checks on the versioned station table (data/reference/stations.csv) and map segments."""

from pathlib import Path

import pandas as pd
import pytest

from tardis.geo import STATIONS_PATH, load_stations, route_segments

ROOT = Path(__file__).resolve().parents[1]

# Every station of the delay dataset that must appear on the map (validated list).
EXPECTED_PLACED = {
    "AIX EN PROVENCE TGV", "ANGERS SAINT LAUD", "ANGOULEME", "ANNECY", "ARRAS",
    "AVIGNON TGV", "BELLEGARDE (AIN)", "BESANCON FRANCHE COMTE TGV", "BORDEAUX ST JEAN",
    "BREST", "CHAMBERY CHALLES LES EAUX", "DIJON VILLE", "DOUAI", "DUNKERQUE", "GRENOBLE",
    "LA ROCHELLE VILLE", "LAVAL", "LE CREUSOT MONTCEAU MONTCHANIN", "LE MANS", "LILLE",
    "LYON PART DIEU", "MACON LOCHE", "MARNE LA VALLEE", "MARSEILLE ST CHARLES", "METZ",
    "MONTPELLIER", "MULHOUSE VILLE", "NANCY", "NANTES", "NICE VILLE", "NIMES", "PARIS EST",
    "PARIS LYON", "PARIS MONTPARNASSE", "PARIS NORD", "PARIS VAUGIRARD", "PERPIGNAN",
    "POITIERS", "QUIMPER", "REIMS", "RENNES", "SAINT ETIENNE CHATEAUCREUX", "ST MALO",
    "ST PIERRE DES CORPS", "STRASBOURG", "TOULON", "TOULOUSE MATABIAU", "TOURCOING",
    "TOURS", "VALENCE ALIXAN TGV", "VANNES",
}  # fmt: skip
EXPECTED_NOT_PLACED = {
    "BARCELONA", "FRANCFORT", "GENEVE", "ITALIE", "LAUSANNE", "MADRID", "STUTTGART", "ZURICH",
}  # fmt: skip


@pytest.fixture(scope="module")
def stations() -> pd.DataFrame:
    return load_stations(ROOT / STATIONS_PATH)


def test_expected_lists_are_consistent():
    assert len(EXPECTED_PLACED) == 51
    assert len(EXPECTED_NOT_PLACED) == 8
    assert not EXPECTED_PLACED & EXPECTED_NOT_PLACED


def test_no_expected_station_is_missing(stations):
    missing = (EXPECTED_PLACED | EXPECTED_NOT_PLACED) - set(stations["station"])
    assert not missing, f"missing stations: {sorted(missing)}"


def test_stations_are_unique(stations):
    assert not stations["station"].duplicated().any()


def test_placed_stations_have_coordinates_in_france(stations):
    placed = stations[stations["station"].isin(EXPECTED_PLACED)]
    assert placed[["latitude", "longitude"]].notna().all().all()
    assert placed["latitude"].between(41.0, 51.5).all()
    assert placed["longitude"].between(-5.5, 10.0).all()
    assert (placed["placement"] != "not_placed").all()


def test_not_placed_stations_have_no_coordinates(stations):
    rows = stations[stations["station"].isin(EXPECTED_NOT_PLACED)]
    assert rows[["latitude", "longitude"]].isna().all().all()
    assert (rows["placement"] == "not_placed").all()
    assert rows["note"].str.len().gt(0).all()


def test_source_and_notes(stations):
    assert stations["source"].str.contains("ODbL").all()
    assert stations.loc[stations["station"] == "LILLE", "placement"].item() == "midpoint"
    assert stations.loc[stations["placement"] != "automatic", "note"].str.len().gt(0).all()


def test_route_segments_merge_directions_and_count_exclusions():
    stations = pd.DataFrame(
        {
            "station": ["A", "B", "X"],
            "latitude": [48.0, 45.0, None],
            "longitude": [2.0, 5.0, None],
        }
    )
    df = pd.DataFrame(
        {
            "departure_station": ["A", "B", "A", "A"],
            "arrival_station": ["B", "A", "B", "X"],
            "service": ["National", "National", "International", "National"],
            "avg_delay_all_arrival_min": [2.0, 6.0, 10.0, 9.0],
            "n_circulated": [100, 300, 100, 50],
        }
    )
    seg, counts = route_segments(df, stations)
    # Routes are (departure, arrival, service): A→B National, B→A National, A→B International
    assert counts["routes_shown"] == 3
    assert counts["routes_excluded"] == 1
    assert counts["excluded_routes"] == ["A → X (National)"]
    assert len(seg) == 1  # one line for the station pair A–B
    # Weighted by trains over both directions and services: (200 + 1800 + 1000) / 500 = 6.0
    assert seg.loc[0, "avg_delay_min"] == pytest.approx(6.0)
    assert seg.loc[0, "trains"] == 500
    assert seg.loc[0, "detail"].count("<br>") == 2


def test_build_stations_matching_rules():
    from tardis.geo import build_stations, normalize

    gares = pd.DataFrame(
        {
            "nom": ["Angers Saint-Laud", "Paris Gare de Lyon", "Lille Flandres", "Lille Europe",
                    "Montpellier Saint-Roch", "Paris Montparnasse"],
            "latitude": [47.0, 48.8, 50.0, 51.0, 43.6, 48.84],
            "longitude": [-0.5, 2.37, 3.0, 4.0, 3.88, 2.32],
        }
    )  # fmt: skip
    names = ["ANGERS SAINT LAUD", "PARIS LYON", "LILLE", "MONTPELLIER", "PARIS VAUGIRARD",
             "ITALIE"]  # fmt: skip
    out = build_stations(names, gares).set_index("station")
    assert normalize("Angers Saint-Laud") == normalize("ANGERS ST LAUD") == "ANGERS ST LAUD"
    assert out.loc["ANGERS SAINT LAUD", "placement"] == "automatic"
    assert out.loc["PARIS LYON", "official_name"] == "Paris Gare de Lyon"
    assert out.loc["LILLE", ["latitude", "longitude"]].tolist() == [50.5, 3.5]
    assert out.loc["PARIS VAUGIRARD", "official_name"] == "Paris Montparnasse"
    assert out.loc["ITALIE", "placement"] == "not_placed"
    assert pd.isna(out.loc["ITALIE", "latitude"])
    with pytest.raises(ValueError, match="0 matches"):
        build_stations(["NOWHERE"], gares)
