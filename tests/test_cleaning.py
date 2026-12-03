"""Each cleaning rule of tardis.cleaning, checked on small hand-built raw frames."""

import pandas as pd
import pytest

from tardis.cleaning import (
    COLUMN_MAP,
    COMMENT_COLUMNS,
    HIGH_FLAG_COLUMN,
    TARGET,
    cast_types,
    clean,
    flag_high_values,
    missing_rate,
    rename_columns,
)


def raw_row(**overrides) -> dict:
    """One raw row with the exact French column names of the SNCF export."""
    row = {col: 0 for col in COLUMN_MAP}
    row |= {
        "date": "2024-01",
        "service": "National",
        "gare_depart": "PARIS LYON",
        "gare_arrivee": "LYON PART DIEU",
        "duree_moyenne": 120,
        "nb_train_prevu": 100,
        "nb_annulation": 2,
        "commentaire_annulation": "free text",
        "commentaire_retards_depart": "free text",
        "commentaires_retard_arrivee": "free text",
        "retard_moyen_tous_trains_arrivee": 5.0,
    }
    return row | overrides


def raw_frame(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=list(COLUMN_MAP))


def test_rename_columns_maps_french_to_english():
    out = rename_columns(raw_frame(raw_row()))
    assert list(out.columns) == list(COLUMN_MAP.values())
    assert TARGET in out.columns


def test_rename_columns_rejects_a_changed_schema():
    missing = raw_frame(raw_row()).drop(columns="duree_moyenne")
    with pytest.raises(ValueError, match="Missing: \\['duree_moyenne'\\]"):
        rename_columns(missing)
    extra = raw_frame(raw_row()).assign(nouvelle_colonne=1)
    with pytest.raises(ValueError, match="unexpected: \\['nouvelle_colonne'\\]"):
        rename_columns(extra)


def test_comment_columns_are_dropped():
    df, report = clean(raw_frame(raw_row()))
    assert not set(COMMENT_COLUMNS) & set(df.columns)
    assert report["columns_dropped"] == COMMENT_COLUMNS


def test_cast_types_parses_month_strips_text_and_uppercases_stations_only():
    raw = raw_frame(raw_row(gare_depart="  paris lyon ", service=" International "))
    out = cast_types(rename_columns(raw))
    assert out.loc[0, "month"] == pd.Timestamp("2024-01-01")
    assert out.loc[0, "departure_station"] == "PARIS LYON"
    assert out.loc[0, "service"] == "International"  # stripped, case kept
    assert out["n_scheduled"].dtype == "int64"


def test_cast_types_rejects_a_bad_month():
    with pytest.raises(ValueError):
        cast_types(rename_columns(raw_frame(raw_row(date="January 2024"))))


def test_exact_duplicates_are_removed():
    df, report = clean(raw_frame(raw_row(), raw_row()))
    assert len(df) == 1
    assert report["rows_removed"]["exact_duplicates"] == 1


def test_duplicate_key_keeps_the_first_row():
    a = raw_row(retard_moyen_tous_trains_arrivee=3.0)
    b = raw_row(retard_moyen_tous_trains_arrivee=8.0)  # same key, other values
    df, report = clean(raw_frame(a, b))
    assert report["rows_removed"]["exact_duplicates"] == 0
    assert report["rows_removed"]["duplicate_key"] == 1
    assert df[TARGET].tolist() == [3.0]


def test_service_is_part_of_the_key():
    df, report = clean(raw_frame(raw_row(), raw_row(service="International")))
    assert len(df) == 2
    assert report["rows_removed"]["duplicate_key"] == 0


def test_rows_without_scheduled_train_are_removed():
    df, report = clean(raw_frame(raw_row(), raw_row(date="2024-02", nb_train_prevu=0)))
    assert report["rows_removed"]["no_scheduled_train"] == 1
    assert (df["n_scheduled"] > 0).all()


def test_target_below_minus_10_is_removed_other_negatives_kept():
    rows = [
        raw_row(date="2024-01", retard_moyen_tous_trains_arrivee=-10.5),
        raw_row(date="2024-02", retard_moyen_tous_trains_arrivee=-10.0),
        raw_row(date="2024-03", retard_moyen_tous_trains_arrivee=-2.0),
        raw_row(date="2024-04", retard_moyen_tous_trains_arrivee=4.0),
    ]
    df, report = clean(raw_frame(*rows))
    assert report["rows_removed"]["target_below_-10_min"] == 1
    assert sorted(df[TARGET]) == [-10.0, -2.0, 4.0]
    assert report["negative_target_kept"] == 2


def test_rows_with_remaining_missing_values_are_removed():
    rows = [raw_row(), raw_row(date="2024-02", prct_cause_externe=None)]
    df, report = clean(raw_frame(*rows))
    assert report["rows_removed"]["remaining_missing_values"] == 1
    assert df.notna().all().all()


def test_missing_values_in_comments_do_not_remove_rows():
    df, _ = clean(raw_frame(raw_row(commentaire_annulation=None)))
    assert len(df) == 1


def test_high_values_are_flagged_not_removed():
    # Q1 = 2, Q3 = 4 -> threshold = Q3 + 3 * IQR = 4 + 3 * 2 = 10
    frame = pd.DataFrame({TARGET: [2.0, 2.0, 2.0, 2.0, 4.0, 4.0, 4.0, 30.0]})
    flagged, threshold = flag_high_values(frame)
    assert threshold == pytest.approx(10.0)
    assert flagged[HIGH_FLAG_COLUMN].tolist() == [False] * 7 + [True]
    assert len(flagged) == len(frame)


def test_clean_report_is_consistent_and_rows_are_sorted():
    rows = [
        raw_row(date="2024-03"),
        raw_row(date="2024-01"),
        raw_row(date="2024-01"),  # exact duplicate
        raw_row(date="2024-02", nb_train_prevu=0),
        raw_row(date="2024-04", retard_moyen_tous_trains_arrivee=-20.0),
    ]
    df, report = clean(raw_frame(*rows))
    assert report["rows_raw"] == 5
    assert report["rows_clean"] == len(df) == 2
    assert report["rows_removed_total"] == sum(report["rows_removed"].values()) == 3
    assert df["month"].is_monotonic_increasing
    assert report["month_range"] == ["2024-01", "2024-03"]
    assert HIGH_FLAG_COLUMN in df.columns


def test_missing_rate_is_a_percentage():
    assert missing_rate(pd.DataFrame({"a": [1, None, 3, None]})) == {"a": 50.0}
