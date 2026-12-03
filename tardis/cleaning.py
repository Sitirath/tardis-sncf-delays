"""Rename and clean the SNCF "Régularité mensuelle TGV par liaisons" dataset.

Each cleaning rule is applied in order and the number of rows it removes is recorded,
together with the missing-value rate per column before and after cleaning.

Usage:
    python -m tardis.cleaning [--input data/raw/...csv] [--output data/processed/...csv]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/raw/regularite-mensuelle-tgv-aqst.csv")
CLEAN_PATH = Path("data/processed/tgv_regularity_clean.csv")
REPORT_PATH = Path("data/processed/cleaning_report.json")

# Exact French column names of the open-data export -> English names.
COLUMN_MAP: dict[str, str] = {
    "date": "month",
    "service": "service",
    "gare_depart": "departure_station",
    "gare_arrivee": "arrival_station",
    "duree_moyenne": "avg_journey_time_min",
    "nb_train_prevu": "n_scheduled",
    "nb_annulation": "n_cancelled",
    "commentaire_annulation": "cancellation_comment",
    "nb_train_depart_retard": "n_late_departure",
    "retard_moyen_depart": "avg_delay_late_departure_min",
    "retard_moyen_tous_trains_depart": "avg_delay_all_departure_min",
    "commentaire_retards_depart": "departure_delay_comment",
    "nb_train_retard_arrivee": "n_late_arrival",
    "retard_moyen_arrivee": "avg_delay_late_arrival_min",
    "retard_moyen_tous_trains_arrivee": "avg_delay_all_arrival_min",
    "commentaires_retard_arrivee": "arrival_delay_comment",
    "nb_train_retard_sup_15": "n_late_over_15",
    "retard_moyen_trains_retard_sup15": "avg_delay_late_over_15_min",
    "nb_train_retard_sup_30": "n_late_over_30",
    "nb_train_retard_sup_60": "n_late_over_60",
    "prct_cause_externe": "pct_cause_external",
    "prct_cause_infra": "pct_cause_infrastructure",
    "prct_cause_gestion_trafic": "pct_cause_traffic_management",
    "prct_cause_materiel_roulant": "pct_cause_rolling_stock",
    "prct_cause_gestion_gare": "pct_cause_station_management",
    "prct_cause_prise_en_charge_voyageurs": "pct_cause_passenger_handling",
}

TARGET = "avg_delay_all_arrival_min"
KEY = ["month", "departure_station", "arrival_station", "service"]
COMMENT_COLUMNS = ["cancellation_comment", "departure_delay_comment", "arrival_delay_comment"]
CATEGORICAL_COLUMNS = ["service", "departure_station", "arrival_station"]
INTEGER_COLUMNS = [
    "avg_journey_time_min",
    "n_scheduled",
    "n_cancelled",
    "n_late_departure",
    "n_late_arrival",
    "n_late_over_15",
    "n_late_over_30",
    "n_late_over_60",
]

# Validated threshold: an average delay below -10 min (trains arriving on average more
# than 10 minutes early) is not plausible and is treated as a data error.
MIN_TARGET_MINUTES = -10.0
# High values are only flagged (never dropped): above Q3 + 3 * IQR of the target.
HIGH_FLAG_IQR_FACTOR = 3.0
HIGH_FLAG_COLUMN = "suspect_high_delay"


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename the French columns to English; fail loudly if the schema changed."""
    missing = set(COLUMN_MAP) - set(df.columns)
    unexpected = set(df.columns) - set(COLUMN_MAP)
    if missing or unexpected:
        raise ValueError(
            f"Unexpected schema. Missing: {sorted(missing)}; unexpected: {sorted(unexpected)}"
        )
    return df.rename(columns=COLUMN_MAP)


def missing_rate(df: pd.DataFrame) -> dict[str, float]:
    """Percentage of missing values per column, rounded to 2 decimals."""
    return {col: round(float(rate) * 100, 2) for col, rate in df.isna().mean().items()}


def cast_types(df: pd.DataFrame) -> pd.DataFrame:
    """Parse the month, strip text columns and cast counts to integers."""
    df = df.copy()
    df["month"] = pd.to_datetime(df["month"], format="%Y-%m", errors="raise")
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype("string").str.strip()
    for col in ("departure_station", "arrival_station"):
        df[col] = df[col].str.upper()
    for col in INTEGER_COLUMNS:
        df[col] = df[col].astype("int64")
    return df


def flag_high_values(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Add a boolean column flagging suspiciously high target values."""
    q1, q3 = df[TARGET].quantile([0.25, 0.75])
    threshold = float(q3 + HIGH_FLAG_IQR_FACTOR * (q3 - q1))
    df = df.copy()
    df[HIGH_FLAG_COLUMN] = df[TARGET] > threshold
    return df, threshold


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply every cleaning rule in order and return the clean frame and a report."""
    df = rename_columns(raw)
    report: dict = {
        "rows_raw": len(df),
        "missing_rate_raw_pct": missing_rate(df),
        "rows_removed": {},
    }

    def drop(mask: pd.Series, rule: str) -> None:
        nonlocal df
        report["rows_removed"][rule] = int(mask.sum())
        df = df.loc[~mask]

    df = df.drop(columns=COMMENT_COLUMNS)
    report["columns_dropped"] = COMMENT_COLUMNS

    df = cast_types(df)

    drop(df.duplicated(), "exact_duplicates")
    drop(df.duplicated(subset=KEY), "duplicate_key")
    drop(df["n_scheduled"] == 0, "no_scheduled_train")
    drop(df[TARGET] < MIN_TARGET_MINUTES, f"target_below_{MIN_TARGET_MINUTES:g}_min")
    drop(df.isna().any(axis=1), "remaining_missing_values")

    df, high_threshold = flag_high_values(df)
    df = df.sort_values(KEY).reset_index(drop=True)

    report["rows_clean"] = len(df)
    report["rows_removed_total"] = report["rows_raw"] - report["rows_clean"]
    report["missing_rate_clean_pct"] = missing_rate(df)
    report["negative_target_kept"] = int((df[TARGET] < 0).sum())
    report["high_flag"] = {
        "rule": f"{TARGET} > Q3 + {HIGH_FLAG_IQR_FACTOR:g} * IQR",
        "threshold_min": round(high_threshold, 2),
        "rows_flagged": int(df[HIGH_FLAG_COLUMN].sum()),
    }
    report["month_range"] = [
        df["month"].min().strftime("%Y-%m"),
        df["month"].max().strftime("%Y-%m"),
    ]
    return df, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean the SNCF TGV regularity dataset.")
    parser.add_argument("--input", type=Path, default=RAW_PATH)
    parser.add_argument("--output", type=Path, default=CLEAN_PATH)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    args = parser.parse_args()

    raw = pd.read_csv(args.input, sep=";")
    df, report = clean(raw)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(f"Raw rows: {report['rows_raw']}")
    for rule, n in report["rows_removed"].items():
        print(f"  removed by {rule}: {n}")
    print(f"Clean rows: {report['rows_clean']} (removed {report['rows_removed_total']})")
    print(f"Negative target values kept: {report['negative_target_kept']}")
    flag = report["high_flag"]
    print(f"High values flagged ({flag['rule']} = {flag['threshold_min']}): {flag['rows_flagged']}")
    print(f"Saved {args.output} and {args.report}")


if __name__ == "__main__":
    main()
