"""Download the SNCF open dataset and make sure the clean file exists.

Source: SNCF Voyageurs, « Régularité mensuelle TGV par liaisons »,
https://ressources.data.sncf.com/explore/dataset/regularite-mensuelle-tgv-aqst/
License: Open Database License (ODbL).

Usage:
    python -m tardis.data            # download the raw CSV
    python -m tardis.data --clean    # download if needed, then clean
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import requests

from tardis.cleaning import CLEAN_PATH, RAW_PATH, REPORT_PATH, clean

DATASET_ID = "regularite-mensuelle-tgv-aqst"
SOURCE_URL = f"https://ressources.data.sncf.com/explore/dataset/{DATASET_ID}/"
EXPORT_URL = (
    f"https://ressources.data.sncf.com/api/explore/v2.1/catalog/datasets/{DATASET_ID}/exports/csv"
)
LICENSE = "Open Database License (ODbL)"
LICENSE_URL = "https://opendatacommons.org/licenses/odbl/1-0/"


def download(output: Path = RAW_PATH, timeout: int = 120) -> Path:
    """Download the full dataset as a semicolon-separated CSV file."""
    output.parent.mkdir(parents=True, exist_ok=True)
    params = {"delimiter": ";", "with_bom": "false"}
    with requests.get(EXPORT_URL, params=params, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        tmp = output.with_suffix(".part")
        with tmp.open("wb") as fh:
            for chunk in response.iter_content(chunk_size=1 << 16):
                fh.write(chunk)
        tmp.replace(output)
    return output


def ensure_clean_data(
    raw_path: Path = RAW_PATH, clean_path: Path = CLEAN_PATH, report_path: Path = REPORT_PATH
) -> Path:
    """Return the clean CSV, downloading and cleaning the source first if it is missing."""
    if clean_path.exists():
        return clean_path
    if not raw_path.exists():
        download(raw_path)
    df, report = clean(pd.read_csv(raw_path, sep=";"))
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(clean_path, index=False)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return clean_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download (and optionally clean) the dataset.")
    parser.add_argument("--output", type=Path, default=RAW_PATH)
    parser.add_argument("--clean", action="store_true", help="also produce the clean file")
    args = parser.parse_args()
    if args.clean:
        print(f"Clean data: {ensure_clean_data(raw_path=args.output)}")
    else:
        path = download(args.output)
        print(f"Saved {path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
