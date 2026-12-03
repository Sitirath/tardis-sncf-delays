"""Download the SNCF open dataset "Régularité mensuelle TGV par liaisons".

Source: SNCF Voyageurs, https://ressources.data.sncf.com/explore/dataset/regularite-mensuelle-tgv-aqst/
License: Open Database License (ODbL).

Usage:
    python scripts/download_data.py [--output data/raw/regularite-mensuelle-tgv-aqst.csv]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import requests

DATASET_ID = "regularite-mensuelle-tgv-aqst"
EXPORT_URL = (
    f"https://ressources.data.sncf.com/api/explore/v2.1/catalog/datasets/{DATASET_ID}/exports/csv"
)
DEFAULT_OUTPUT = Path("data/raw") / f"{DATASET_ID}.csv"


def download(output: Path, timeout: int = 120) -> Path:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    path = download(args.output)
    print(f"Saved {path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
