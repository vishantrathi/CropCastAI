"""Download and audit genuine WFP / HDX India Food Prices CSV for Haryana wheat.

Official Dataset Page : https://data.humdata.org/dataset/wfp-food-prices-for-india
Direct CSV Resource   : UN OCHA HDX (origin: Dept. of Consumer Affairs, Govt. of India)
Pricing & Auth        : 100% Free; no API key or registration required
Frequency             : Monthly (supports 1-month-ahead forecasting, NOT 7-day daily)
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_PRICES_DIR = ROOT_DIR / "datasets" / "raw" / "prices"
RAW_WFP_CSV = RAW_PRICES_DIR / "wfp_food_prices_ind.csv"
HARYANA_WHEAT_RAW_CSV = RAW_PRICES_DIR / "haryana_wheat_prices_wfp_raw.csv"

WFP_CSV_URL = (
    "https://data.humdata.org/dataset/dc663585-4b6f-46ae-a6d6-b2f3e4ea32b5/"
    "resource/3b1ff071-6b01-4998-aa62-2f3efb5d4888/download/wfp_food_prices_ind.csv"
)


def download_csv(force: bool = False) -> None:
    RAW_PRICES_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_WFP_CSV.exists() and not force:
        print(f"[CACHE] Using existing file: {RAW_WFP_CSV} ({RAW_WFP_CSV.stat().st_size:,} bytes)")
        return

    print(f"[DOWNLOAD] Fetching WFP India Food Prices CSV...")
    req = urllib.request.Request(
        WFP_CSV_URL,
        headers={"User-Agent": "CropCast-AI-Academic-Project/1.0"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        RAW_WFP_CSV.write_bytes(resp.read())
    print(f"[SAVED] {RAW_WFP_CSV} ({RAW_WFP_CSV.stat().st_size:,} bytes)")


def main() -> None:
    download_csv()

    # HDX/WFP CSVs include a second HXL hashtag metadata row (index 1); skip it cleanly
    df = pd.read_csv(RAW_WFP_CSV, skiprows=[1], low_memory=False)
    print("\n=== Full WFP India CSV Summary ===")
    print(f"Shape   : {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Columns : {list(df.columns)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    # Inspect all Haryana wheat records (and wheat flour separately so we don't mix!)
    haryana = df.loc[df["admin1"].astype(str).str.strip().str.lower() == "haryana"].copy()
    print(f"\nHaryana total rows (all commodities): {len(haryana):,}")
    print("Haryana wheat-related commodities:")
    wheat_like = haryana.loc[
        haryana["commodity"].astype(str).str.contains("wheat", case=False, na=False)
    ].copy()
    print(wheat_like.groupby(["commodity", "pricetype", "unit"]).agg(
        rows=("price", "count"),
        start=("date", "min"),
        end=("date", "max"),
        min_price=("price", "min"),
        max_price=("price", "max"),
    ))

    # Filter specifically to Haryana raw Wheat (exclude Wheat flour)
    wheat = wheat_like.loc[
        wheat_like["commodity"].astype(str).str.strip().str.lower() == "wheat"
    ].copy()
    print(f"\n--- Haryana 'Wheat' (grain only) Market Coverage ---")
    if wheat.empty:
        print("No exact 'Wheat' grain rows found for Haryana!")
    else:
        print(
            wheat.groupby(["market", "pricetype", "unit"]).agg(
                rows=("price", "count"),
                start=("date", "min"),
                end=("date", "max"),
                mean_price=("price", "mean"),
            ).round(2)
        )
        wheat = wheat.sort_values(["market", "pricetype", "date"]).reset_index(drop=True)
        wheat.to_csv(HARYANA_WHEAT_RAW_CSV, index=False)
        print(f"\nSaved Haryana Wheat subset: {HARYANA_WHEAT_RAW_CSV} ({len(wheat):,} rows)")

    # Also check overall India 'Wheat' Wholesale coverage across states (for comparison)
    india_wheat_ws = df.loc[
        (df["commodity"].astype(str).str.strip().str.lower() == "wheat")
        & (df["pricetype"].astype(str).str.strip().str.lower() == "wholesale")
    ]
    print(f"\nIndia 'Wheat' Wholesale rows total: {len(india_wheat_ws):,}")
    if not india_wheat_ws.empty:
        print("Top 10 states by Wheat Wholesale row count:")
        print(india_wheat_ws["admin1"].value_counts().head(10))


if __name__ == "__main__":
    main()
