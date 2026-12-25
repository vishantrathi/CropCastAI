"""Fetch genuine daily agroclimatology data from the NASA POWER API for Haryana districts.

Source API : https://power.larc.nasa.gov/api/temporal/daily/point
Community  : AG (Agroclimatology)
Pricing    : Free (US Government Open Data); no API key required
Rate Limit : Fair-use server-side throttling (script caches JSON and sleeps between calls)
Date Range : 1981-01-01 to 2018-04-30 (covers ICRISAT agricultural years 1981-82 through 2017-18)

Note: ICRISAT's earliest wheat yield rows (1978-1980) predate NASA POWER's 1981-01-01 start date.
No weather values are fabricated or backfilled for 1978-1980.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# Project directories
ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_WEATHER_DIR = ROOT_DIR / "datasets" / "raw" / "weather"
JSON_CACHE_DIR = RAW_WEATHER_DIR / "nasa_power_json"
COMBINED_DAILY_CSV = RAW_WEATHER_DIR / "haryana_daily_weather_nasa_1981_2018.csv"

NASA_POWER_DAILY_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
START_DATE = "19810101"
END_DATE = "20180430"  # Covers Rabi 2017-18 (Nov 2017 - Apr 2018)
PARAMETERS = ("T2M", "T2M_MAX", "T2M_MIN", "PRECTOTCORR", "RH2M")

# District HQ coordinates (latitude, longitude in decimal degrees)
# Keys match the exact 'district' spelling in datasets/processed/haryana_wheat_yield_processed.csv
DISTRICT_COORDS: dict[str, tuple[float, float]] = {
    "Ambala": (30.3610, 76.7978),
    "Gurgaon": (28.4595, 77.0266),
    "Hissar": (29.1492, 75.7217),
    "Jind": (29.3105, 76.3068),
    "Karnal": (29.6857, 76.9905),
    "Mahendragarh / Narnaul": (28.0400, 76.1100),
    "Rohtak": (28.8945, 76.5892),
}

REQUEST_TIMEOUT_SEC = 90
DELAY_BETWEEN_DISTRICTS_SEC = 2.0
MAX_RETRIES = 3


def district_slug(name: str) -> str:
    """Convert a district display name into a filesystem-safe filename stem."""
    return (
        name.lower()
        .replace("/", "_")
        .replace(" ", "_")
        .replace("__", "_")
        .strip("_")
    )


def fetch_district_json(
    district: str,
    lat: float,
    lon: float,
    force_refresh: bool = False,
) -> dict:
    """Download and cache one district's daily weather payload from NASA POWER."""
    JSON_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = JSON_CACHE_DIR / f"{district_slug(district)}_{START_DATE}_{END_DATE}.json"

    if cache_path.exists() and not force_refresh:
        print(f"[CACHE] Loading {district} from {cache_path.name}")
        return json.loads(cache_path.read_text(encoding="utf-8"))

    query = urllib.parse.urlencode(
        {
            "parameters": ",".join(PARAMETERS),
            "community": "AG",
            "longitude": f"{lon:.4f}",
            "latitude": f"{lat:.4f}",
            "start": START_DATE,
            "end": END_DATE,
            "format": "JSON",
        }
    )
    url = f"{NASA_POWER_DAILY_URL}?{query}"

    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            print(
                f"[FETCH] {district} (lat={lat:.4f}, lon={lon:.4f}) "
                f"— attempt {attempt}/{MAX_RETRIES}..."
            )
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "CropCast-AI-Academic-Project/1.0"},
            )
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SEC) as response:
                raw_text = response.read().decode("utf-8")
            payload = json.loads(raw_text)

            # Basic payload structure validation before caching
            if "properties" not in payload or "parameter" not in payload["properties"]:
                raise ValueError(f"Unexpected NASA POWER response schema for {district}.")

            cache_path.write_text(raw_text, encoding="utf-8")
            print(f"[SAVED] Cached JSON: {cache_path.name}")
            return payload

        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            wait_sec = 3.0 * attempt
            print(f"[WARN]  Attempt {attempt} failed for {district}: {exc}")
            if attempt < MAX_RETRIES:
                print(f"        Retrying in {wait_sec:.0f}s...")
                time.sleep(wait_sec)

    raise RuntimeError(f"Failed to fetch NASA POWER data for {district}: {last_error}")


def payload_to_dataframe(district: str, lat: float, lon: float, payload: dict) -> pd.DataFrame:
    """Parse one NASA POWER JSON payload into a clean daily DataFrame."""
    fill_value = float(payload.get("header", {}).get("fill_value", -999))
    param_dict = payload["properties"]["parameter"]

    df = pd.DataFrame({param: param_dict[param] for param in PARAMETERS})
    df.index.name = "date_str"
    df = df.reset_index()

    df["date"] = pd.to_datetime(df["date_str"], format="%Y%m%d")
    df.drop(columns=["date_str"], inplace=True)

    # Replace NASA POWER missing-value sentinel (typically -999) with NaN
    for param in PARAMETERS:
        df[param] = pd.to_numeric(df[param], errors="coerce")
        df.loc[df[param] == fill_value, param] = np.nan

    df.insert(0, "district", district)
    df["latitude"] = lat
    df["longitude"] = lon

    # Friendly snake_case names with explicit units
    df.rename(
        columns={
            "T2M": "temp_mean_c",
            "T2M_MAX": "temp_max_c",
            "T2M_MIN": "temp_min_c",
            "PRECTOTCORR": "precip_mm",
            "RH2M": "humidity_pct",
        },
        inplace=True,
    )

    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def main() -> None:
    RAW_WEATHER_DIR.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []

    districts = list(DISTRICT_COORDS.items())
    for idx, (district, (lat, lon)) in enumerate(districts):
        payload = fetch_district_json(district, lat, lon)
        district_df = payload_to_dataframe(district, lat, lon, payload)
        frames.append(district_df)

        # Be polite to the public API between uncached requests
        if idx < len(districts) - 1:
            time.sleep(DELAY_BETWEEN_DISTRICTS_SEC)

    combined = pd.concat(frames, ignore_index=True)
    combined.sort_values(["district", "date"], inplace=True)
    combined.reset_index(drop=True, inplace=True)

    combined.to_csv(COMBINED_DAILY_CSV, index=False)

    print("\n=== NASA POWER Daily Weather Ingestion Summary ===")
    print(f"Saved combined CSV : {COMBINED_DAILY_CSV}")
    print(f"Total rows         : {len(combined):,}")
    print(f"Districts          : {combined['district'].nunique()}")
    print(f"Date range         : {combined['date'].min().date()} to {combined['date'].max().date()}")
    print("\n--- Rows per District ---")
    print(combined["district"].value_counts().sort_index())
    print("\n--- Missing Values per Column (after replacing fill_value) ---")
    print(combined.isnull().sum())
    print("\n--- Overall Weather Summary ---")
    weather_cols = ["temp_mean_c", "temp_max_c", "temp_min_c", "precip_mm", "humidity_pct"]
    print(combined[weather_cols].describe().round(2).T[["min", "mean", "50%", "max"]])


if __name__ == "__main__":
    main()
