"""Engineer Rabi-season weather features from NASA POWER daily data and merge with ICRISAT wheat yield.

ICRISAT Agricultural-Year Alignment (India July-June Calendar):
  For wheat (a Rabi crop), ICRISAT row `year = Y` denotes agricultural year Y-(Y+1):
  - Sowing: November Y
  - Vegetative / Flowering / Grain-fill: December Y through March (Y+1)
  - Harvest: April (Y+1)

  This script also prints an empirical sanity check comparing both alignment conventions
  against the largest historical yield shock (2014: -821.12 kg/ha drop across Haryana).

Inputs:
  - datasets/processed/haryana_wheat_yield_processed.csv  (280 rows, 1978-2017)
  - datasets/raw/weather/haryana_daily_weather_nasa_1981_2018.csv (95,438 rows, 1981-2018)

Output:
  - datasets/processed/haryana_wheat_yield_with_weather.csv (259 rows, 1981-2017)

No missing weather values are fabricated: agricultural years 1978-1980 are excluded because
NASA POWER daily records begin on 1981-01-01.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
YIELD_PATH = ROOT_DIR / "datasets" / "processed" / "haryana_wheat_yield_processed.csv"
DAILY_WEATHER_PATH = (
    ROOT_DIR / "datasets" / "raw" / "weather" / "haryana_daily_weather_nasa_1981_2018.csv"
)
OUTPUT_PATH = ROOT_DIR / "datasets" / "processed" / "haryana_wheat_yield_with_weather.csv"


def assign_rabi_agri_year(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only Rabi wheat months (Nov-Apr) and assign Indian agricultural year Y-(Y+1).

    - Nov (11), Dec (12) of calendar year Y  -> agri_year = Y
    - Jan (1), Feb (2), Mar (3), Apr (4) of calendar year Y+1 -> agri_year = Y
    """
    rabi = df.loc[df["date"].dt.month.isin([11, 12, 1, 2, 3, 4])].copy()
    month = rabi["date"].dt.month
    cal_year = rabi["date"].dt.year
    rabi["agri_year"] = cal_year.where(month.isin([11, 12]), cal_year - 1)
    rabi["month"] = month
    return rabi


def aggregate_rabi_features(rabi_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily weather into domain-meaningful Rabi-season wheat features."""
    records: list[dict] = []

    for (district, agri_year), grp in rabi_df.groupby(["district", "agri_year"]):
        # Only keep complete Rabi seasons (expected 181 days, or 182 in leap years)
        if len(grp) < 180:
            continue

        feb_mar = grp.loc[grp["month"].isin([2, 3])]
        mar = grp.loc[grp["month"] == 3]
        dec_jan = grp.loc[grp["month"].isin([12, 1])]

        records.append(
            {
                "district": district,
                "year": int(agri_year),
                "rabi_days": int(len(grp)),
                "rabi_temp_mean_c": grp["temp_mean_c"].mean(),
                "rabi_temp_max_mean_c": grp["temp_max_c"].mean(),
                "rabi_temp_min_mean_c": grp["temp_min_c"].mean(),
                "rabi_precip_total_mm": grp["precip_mm"].sum(),
                "rabi_humidity_mean_pct": grp["humidity_pct"].mean(),
                # IMD rainy-day threshold (>= 2.5 mm/day) and heavy-rain lodging proxy
                "rabi_rainy_days": int((grp["precip_mm"] >= 2.5).sum()),
                "rabi_heavy_rain_days": int((grp["precip_mm"] >= 15.0).sum()),
                # Grain-filling stage (Feb-Mar) sensitivity
                "feb_mar_temp_max_mean_c": feb_mar["temp_max_c"].mean(),
                "feb_mar_precip_total_mm": feb_mar["precip_mm"].sum(),
                # Terminal heat stress in March and cold stress in Dec-Jan
                "mar_heat_days_gt35": int((mar["temp_max_c"] >= 35.0).sum()),
                "dec_jan_cold_days_lt4": int((dec_jan["temp_min_c"] <= 4.0).sum()),
            }
        )

    features_df = pd.DataFrame(records)
    return features_df.sort_values(["district", "year"]).reset_index(drop=True)


def run_alignment_sanity_check(merged_df: pd.DataFrame, yield_df: pd.DataFrame) -> None:
    """Empirically verify agricultural-year alignment around the 2014 yield crash."""
    print("\n=== Empirical Alignment Check (Haryana 7-District Mean, 2011–2016) ===")
    summary = (
        merged_df.loc[merged_df["year"].between(2011, 2016)]
        .groupby("year")
        .agg(
            mean_yield=("yield_kg_per_ha", "mean"),
            feb_mar_rain_mm=("feb_mar_precip_total_mm", "mean"),
            rabi_rain_mm=("rabi_precip_total_mm", "mean"),
            rabi_humidity_pct=("rabi_humidity_mean_pct", "mean"),
            mar_heat_days=("mar_heat_days_gt35", "mean"),
        )
        .round(2)
    )
    print(summary)

    # Compare simple correlation of year-over-year yield change vs Feb-Mar rain
    yearly = (
        merged_df.groupby("year")
        .agg(
            mean_yield=("yield_kg_per_ha", "mean"),
            feb_mar_rain=("feb_mar_precip_total_mm", "mean"),
            rabi_rain=("rabi_precip_total_mm", "mean"),
            feb_mar_tmax=("feb_mar_temp_max_mean_c", "mean"),
            mar_heat_days=("mar_heat_days_gt35", "mean"),
        )
        .sort_index()
    )
    yearly["yield_yoy"] = yearly["mean_yield"].diff()

    # Also test alternative (+1yr) shift: Nov (Y-1) - Apr Y
    shifted = yearly[["feb_mar_rain", "rabi_rain", "feb_mar_tmax", "mar_heat_days"]].shift(1)

    print("\n--- Correlation with Annual YoY Yield Change (7-District Mean) ---")
    print("A. Official ICRISAT convention (year=Y -> Rabi Nov Y to Apr Y+1):")
    for col in ["feb_mar_rain", "rabi_rain", "feb_mar_tmax", "mar_heat_days"]:
        r = yearly["yield_yoy"].corr(yearly[col])
        print(f"   r(yield_yoy, {col:<14}) = {r:+.3f}")

    print("B. Alternative harvest-year shift (year=Y -> Rabi Nov Y-1 to Apr Y):")
    for col in ["feb_mar_rain", "rabi_rain", "feb_mar_tmax", "mar_heat_days"]:
        r = yearly["yield_yoy"].corr(shifted[col])
        print(f"   r(yield_yoy, {col:<14}) = {r:+.3f}")

    # Confirm exact excluded years
    excluded_years = sorted(set(yield_df["year"]) - set(merged_df["year"]))
    print(f"\nExcluded yield years (no complete NASA POWER Rabi season): {excluded_years}")


def main() -> None:
    assert YIELD_PATH.exists(), f"Missing yield CSV: {YIELD_PATH}"
    assert DAILY_WEATHER_PATH.exists(), f"Missing daily weather CSV: {DAILY_WEATHER_PATH}"

    yield_df = pd.read_csv(YIELD_PATH)
    daily_df = pd.read_csv(DAILY_WEATHER_PATH, parse_dates=["date"])

    # Build Rabi features (complete Nov-Apr seasons only)
    rabi_df = assign_rabi_agri_year(daily_df)
    weather_features = aggregate_rabi_features(rabi_df)

    # Inner join keeps only genuinely aligned (district, year) pairs (1981-2017)
    merged = yield_df.merge(
        weather_features,
        on=["district", "year"],
        how="inner",
        validate="one_to_one",
    )
    merged = merged.sort_values(["district", "year"]).reset_index(drop=True)

    # Round continuous weather columns neatly without losing meaningful precision
    float_cols = [
        "rabi_temp_mean_c",
        "rabi_temp_max_mean_c",
        "rabi_temp_min_mean_c",
        "rabi_precip_total_mm",
        "rabi_humidity_mean_pct",
        "feb_mar_temp_max_mean_c",
        "feb_mar_precip_total_mm",
    ]
    merged[float_cols] = merged[float_cols].round(3)

    # Drop diagnostic rabi_days column before saving model-ready dataset
    model_df = merged.drop(columns=["rabi_days"])
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    model_df.to_csv(OUTPUT_PATH, index=False)

    print("=== Merged Yield + Weather Dataset Summary ===")
    print(f"Saved CSV      : {OUTPUT_PATH}")
    print(f"Shape          : {model_df.shape[0]} rows x {model_df.shape[1]} columns")
    print(f"Districts      : {model_df['district'].nunique()}")
    print(f"Year range     : {model_df['year'].min()} to {model_df['year'].max()}")
    print(f"Missing values : {int(model_df.isnull().sum().sum())}")
    print(f"Rabi days range: {merged['rabi_days'].min()} to {merged['rabi_days'].max()}")
    print("\n--- Columns ---")
    print(list(model_df.columns))

    run_alignment_sanity_check(merged, yield_df)

    print("\n--- Feature Correlations with Raw Yield (Pearson) ---")
    numeric_cols = [c for c in model_df.columns if c not in ("district",)]
    print(model_df[numeric_cols].corr()["yield_kg_per_ha"].sort_values(ascending=False).round(3))


if __name__ == "__main__":
    main()
