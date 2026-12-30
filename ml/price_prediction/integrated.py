"""Compare matched price-only and point-in-time yield-augmented price models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from ml.price_prediction.train import FEATURES, HORIZONS, KEY, ROOT, daily_features

YIELD_FILE = ROOT / "datasets/processed/haryana_wheat_yield_with_weather.csv"
OUTPUT_DIR = ROOT / "artifacts/price_prediction"
PRICE_BOUNDS = ["p_min", "p_modal", "p_max"]
PRICE_REQUIRED = set(KEY + ["t", *PRICE_BOUNDS, "available_at"])
YIELD_REQUIRED = {"district", "year", "yield_kg_per_ha", "available_at"}


def _district_key(value: object) -> str:
    return " ".join(str(value).strip().casefold().split())


def build_paired_panel(prices: pd.DataFrame, yields: pd.DataFrame, horizon: int) -> pd.DataFrame:
    if horizon not in HORIZONS:
        raise ValueError(f"Horizon must be one of {HORIZONS}")
    if missing := PRICE_REQUIRED.difference(prices.columns):
        raise ValueError(f"Price source lacks point-in-time fields: {sorted(missing)}")
    if missing := YIELD_REQUIRED.difference(yields.columns):
        raise ValueError(f"Yield source lacks point-in-time fields: {sorted(missing)}")

    price_rows = prices.copy()
    price_rows[KEY] = price_rows[KEY].apply(
        lambda column: column.astype("string").str.strip().replace("", pd.NA)
    )
    price_rows["t"] = pd.to_datetime(price_rows["t"], errors="coerce").dt.normalize()
    price_rows["available_at"] = pd.to_datetime(price_rows["available_at"], errors="coerce", utc=True)
    price_rows[PRICE_BOUNDS] = price_rows[PRICE_BOUNDS].apply(pd.to_numeric, errors="coerce")
    if price_rows[KEY + ["t", "available_at", *PRICE_BOUNDS]].isna().any().any():
        raise ValueError("Price source contains invalid keys, dates, availability timestamps, or prices")
    if not np.isfinite(price_rows[PRICE_BOUNDS]).all().all():
        raise ValueError("Market prices must be finite")
    if (price_rows["p_min"].le(0) | price_rows["p_min"].gt(price_rows["p_modal"])
            | price_rows["p_modal"].gt(price_rows["p_max"])).any():
        raise ValueError("Market prices must satisfy 0 < minimum <= modal <= maximum")
    if price_rows.duplicated(KEY + ["t"]).any():
        raise ValueError("Price source has duplicate market-series dates")
    price_rows = price_rows.loc[
        price_rows["state_name"].astype("string").str.strip().str.casefold().eq("haryana")
        & price_rows["cmdty"].astype("string").str.strip().str.casefold().eq("wheat")
    ].copy()
    if price_rows.empty:
        raise ValueError("No Haryana wheat market observations are available for the yield panel")
    price_rows["district_key"] = price_rows["district_name"].map(_district_key)

    yield_rows = yields.copy()
    yield_rows["district"] = yield_rows["district"].astype("string").str.strip().replace("", pd.NA)
    yield_rows["available_at"] = pd.to_datetime(yield_rows["available_at"], errors="coerce", utc=True)
    yield_rows["year"] = pd.to_numeric(yield_rows["year"], errors="coerce")
    yield_rows["yield_kg_per_ha"] = pd.to_numeric(yield_rows["yield_kg_per_ha"], errors="coerce")
    if yield_rows[["district", "year", "available_at", "yield_kg_per_ha"]].isna().any().any():
        raise ValueError("Yield source contains invalid district, year, release timestamp, or yield")
    if not np.isfinite(yield_rows["year"]).all() or not np.equal(yield_rows["year"] % 1, 0).all():
        raise ValueError("Yield years must be finite whole years")
    if not np.isfinite(yield_rows["yield_kg_per_ha"]).all() or not yield_rows["yield_kg_per_ha"].gt(0).all():
        raise ValueError("Yield observations must be finite and positive")
    yield_rows["district_key"] = yield_rows["district"].map(_district_key)
    yield_by_district = {
        district: rows.sort_values("available_at")
        for district, rows in yield_rows.groupby("district_key", sort=False)
    }

    examples = []
    for _, group in price_rows.groupby(KEY, sort=False, dropna=False):
        group = group.sort_values("t")
        district = group.iloc[0]["district_key"]
        releases = yield_by_district.get(district)
        if releases is None:
            continue
        prices_by_date = group.set_index("t")["p_modal"]
        for origin in group.itertuples(index=False):
            origin_date = origin.t
            target_date = origin_date + pd.Timedelta(days=horizon)
            target = prices_by_date.get(target_date)
            if target is None:
                continue

            known_prices = group.loc[
                group["available_at"].le(origin.available_at) & group["t"].le(origin_date)
            ]
            if known_prices.empty:
                continue
            features = daily_features(known_prices.set_index("t")["p_modal"], origin_date).iloc[-1]
            if pd.isna(features["last"]) or features["gap"] > 7:
                continue

            eligible_yields = releases.loc[
                releases["available_at"].lt(origin.available_at)
                & releases["year"].le(origin_date.year)
            ]
            if eligible_yields.empty:
                continue
            released_yield = eligible_yields.iloc[-1]
            examples.append({
                **{feature: float(features[feature]) for feature in FEATURES},
                "target": float(target),
                "market_series": json.dumps(
                    [origin.state_name, origin.market_id, origin.cmdty, origin.variety],
                    ensure_ascii=False, separators=(",", ":"),
                ),
                "district": group.iloc[0]["district_name"],
                "origin_at": origin.available_at,
                "origin_date": origin_date,
                "target_date": target_date,
                "yield_kg_per_ha": float(released_yield["yield_kg_per_ha"]),
                "yield_available_at": released_yield["available_at"],
            })
    return pd.DataFrame(examples, columns=FEATURES + [
        "target", "market_series", "district", "origin_at", "origin_date",
        "target_date", "yield_kg_per_ha", "yield_available_at",
    ])


def _measure(actual: np.ndarray, predicted: np.ndarray) -> dict:
    errors = predicted - actual
    denominator = np.abs(predicted) + np.abs(actual)
    smape = np.divide(2 * np.abs(errors), denominator, out=np.zeros_like(errors), where=denominator > 0)
    return {
        "mae": round(float(np.abs(errors).mean()), 2),
        "rmse": round(float(np.sqrt(np.square(errors).mean())), 2),
        "smape_pct": round(float(100 * smape.mean()), 2),
        "wape_pct": round(float(100 * np.abs(errors).sum() / np.abs(actual).sum()), 2),
    }


def evaluate_paired_models(panel: pd.DataFrame, horizon: int) -> tuple[dict, dict]:
    required = set(FEATURES + ["target", "target_date", "yield_kg_per_ha"])
    if missing := required.difference(panel.columns):
        raise ValueError(f"Paired panel is missing fields: {sorted(missing)}")
    rows = panel.dropna(subset=list(required)).sort_values("target_date").copy()
    dates = pd.Index(rows["target_date"].drop_duplicates().sort_values())
    if len(dates) < 10:
        raise ValueError("At least ten distinct target dates are required for a chronological holdout")
    split_index = max(1, int(len(dates) * 0.8))
    test_start = dates[split_index]
    earliest_test_origin = pd.Timestamp(test_start) - pd.Timedelta(days=horizon)
    train = rows.loc[rows["target_date"] < earliest_test_origin]
    test = rows.loc[rows["target_date"] >= test_start]
    if len(train) < 20 or len(test) < 10:
        raise ValueError("Paired chronological evaluation requires at least 20 training and 10 test rows")

    results = {}
    models = {}
    for name, features in (
        ("price_only", FEATURES),
        ("yield_augmented", FEATURES + ["yield_kg_per_ha"]),
    ):
        model = XGBRegressor(
            n_estimators=80, max_depth=2, learning_rate=0.04, min_child_weight=5,
            reg_lambda=10, random_state=42, n_jobs=2,
        )
        model.fit(train[features], train["target"] - train["last"])
        prediction = np.maximum(0, test["last"].to_numpy() + model.predict(test[features]))
        results[name] = {
            **_measure(test["target"].to_numpy(), prediction),
            "train_rows": len(train),
            "test_rows": len(test),
        }
        models[name] = {"model": model, "features": features}

    result = {
        "status": "evaluated",
        "horizon_days": horizon,
        "train_target_end": str(pd.Timestamp(train["target_date"].max()).date()),
        "test_origin_start": str(earliest_test_origin.date()),
        "test_target_start": str(pd.Timestamp(test_start).date()),
        "test_target_end": str(pd.Timestamp(test["target_date"].max()).date()),
        "purged_rows": len(rows) - len(train) - len(test),
        "price_only": results["price_only"],
        "yield_augmented": results["yield_augmented"],
        "mae_change_pct": round(
            100 * (results["yield_augmented"]["mae"] - results["price_only"]["mae"])
            / results["price_only"]["mae"], 2
        ) if results["price_only"]["mae"] else None,
        "selection_note": "Both models use the same point-in-time rows and chronological target-date holdout.",
    }
    return result, models


def run(prices_path: Path, yields_path: Path, output_dir: Path, horizon: int) -> dict:
    if not prices_path.is_file():
        raise FileNotFoundError(f"Validated market export is required: {prices_path}")
    if not yields_path.is_file():
        raise FileNotFoundError(f"Yield observations are required: {yields_path}")
    prices = pd.read_csv(prices_path, dtype={"market_id": str})
    yields = pd.read_csv(yields_path)
    panel = build_paired_panel(prices, yields, horizon)
    result, models = evaluate_paired_models(panel, horizon)
    result.update({
        "source_mode": "historical",
        "source": "CEDA / AGMARKNET price reports and ICRISAT yield observations",
        "paired_rows": len(panel),
        "market_series": int(panel["market_series"].nunique()),
        "matched_districts": sorted(panel["district"].unique().tolist()),
        "yield_feature": "Latest same-district observation released before each market forecast origin.",
    })
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "integrated_experiment.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    joblib.dump(models, output_dir / "integrated_models.joblib")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, default=ROOT / "datasets/raw/haryana_wheat_prices_ceda.csv")
    parser.add_argument("--yields", type=Path, default=YIELD_FILE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--horizon", type=int, choices=HORIZONS, default=7)
    args = parser.parse_args()
    result = run(args.prices, args.yields, args.output_dir, args.horizon)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
