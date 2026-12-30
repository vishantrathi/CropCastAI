"""Backtest exact calendar-day prices and publish a historical forecast snapshot."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRICES = ROOT / "datasets/raw/haryana_wheat_prices_ceda.csv"
DEFAULT_OUTPUT = ROOT / "artifacts/price_prediction/snapshot.json"
HORIZONS = (7, 15, 30)
KEY = ["state_name", "district_name", "market_id", "market_name", "cmdty", "variety"]
FEATURES = ["last", "lag7", "lag30", "median7", "median30", "gap", "year_sin", "year_cos"]
MODEL_VERSION = "price_v1.0.0"


def load_prices(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, dtype={"market_id": str})
    required = set(KEY + ["t", "p_min", "p_max", "p_modal"])
    if missing := required.difference(raw.columns):
        raise ValueError(f"Missing CEDA columns: {sorted(missing)}")
    raw["t"] = pd.to_datetime(raw["t"], format="%Y-%m-%d", errors="coerce")
    bounds = ["p_min", "p_modal", "p_max"]
    raw[bounds] = raw[bounds].apply(pd.to_numeric, errors="coerce")
    raw[KEY] = raw[KEY].apply(lambda col: col.astype("string").str.strip().replace("", pd.NA))
    raw = raw.dropna(subset=KEY + ["t", *bounds])
    raw = raw.loc[
        np.isfinite(raw[bounds]).all(axis=1) & raw.p_min.gt(0)
        & raw.p_min.le(raw.p_modal) & raw.p_modal.le(raw.p_max)
    ].drop_duplicates(subset=KEY + ["t", *bounds])
    # Discard conflicting reports since these exports lack a revision timestamp.
    return raw.loc[~raw.duplicated(KEY + ["t"], keep=False)].sort_values("t")


def daily_features(observed: pd.Series, end: pd.Timestamp) -> pd.DataFrame:
    days = pd.date_range(observed.index.min(), end, freq="D")
    values = observed.reindex(days)
    last_date = pd.Series(days, index=days).where(values.notna()).ffill()
    gap = (pd.Series(days, index=days) - last_date).dt.days
    trailing = values.ffill(limit=7)
    return pd.DataFrame({
        "observed": values,
        "last": trailing,
        "lag7": trailing.shift(7),
        "lag30": trailing.shift(30),
        "median7": values.rolling(7, min_periods=1).median(),
        "median30": values.rolling(30, min_periods=1).median(),
        "gap": gap,
        "year_sin": np.sin(2 * np.pi * days.day_of_year / 365.25),
        "year_cos": np.cos(2 * np.pi * days.day_of_year / 365.25),
    }, index=days)


def measure(frame: pd.DataFrame, forecast: np.ndarray, radius: float) -> dict:
    errors = forecast - frame.target.to_numpy()
    denominator = np.abs(forecast) + np.abs(frame.target.to_numpy())
    smape = np.divide(2 * np.abs(errors), denominator, out=np.zeros_like(errors), where=denominator > 0)
    return {
        "n": len(frame),
        "mae": round(float(np.abs(errors).mean()), 2),
        "rmse": round(float(np.sqrt(np.square(errors).mean())), 2),
        "smape_pct": round(float(100 * smape.mean()), 2),
        "wape_pct": round(float(100 * np.abs(errors).sum() / frame.target.sum()), 2),
        "direction_pct": round(float(100 * (np.sign(forecast - frame["last"]) ==
                                               np.sign(frame.target - frame["last"])).mean()), 2),
        "coverage_pct": round(float(100 * (np.abs(errors) <= radius).mean()), 2),
    }


def build_snapshot(prices: pd.DataFrame, source_mode: str) -> dict:
    if prices.empty:
        raise ValueError("No valid prices were available")
    cutoff = prices.t.max()
    start = prices.t.min()
    span = (cutoff - start).days
    train_end = start + pd.Timedelta(days=int(span * .45))
    validation_end = start + pd.Timedelta(days=int(span * .65))
    calibration_end = start + pd.Timedelta(days=int(span * .82))
    panel = []
    serving = []
    for key, group in prices.groupby(KEY, observed=True):
        if len(group) < 5:
            continue
        frame = daily_features(group.set_index("t").p_modal, cutoff)
        panel.append(frame)
        origin = frame.iloc[-1]
        if pd.notna(origin["last"]) and origin.gap <= 7:
            serving.append((key, group, origin))
    if not panel:
        raise ValueError("No series has at least five valid observations")

    markets = {}
    evaluation = []
    for horizon in HORIZONS:
        labelled = []
        for frame in panel:
            examples = frame.assign(target=frame.observed.shift(-horizon))
            examples = examples.loc[examples["last"].notna() & examples.target.notna()]
            labelled.append(examples.assign(target_date=examples.index + pd.Timedelta(days=horizon)))
        data = pd.concat(labelled)
        train = data.loc[data.target_date <= train_end]
        validation = data.loc[(data.index > train_end) & (data.target_date <= validation_end)]
        calibration = data.loc[(data.index > validation_end) & (data.target_date <= calibration_end)]
        test = data.loc[data.index > calibration_end]
        if min(map(len, (train, validation, calibration, test))) < 5:
            raise ValueError(f"Insufficient observed labels across splits for {horizon}-day horizon")

        model = XGBRegressor(n_estimators=160, max_depth=3, learning_rate=0.05,
                             min_child_weight=8, random_state=42, n_jobs=2)
        model.fit(train[FEATURES], train.target - train["last"])
        predictors = {
            "Last observed price": lambda rows: rows["last"].to_numpy(),
            "Trailing 30-day median": lambda rows: rows.median30.to_numpy(),
            "Direct XGBoost": lambda rows: (rows["last"] + model.predict(rows[FEATURES])).to_numpy(),
        }
        winner = min(predictors, key=lambda name: np.abs(
            predictors[name](validation) - validation.target.to_numpy()).mean())

        radii = {}
        for name, predict in predictors.items():
            errors = np.abs(predict(calibration) - calibration.target.to_numpy())
            radii[name] = float(np.quantile(errors, min(1, np.ceil((len(errors) + 1) * .9) / len(errors)),
                                             method="higher"))
            evaluation.append({"horizon": horizon, "model": name, "selected": name == winner,
                               **measure(test, predict(test), radii[name])})

        for key, group, origin in serving:
            state, district, market_id, name, crop, variety = key
            series_id = json.dumps([state, market_id, crop, variety], ensure_ascii=False, separators=(",", ":"))
            market = markets.setdefault(series_id, {
                "id": series_id, "state": state, "district": district, "name": name,
                "crop": crop, "variety": variety, "last_report": group.t.max().date().isoformat(),
                "coverage_start": group.t.min().date().isoformat(),
                "observation_count": len(group),
                "history": [{"date": day.date().isoformat(), "price": float(price)}
                            for day, price in group.loc[group.t >= cutoff - pd.Timedelta(days=365),
                                                        ["t", "p_modal"]].itertuples(index=False, name=None)],
                "forecasts": [],
            })
            point = float(max(0, predictors[winner](pd.DataFrame([origin]))[0]))
            radius = radii[winner]
            market["forecasts"].append({
                "horizon": horizon, "date": (cutoff + pd.Timedelta(days=horizon)).date().isoformat(),
                "price": round(point, 2), "low": round(max(0, point - radius), 2),
                "high": round(point + radius, 2), "model": winner,
            })

    return {
        "source_mode": source_mode, "model_version": MODEL_VERSION,
        "as_of": cutoff.date().isoformat(), "unit": "INR/quintal",
        "source": "CEDA / AGMARKNET",
        "splits": {"train_through": str(train_end.date()), "validation_through": str(validation_end.date()),
                   "calibration_through": str(calibration_end.date()), "test_through": str(cutoff.date())},
        "valid_rows": len(prices), "markets": list(markets.values()), "evaluation": evaluation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, default=DEFAULT_PRICES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    prices = load_prices(args.prices)
    snapshot = build_snapshot(prices, "historical")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staging = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    try:
        staging.write_text(json.dumps(snapshot, allow_nan=False), encoding="utf-8")
        staging.replace(args.output)
    finally:
        staging.unlink(missing_ok=True)
    print(f"{snapshot['source_mode']} snapshot: {snapshot['valid_rows']} valid rows, "
          f"{len(snapshot['markets'])} current series as of {snapshot['as_of']}.")


if __name__ == "__main__":
    main()
