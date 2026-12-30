from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[1]
YIELD_DIR = ROOT / "artifacts/yield_prediction"
PRICE_FILE = ROOT / "artifacts/price_prediction/snapshot.json"
METADATA = json.loads((YIELD_DIR / "model_metadata.json").read_text(encoding="utf-8"))
FEATURES = METADATA["numeric_features"][2:]


@lru_cache(maxsize=1)
def historical_yields() -> pd.DataFrame:
    return pd.read_csv(ROOT / "datasets/processed/haryana_wheat_yield_with_weather.csv")


@lru_cache(maxsize=1)
def yield_model():
    return joblib.load(YIELD_DIR / "yield_model_v1.joblib")


def price_snapshot() -> dict:
    path = Path(os.environ.get("CROPCAST_PRICE_SNAPSHOT", PRICE_FILE))
    try:
        version = path.stat().st_mtime_ns
    except FileNotFoundError:
        return {"source_mode": "unavailable", "as_of": None, "markets": [], "evaluation": []}
    snapshot = read_snapshot(path, version)
    if snapshot.get("source_mode") == "demo":
        return {"source_mode": "unavailable", "as_of": None, "markets": [], "evaluation": []}
    return snapshot


@lru_cache(maxsize=2)
def read_snapshot(path: Path, version: int) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def archive_snapshot() -> dict:
    path = Path(os.environ.get("CROPCAST_PRICE_ARCHIVE", PRICE_FILE.with_name("archive.json")))
    try:
        version = path.stat().st_mtime_ns
    except FileNotFoundError:
        return {"source_mode": "unavailable", "markets": [], "records": 0}
    return read_snapshot(path, version)


def weather_forecast(district: str) -> dict:
    path = Path(os.environ.get("CROPCAST_WEATHER_SNAPSHOT", ROOT / "artifacts/weather/open_meteo.json"))
    try:
        snapshot = read_snapshot(path, path.stat().st_mtime_ns)
    except FileNotFoundError:
        raise HTTPException(503, "No recent weather snapshot is available") from None
    age = datetime.now(timezone.utc) - datetime.fromisoformat(snapshot["fetched_at"])
    if not timedelta(0) <= age <= timedelta(hours=12):
        raise HTTPException(503, "The latest weather snapshot has expired")
    if district not in snapshot["districts"]:
        raise HTTPException(404, "District weather is unavailable")
    return {"source_mode": "live", "district": district, "source": snapshot["source"],
            "source_url": snapshot["source_url"], "fetched_at": snapshot["fetched_at"],
            "forecast": snapshot["districts"][district]}


class Inputs(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class YieldInputs(Inputs):
    district: str
    year: int = Field(ge=1981, le=2100)
    weather: dict[str, float] | None = None
    district_area_ha: float | None = Field(default=None, gt=0, le=5_000_000)

    @model_validator(mode="after")
    def check_weather(self):
        if self.weather is not None:
            if set(self.weather) != set(FEATURES):
                raise ValueError("Provide the complete set of seasonal weather features")
            for key, value in self.weather.items():
                if not np.isfinite(value):
                    raise ValueError("Weather values must be finite")
                if (key.endswith("_mm") or "days" in key) and value < 0:
                    raise ValueError("Rainfall and day counts must be nonnegative")
                if key.endswith("_pct") and not 0 <= value <= 100:
                    raise ValueError("Humidity must be between 0 and 100")
        return self


class PriceForecastInputs(Inputs):
    market_id: str = Field(min_length=1, max_length=300)
    horizon: Literal[7, 15, 30]


class IntegratedForecastInputs(Inputs):
    district: str = Field(min_length=1, max_length=120)
    market_id: str = Field(min_length=1, max_length=300)
    horizon: Literal[7, 15, 30]


def yield_model_frame(request: YieldInputs) -> tuple[pd.DataFrame, pd.DataFrame]:
    if request.district not in METADATA["valid_districts"]:
        raise HTTPException(422, "The model supports only the listed Haryana districts")
    rows = historical_yields().query("district == @request.district and year == @request.year")
    if rows.empty and (request.weather is None or request.district_area_ha is None):
        raise HTTPException(422, "Outside the archive, provide district cultivated area and all seasonal weather features")
    frame = rows.iloc[0].to_dict() if not rows.empty else {}
    if request.weather is not None:
        frame.update(request.weather)
    if request.district_area_ha is not None:
        frame["area_1000_ha"] = request.district_area_ha / 1000
    frame.update({"district": request.district, "year": request.year})
    return pd.DataFrame([frame])[METADATA["features"]], rows


def estimate_yield(request: YieldInputs) -> dict:
    frame, rows = yield_model_frame(request)
    value = max(0.0, float(yield_model().predict(frame)[0]))
    row = frame.iloc[0]
    flagged = [field for field, bounds in METADATA["training_ranges"].items()
               if not bounds["min"] <= row[field] <= bounds["max"]]
    return {
        "district": request.district, "year": request.year, "crop": "Wheat", "season": "Rabi",
        "yield_t_ha": round(value / 1000, 3),
        "observed_t_ha": None if rows.empty else round(float(rows.iloc[0].yield_kg_per_ha) / 1000, 3),
        "source_mode": "historical" if request.weather is None and request.district_area_ha is None else "scenario",
        "model_version": METADATA["model_version"], "out_of_range": flagged,
        "note": "District-level estimate using full-season weather. Historical predictions are replays.",
    }


def local_yield_explainability(request: YieldInputs) -> dict:
    frame, _ = yield_model_frame(request)
    model = yield_model()
    residual_columns = list(model.residual_cols)
    train_end = METADATA["eval_train_years"][1]
    background = historical_yields().loc[
        historical_yields().year <= train_end, residual_columns
    ].dropna()
    if background.empty:
        raise HTTPException(503, "No training-period background is available for local explanation")
    background = background.sample(n=min(16, len(background)), random_state=42)

    instance = frame[residual_columns].iloc[0].to_numpy(dtype=float)
    background_values = background.to_numpy(dtype=float)
    feature_count = len(residual_columns)
    permutation_count = 32
    rng = np.random.default_rng(42)
    permutations = [rng.permutation(feature_count) for _ in range(permutation_count)]
    contributions = np.zeros(feature_count, dtype=float)
    residual_baselines = model.residual_model_.predict(background)

    for background_row in background_values:
        paths = np.broadcast_to(background_row, (permutation_count, feature_count + 1, feature_count)).copy()
        for permutation_index, order in enumerate(permutations):
            for step, feature_index in enumerate(order):
                paths[permutation_index, step + 1] = paths[permutation_index, step]
                paths[permutation_index, step + 1, feature_index] = instance[feature_index]
        path_predictions = model.residual_model_.predict(
            pd.DataFrame(paths.reshape(-1, feature_count), columns=residual_columns)
        ).reshape(permutation_count, feature_count + 1)
        for permutation_index, order in enumerate(permutations):
            for step, feature_index in enumerate(order):
                contributions[feature_index] += (
                    path_predictions[permutation_index, step + 1]
                    - path_predictions[permutation_index, step]
                )

    contributions /= len(background_values) * permutation_count
    trend = float(model.trend_model_.predict(frame[list(model.trend_cols)])[0])
    prediction = float(model.predict(frame)[0])
    baseline = trend + float(np.mean(residual_baselines))
    return {
        "district": request.district,
        "year": request.year,
        "model_version": METADATA["model_version"],
        "method": "Interventional Monte Carlo Shapley approximation",
        "scope": "Residual Random Forest contribution; the trend component is shown separately.",
        "permutations": permutation_count,
        "background_rows": len(background_values),
        "trend_component_kg_ha": round(trend, 4),
        "baseline_yield_kg_ha": round(baseline, 4),
        "model_prediction_kg_ha": round(prediction, 4),
        "reconciliation_error_kg_ha": round(
            prediction - baseline - float(contributions.sum()), 8
        ),
        "features": [{
            "feature": feature,
            "shap_value_kg_ha": round(float(contributions[index]), 4),
        } for index, feature in enumerate(residual_columns)],
    }


def forecast_price(request: PriceForecastInputs) -> dict:
    snapshot = price_snapshot()
    if snapshot["source_mode"] == "unavailable":
        raise HTTPException(503, "No validated historical price forecast snapshot is available")

    market = next((item for item in snapshot["markets"] if item["id"] == request.market_id), None)
    if market is None:
        raise HTTPException(404, "Market series unavailable")
    forecast = next((item for item in market.get("forecasts", [])
                     if item["horizon"] == request.horizon), None)
    if forecast is None:
        raise HTTPException(503, "No validated forecast is available for this market and horizon")

    history = market.get("history", [])
    if not history:
        raise HTTPException(503, "The market forecast has no observed price history")
    evaluation = next((item for item in snapshot.get("evaluation", [])
                       if item["horizon"] == request.horizon
                       and item["model"] == forecast.get("model")
                       and item.get("selected")), None)
    return {
        "market": market["name"],
        "district": market["district"],
        "commodity": market["crop"],
        "variety": market["variety"],
        "latest_observed_modal_price": history[-1]["price"],
        "last_observation_date": market["last_report"],
        "forecast_horizon_days": request.horizon,
        "forecast_values": [{
            "date": forecast["date"],
            "price_inr_per_quintal": forecast["price"],
            "low_inr_per_quintal": forecast["low"],
            "high_inr_per_quintal": forecast["high"],
        }],
        "model_name": forecast.get("model"),
        "model_version": snapshot.get("model_version"),
        "evaluation_metrics": None if evaluation is None else {
            key: evaluation[key] for key in ("n", "mae", "rmse", "smape_pct", "wape_pct", "coverage_pct")
            if key in evaluation
        },
        "data_coverage": {
            "observations": market.get("observation_count", len(history)),
            "start": market.get("coverage_start", history[0]["date"]),
            "end": market["last_report"],
            "source_as_of": snapshot["as_of"],
        },
        "source_mode": snapshot["source_mode"],
        "source": snapshot.get("source"),
        "unit": snapshot.get("unit"),
        "limitations": [
            "Forecast targets an exact calendar date; missing market reports are not interpolated.",
            "Historical holdout metrics describe the archived test period, not guaranteed future accuracy.",
        ],
    }


def integrated_forecast(request: IntegratedForecastInputs) -> dict:
    if request.district not in METADATA["valid_districts"]:
        raise HTTPException(422, "The model supports only the listed Haryana districts")
    snapshot = price_snapshot()
    experiment_path = PRICE_FILE.with_name("integrated_experiment.json")
    if snapshot["source_mode"] == "unavailable":
        raise HTTPException(
            503,
            "Integrated forecast unavailable: the validated CEDA/AGMARKNET price snapshot is missing.",
        )
    market = next((item for item in snapshot["markets"] if item["id"] == request.market_id), None)
    if market is None:
        raise HTTPException(404, "Market series unavailable")
    if market["district"] != request.district:
        raise HTTPException(422, "Market and yield districts must match")
    if not experiment_path.is_file():
        raise HTTPException(
            503,
            "Integrated forecast unavailable: no leakage-audited yield/supply versus price experiment is published.",
        )
    raise HTTPException(
        503,
        "Integrated forecast unavailable: the available experiment artifact is not a validated serving model.",
    )


def price_markets() -> dict:
    snapshot = price_snapshot()
    return {
        "source_mode": snapshot["source_mode"],
        "as_of": snapshot["as_of"],
        "markets": [{
            key: market[key] for key in
            ("id", "state", "district", "name", "crop", "variety", "last_report")
        } for market in snapshot["markets"]],
    }


def price_history(market_id: str) -> dict:
    snapshot = archive_snapshot()
    if snapshot.get("source_mode") == "unavailable":
        raise HTTPException(503, "No historical market price archive is available")
    for market in snapshot.get("markets", []):
        if market["id"] == market_id:
            return {
                "source_mode": "historical",
                "source": snapshot.get("source"),
                "unit": snapshot.get("unit"),
                "market": market["name"],
                "district": market["district"],
                "commodity": market["crop"],
                "variety": market["variety"],
                "observations": market["history"],
            }
    raise HTTPException(404, "Historical market series unavailable")


def model_info() -> dict:
    snapshot = price_snapshot()
    return {
        "yield": {
            "model_name": METADATA["selected_model"],
            "model_version": METADATA["model_version"],
            "dataset_rows": METADATA["dataset_rows_total"],
            "dataset_year_range": METADATA["dataset_year_range"],
            "training_years": METADATA["eval_train_years"],
            "test_years": METADATA["eval_test_years"],
            "test_metrics": METADATA["test_metrics_2013_2017"],
        },
        "price": {
            "source_mode": snapshot["source_mode"],
            "model_version": snapshot.get("model_version"),
            "as_of": snapshot.get("as_of"),
            "market_series": len(snapshot["markets"]),
        },
    }


def yield_explainability() -> dict:
    path = YIELD_DIR / "explainability/shap_feature_importance.csv"
    if not path.is_file():
        raise HTTPException(503, "The global yield SHAP artifact is unavailable")
    frame = pd.read_csv(path)
    required = {"feature", "mean_abs_shap_kg_ha", "rf_impurity_importance"}
    if not required.issubset(frame.columns):
        raise HTTPException(503, "The global yield SHAP artifact has an unsupported format")
    return {
        "model_name": METADATA["selected_model"],
        "model_version": METADATA["model_version"],
        "scope": "Global SHAP values for the residual Random Forest stage; not a local explanation.",
        "unit": "kg/ha residual contribution",
        "features": [{
            "feature": row.feature,
            "mean_abs_shap_kg_ha": float(row.mean_abs_shap_kg_ha),
            "rf_impurity_importance": float(row.rf_impurity_importance),
        } for row in frame.itertuples(index=False)],
    }


class Budget(Inputs):
    area_ha: float = Field(ge=0.0001, le=100_000)
    yield_t_ha: float = Field(ge=0.0001, le=1000)
    price_inr_q: float = Field(gt=0, le=10_000_000)
    cost_inr_ha: float = Field(ge=0, le=100_000_000)
    logistics_inr: float = Field(default=0, ge=0, le=100_000_000)
    downside_pct: float = Field(default=15, ge=0, le=100)


def budget(request: Budget) -> dict:
    production = request.area_ha * request.yield_t_ha
    revenue = production * 10 * request.price_inr_q
    total_cost = request.area_ha * request.cost_inr_ha + request.logistics_inr
    downside = revenue * (1 - request.downside_pct / 100) ** 2 - total_cost
    risk = "Loss in base case" if revenue < total_cost else (
        "Loss in downside scenario" if downside < 0 else "Positive under tested assumptions")
    return {
        "source_mode": "scenario", "production_t": round(production, 3),
        "revenue_inr": round(revenue, 2), "total_cost_inr": round(total_cost, 2),
        "profit_inr": round(revenue - total_cost, 2), "downside_profit_inr": round(downside, 2),
        "break_even_inr_q": round(total_cost / (production * 10), 2),
        "risk": risk, "downside_pct": request.downside_pct,
    }


class Candidate(Budget):
    crop: str = Field(min_length=1, max_length=80)
    suitable: bool


class Recommendation(Inputs):
    candidates: list[Candidate] = Field(min_length=1, max_length=20)


def recommend(request: Recommendation) -> dict:
    ranked = [{"crop": item.crop, **budget(item)} for item in request.candidates if item.suitable]
    ranked.sort(key=lambda item: (item["downside_profit_inr"], item["profit_inr"]), reverse=True)
    return {"source_mode": "scenario", "ranking": ranked,
            "excluded": [item.crop for item in request.candidates if not item.suitable],
            "basis": "Ranks user-confirmed suitable crops by downside profit, then base profit."}


def catalog() -> dict:
    snapshot = price_snapshot()
    return {
        "districts": METADATA["valid_districts"], "yield_years": METADATA["dataset_year_range"],
        "weather_features": FEATURES, "market_as_of": snapshot["as_of"],
        "market_mode": snapshot["source_mode"], "market_source": snapshot.get("source"),
        "markets": [{key: value for key, value in market.items()
                     if key not in {"history", "forecasts"}} for market in snapshot["markets"]],
    }


def get_market(market_id: str) -> dict:
    snapshot = price_snapshot()
    for market in snapshot["markets"]:
        if market["id"] == market_id:
            return {**market, "source_mode": snapshot["source_mode"], "as_of": snapshot["as_of"],
                    "source": snapshot["source"], "unit": snapshot["unit"]}
    raise HTTPException(404, "Market series unavailable")


def sell_windows(market_id: str, current_offer_inr_q: float, holding_cost_inr_q_day: float) -> dict:
    market = get_market(market_id)
    immediate = {"horizon": 0, "date": market["as_of"], "net_price": current_offer_inr_q,
                 "downside_net_price": current_offer_inr_q}
    options = [immediate]
    for forecast in market["forecasts"]:
        holding = forecast["horizon"] * holding_cost_inr_q_day
        options.append({"horizon": forecast["horizon"], "date": forecast["date"],
                        "net_price": round(forecast["price"] - holding, 2),
                        "downside_net_price": round(forecast["low"] - holding, 2)})
    options.sort(key=lambda row: (-row["downside_net_price"], row["horizon"]))
    return {"market": market["name"], "source_mode": market["source_mode"], "as_of": market["as_of"],
            "options": options, "basis": "Ranked by downside price after holding costs. Day 0 uses the entered offer."}


def compare_market(district: str, horizon: int, crop: str, variety: str, origin_market: str | None,
                   distance_km: float, quantity_q: float, transport_inr_per_km: float,
                   fee_inr_per_q: float) -> dict:
    snapshot = price_snapshot()
    results = []
    for market in snapshot["markets"]:
        if market["district"] != district or market["crop"] != crop or market["variety"] != variety:
            continue
        estimate = next(item for item in market["forecasts"] if item["horizon"] == horizon)
        is_origin = origin_market == market["id"]
        trip_cost = 0 if is_origin else 2 * distance_km * transport_inr_per_km
        net = (estimate["price"] - fee_inr_per_q) * quantity_q - trip_cost
        results.append({"id": market["id"], "name": market["name"], "variety": variety,
                        "last_report": market["last_report"], **estimate,
                        "round_trip_inr": round(trip_cost, 2), "net_inr": round(net, 2)})
    results.sort(key=lambda item: item["net_inr"], reverse=True)
    return {"source_mode": snapshot["source_mode"], "as_of": snapshot["as_of"], "markets": results,
            "basis": "Same district and variety. Alternative markets share the entered trip distance."}


def yield_history(district: str) -> list[dict]:
    if district not in METADATA["valid_districts"]:
        raise HTTPException(404, "District unavailable")
    rows = historical_yields().query("district == @district")
    return [{"year": int(row.year), "yield_t_ha": round(row.yield_kg_per_ha / 1000, 3)}
            for row in rows.itertuples()]


def performance() -> dict:
    snapshot = price_snapshot()
    comparison = pd.read_csv(YIELD_DIR / "model_comparison.csv")
    experiment = PRICE_FILE.with_name("real_experiment.json")
    real = json.loads(experiment.read_text(encoding="utf-8")) if experiment.is_file() else None
    return {"yield": METADATA, "yield_comparison": comparison[
                ["model_name", "cv_rmse_mean", "test_mae", "test_rmse", "test_r2"]
            ].replace({np.nan: None}).to_dict(orient="records"),
            "price": snapshot["evaluation"], "price_splits": snapshot.get("splits"),
            "price_mode": snapshot["source_mode"], "real_experiment": real}
