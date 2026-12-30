import json
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.main import app
from backend.migrate import SCHEMA_FILE, migration_statements
from backend.services import PRICE_FILE, YIELD_DIR
from ml.ingest.weather import parse_weather
from ml.price_prediction.integrated import (
    YIELD_FILE, build_paired_panel, evaluate_paired_models, run as run_integrated,
)
from ml.price_prediction.train import FEATURES, KEY, daily_features

API = "/api/v1"
BUDGET = {"area_ha": 2, "yield_t_ha": 4, "price_inr_q": 2500, "cost_inr_ha": 50000,
          "logistics_inr": 4000, "downside_pct": 10}


class Workflows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_yield_replay_and_missing_scenario_inputs(self):
        replay = self.client.post(API + "/yield", json={"district": "Karnal", "year": 2017})
        self.assertEqual(replay.status_code, 200)
        self.assertEqual(replay.json()["source_mode"], "historical")
        self.assertGreater(replay.json()["yield_t_ha"], 0)
        future = self.client.post(API + "/yield", json={"district": "Karnal", "year": 2027})
        self.assertEqual(future.status_code, 422)

    def test_budget_and_recommendation(self):
        result = self.client.post(API + "/profit", json=BUDGET).json()
        self.assertEqual(result["production_t"], 8)
        self.assertEqual(result["profit_inr"], 96000)
        self.assertEqual(result["downside_profit_inr"], 58000)
        ranked = self.client.post(API + "/recommendations", json={"candidates": [
            {**BUDGET, "crop": "Wheat", "suitable": True},
            {**BUDGET, "crop": "Mustard", "suitable": False},
        ]}).json()
        self.assertEqual([item["crop"] for item in ranked["ranking"]], ["Wheat"])
        self.assertEqual(ranked["excluded"], ["Mustard"])

    def test_graph_research_citations_weather_and_abstention(self):
        evidence = self.client.post(API + "/chat", json={"question": "What does a Soil Health Card measure?"}).json()
        self.assertEqual(evidence["source_mode"], "research")
        self.assertEqual(evidence["citations"][0]["page"], 2)
        unknown = self.client.post(API + "/chat", json={"question": "xyzzq quantum subsurface attosecond"}).json()
        self.assertEqual(unknown["status"], "insufficient_evidence")
        weather = self.client.post(API + "/chat", json={
            "question": "What was the weather?", "topic": "weather", "district": "Karnal", "year": 2017,
        }).json()
        self.assertEqual(weather["source_mode"], "historical")
        self.assertIn("NASA POWER", weather["answer"])

    def test_missing_market_snapshot_returns_explicitly_unavailable(self):
        missing = PRICE_FILE.with_name(f"{uuid4()}.json")
        with patch.dict("os.environ", {"CROPCAST_PRICE_SNAPSHOT": str(missing)}):
            catalog = self.client.get(API + "/catalog").json()
            self.assertEqual(catalog["market_mode"], "unavailable")
            self.assertEqual(self.client.get(API + "/market", params={"market_id": "missing"}).status_code, 404)
            self.assertEqual(
                self.client.post(API + "/price/forecast", json={"market_id": "missing", "horizon": 7}).status_code,
                503,
            )

    def test_price_forecast_endpoint_returns_snapshot_provenance(self):
        snapshot = {
            "source_mode": "historical", "source": "CEDA / AGMARKNET", "unit": "INR/quintal",
            "as_of": "2025-01-03", "model_version": "price_v1.0.0",
            "markets": [{
                "id": "market-1", "state": "Haryana", "district": "Karnal", "name": "Karnal",
                "crop": "Wheat", "variety": "Local", "last_report": "2025-01-03",
                "coverage_start": "2024-12-01", "observation_count": 8,
                "history": [{"date": "2025-01-03", "price": 2400}],
                "forecasts": [{
                    "horizon": 7, "date": "2025-01-10", "price": 2420, "low": 2300,
                    "high": 2540, "model": "Last observed price",
                }],
            }],
            "evaluation": [{
                "horizon": 7, "model": "Last observed price", "selected": True, "n": 9,
                "mae": 85, "rmse": 110, "smape_pct": 3.5, "wape_pct": 3.2, "coverage_pct": 88.9,
            }],
        }
        with patch("backend.services.price_snapshot", return_value=snapshot):
            response = self.client.post(API + "/price/forecast", json={"market_id": "market-1", "horizon": 7})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["latest_observed_modal_price"], 2400)
        self.assertEqual(result["forecast_values"][0]["price_inr_per_quintal"], 2420)
        self.assertEqual(result["model_version"], "price_v1.0.0")
        self.assertEqual(result["evaluation_metrics"]["smape_pct"], 3.5)
        self.assertEqual(result["data_coverage"]["observations"], 8)

    def test_model_explainability_uses_global_shap_artifact(self):
        response = self.client.get(API + "/models/explainability")
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertIn("Global SHAP", result["scope"])
        self.assertEqual(result["model_version"], "yield_v1.1.0")
        self.assertTrue(result["features"])
        self.assertGreaterEqual(result["features"][0]["mean_abs_shap_kg_ha"], 0)

    def test_local_yield_shap_reconciles_to_model_prediction(self):
        response = self.client.post(API + "/models/explainability/local", json={
            "district": "Karnal", "year": 2017,
        })
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertIn("Shapley", result["method"])
        self.assertTrue(result["features"])
        self.assertLess(abs(result["reconciliation_error_kg_ha"]), 0.001)

    def test_integrated_forecast_names_missing_validated_price_source(self):
        response = self.client.post(API + "/integrated/forecast", json={
            "district": "Karnal", "market_id": "market-1", "horizon": 7,
        })
        self.assertEqual(response.status_code, 503)
        self.assertIn("validated CEDA/AGMARKNET price snapshot is missing", response.json()["detail"])

    def test_integrated_panel_uses_only_prior_same_district_yield_releases(self):
        dates = pd.date_range("2023-01-01", periods=35)
        prices = pd.DataFrame([{
            "state_name": "Haryana", "district_name": "Karnal", "market_id": "1",
            "market_name": "Karnal", "cmdty": "Wheat", "variety": "Local",
            "t": day, "p_min": 1900 + index, "p_modal": 2000 + index, "p_max": 2100 + index,
            "available_at": day.tz_localize("UTC") + pd.Timedelta(hours=12),
        } for index, day in enumerate(dates)])
        yields = pd.DataFrame([
            {"district": "Karnal", "year": 2022, "yield_kg_per_ha": 4000,
             "available_at": pd.Timestamp("2023-01-05", tz="UTC")},
            {"district": "Karnal", "year": 2022, "yield_kg_per_ha": 9000,
             "available_at": pd.Timestamp("2023-01-14", tz="UTC")},
            {"district": "Ambala", "year": 2022, "yield_kg_per_ha": 99999,
             "available_at": pd.Timestamp("2023-01-02", tz="UTC")},
        ])
        panel = build_paired_panel(prices, yields, 7)
        origin = pd.Timestamp("2023-01-10")
        original = panel.loc[panel.origin_date.eq(origin)].iloc[0]
        self.assertEqual(original.yield_kg_per_ha, 4000)
        self.assertLess(original.yield_available_at, original.origin_at)

        changed_prices = prices.copy()
        future = changed_prices.t.gt(origin)
        changed_prices.loc[future, ["p_min", "p_modal", "p_max"]] += 50000
        changed = build_paired_panel(changed_prices, yields, 7)
        altered = changed.loc[changed.origin_date.eq(origin)].iloc[0]
        pd.testing.assert_series_equal(original[FEATURES], altered[FEATURES])

    def test_integrated_models_share_chronological_test_rows(self):
        panel = pd.DataFrame([
            {
                **{feature: 1800 + index + feature_index for feature_index, feature in enumerate(FEATURES)},
                "target": 1802 + index, "target_date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=index),
                "yield_kg_per_ha": 3000 + index * 2,
            } for index in range(60)
        ])
        result, models = evaluate_paired_models(panel, 7)
        self.assertEqual(result["status"], "evaluated")
        self.assertLess(pd.Timestamp(result["train_target_end"]), pd.Timestamp(result["test_origin_start"]))
        self.assertEqual(result["price_only"]["test_rows"], result["yield_augmented"]["test_rows"])
        self.assertEqual(result["price_only"]["train_rows"], result["yield_augmented"]["train_rows"])
        self.assertEqual(set(models), {"price_only", "yield_augmented"})

    def test_real_yield_panel_cannot_be_joined_without_release_timestamps(self):
        yields = pd.read_csv(YIELD_FILE)
        prices = pd.DataFrame(columns=[
            "state_name", "district_name", "market_id", "market_name", "cmdty", "variety",
            "t", "p_min", "p_modal", "p_max", "available_at",
        ])
        with self.assertRaisesRegex(ValueError, "Yield source lacks point-in-time fields"):
            build_paired_panel(prices, yields, 7)

    def test_integrated_run_stops_when_real_price_export_is_absent(self):
        missing_prices = PRICE_FILE.with_name(f"{uuid4()}.csv")
        with self.assertRaisesRegex(FileNotFoundError, "Validated market export is required"):
            run_integrated(missing_prices, YIELD_FILE, PRICE_FILE.parent, 7)

    def test_mysql_initial_migration_is_explicit_and_idempotent(self):
        statements = migration_statements(SCHEMA_FILE.read_text(encoding="utf-8"))
        self.assertGreater(len(statements), 1)
        self.assertTrue(all(statement.startswith("CREATE TABLE IF NOT EXISTS ") for statement in statements))

    def test_weather_cache_validates_shape_and_expiry(self):
        dates = [f"2026-12-{day}" for day in range(20, 27)]
        daily = {"time": dates, "temperature_2m_min": [5] * 7,
                 "temperature_2m_max": [18] * 7, "precipitation_sum": [2] * 7}
        forecast = parse_weather({"daily": daily})
        self.assertEqual(forecast[-1]["rain_mm"], 2)
        with self.assertRaises(ValueError):
            parse_weather({"daily": {**daily, "precipitation_sum": [2]}})
        now = datetime.now(timezone.utc)
        snapshot = {"source": "Open-Meteo", "source_url": "https://open-meteo.com/en/docs",
                    "fetched_at": now.isoformat(), "districts": {"Karnal": forecast}}
        with patch.dict("os.environ", {"CROPCAST_WEATHER_SNAPSHOT": str(YIELD_DIR / "model_metadata.json")}):
            with patch("backend.services.read_snapshot", return_value=snapshot):
                result = self.client.get(API + "/weather", params={"district": "Karnal"})
                self.assertEqual(result.json()["source_mode"], "live")
                snapshot["fetched_at"] = (now - timedelta(hours=13)).isoformat()
                stale = self.client.get(API + "/weather", params={"district": "Karnal"})
                self.assertEqual(stale.status_code, 503)

    def test_synthetic_snapshots_are_never_served(self):
        from backend.services import price_snapshot
        with patch("backend.services.read_snapshot", return_value={"source_mode": "demo", "markets": ["fake"]}):
            with patch("pathlib.Path.stat") as stat:
                stat.return_value.st_mtime_ns = 1
                self.assertEqual(price_snapshot()["markets"], [])

    def test_calendar_features_do_not_read_future_observations(self):
        days = pd.date_range("2023-01-01", periods=35)
        values = pd.Series(np.arange(35, dtype=float) + 2000, index=days)
        values.iloc[10] = np.nan
        features = daily_features(values, days[-1])
        altered = values.copy()
        altered.iloc[11:] = 10000
        pd.testing.assert_frame_equal(features.iloc[:11], daily_features(altered, days[-1]).iloc[:11])
        self.assertTrue(np.isnan(features.loc[days[10], "observed"]))
        self.assertEqual(features.loc[days[10], "gap"], 1)


if __name__ == "__main__":
    unittest.main()
