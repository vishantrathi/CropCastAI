import json
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.main import app
from backend.services import PRICE_FILE, YIELD_DIR
from ml.ingest.weather import parse_weather
from ml.price_prediction.train import daily_features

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
