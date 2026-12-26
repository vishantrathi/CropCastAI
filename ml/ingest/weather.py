"""Refresh a small, provider-attributed Open-Meteo district forecast cache."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from random import random

import httpx

from ml.yield_prediction.fetch_weather_nasa import DISTRICT_COORDS, ROOT_DIR

CACHE = ROOT_DIR / "artifacts/weather/open_meteo.json"
FIELDS = {"temperature_2m_min": "min_c", "temperature_2m_max": "max_c", "precipitation_sum": "rain_mm"}
ENDPOINT = "https://api.open-meteo.com/v1/forecast"


def parse_weather(payload: dict) -> list[dict]:
    daily = payload["daily"]
    dates = daily["time"]
    if len(dates) != 7 or any(len(daily[field]) != len(dates) for field in FIELDS):
        raise ValueError("Incomplete weather forecast")
    records = []
    for i, day in enumerate(dates):
        if i and date.fromisoformat(day) - date.fromisoformat(dates[i - 1]) != timedelta(days=1):
            raise ValueError("Weather forecast dates are discontinuous")
        values = {key: float(daily[field][i]) for field, key in FIELDS.items()}
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError("Nonfinite weather forecast")
        if values["min_c"] > values["max_c"] or values["rain_mm"] < 0:
            raise ValueError("Invalid weather forecast bounds")
        records.append({"date": day, **values})
    return records


def fetch(client: httpx.Client, latitude: float, longitude: float) -> dict:
    params = {"latitude": latitude, "longitude": longitude,
              "daily": ",".join(FIELDS), "forecast_days": 7, "timezone": "Asia/Kolkata",
              "temperature_unit": "celsius", "precipitation_unit": "mm"}
    for attempt in range(3):
        retry_after = 0
        try:
            response = client.get(ENDPOINT, params=params)
            response.raise_for_status()
            return response.json()
        except (httpx.TimeoutException, httpx.NetworkError, httpx.HTTPStatusError) as error:
            if isinstance(error, httpx.HTTPStatusError):
                status = error.response.status_code
                if status != 429 and status < 500:
                    raise
                delay = error.response.headers.get("Retry-After", "")
                if delay:
                    # Defer rate-limited runs if a requested wait exceeds this job's budget.
                    if not delay.isdecimal() or int(delay) > 30:
                        raise
                    retry_after = int(delay)
            if attempt == 2:
                raise
            time.sleep(max(retry_after, 2 ** attempt + random()))


def refresh(output: Path, district_names: list[str]) -> dict:
    now = datetime.now(timezone.utc)
    if output.is_file():
        cached = json.loads(output.read_text(encoding="utf-8"))
        age = now - datetime.fromisoformat(cached["fetched_at"])
        if timedelta(0) <= age < timedelta(hours=3) and all(name in cached["districts"] for name in district_names):
            return cached
    districts = {}
    with httpx.Client(timeout=10) as client:
        for name in district_names:
            latitude, longitude = DISTRICT_COORDS[name]
            districts[name] = parse_weather(fetch(client, latitude, longitude))
    snapshot = {"source": "Open-Meteo", "source_url": "https://open-meteo.com/en/docs",
                "fetched_at": now.isoformat(), "districts": districts}
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    try:
        temp.write_text(json.dumps(snapshot, allow_nan=False), encoding="utf-8")
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--district", action="append", choices=DISTRICT_COORDS)
    parser.add_argument("--output", type=Path, default=CACHE)
    args = parser.parse_args()
    snapshot = refresh(args.output, args.district or list(DISTRICT_COORDS))
    print(f"{len(snapshot['districts'])} district forecasts retrieved at {snapshot['fetched_at']}.")


if __name__ == "__main__":
    main()
