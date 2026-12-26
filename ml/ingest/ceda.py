"""Fetch authenticated CEDA AGMARKNET observations into a local CSV archive."""
import argparse
import os
import time
from datetime import date, timedelta
from pathlib import Path

import httpx
import pandas as pd

from ml.price_prediction.train import DEFAULT_PRICES

BASE = "https://api.ceda.ashoka.edu.in/v1/agmarknet"


def refresh(start: date, end: date, output: Path):
    token = os.environ.get("CEDA_API_KEY")
    if not token:
        raise RuntimeError("Set CEDA_API_KEY to your CEDA bearer token")
    with httpx.Client(headers={"Authorization": f"Bearer {token}"}, timeout=60) as client:
        def call(method, path, body=None):
            for attempt in range(3):
                response = client.request(method, BASE + path, json=body)
                if response.status_code == 429 or response.status_code >= 500:
                    if attempt < 2:
                        time.sleep(2 ** attempt)
                        continue
                response.raise_for_status()
                return response.json()
        commodities = call("GET", "/commodities")["commodities"]
        wheat = next(item["id"] for item in commodities if item["name"].strip().lower() == "wheat")
        geography = call("GET", "/geographies")["geographies"]
        state = next(item for item in geography if item["state_name"].lower() == "haryana")
        records = []
        for district in state["districts"]:
            markets = call("POST", "/markets", {"commodity_id": wheat, "state_id": state["state_id"],
                           "district_id": district["district_id"], "indicator": "price"})["data"]
            names = {str(market["market_id"]): market["market_name"] for market in markets}
            body = {"commodity_id": wheat, "state_id": state["state_id"],
                    "district_id": [district["district_id"]], "from_date": str(start), "to_date": str(end)}
            rows = call("POST", "/prices", body)["data"]
            for row in rows:
                records.append({"t": row["date"], "cmdty": "Wheat", "market_id": row["market_id"],
                                "market_name": names.get(str(row["market_id"]), str(row["market_id"])), "state_name": "Haryana",
                                "district_name": district["district_name"], "variety": "Unspecified",
                                "p_min": row["min_price"], "p_max": row["max_price"],
                                "p_modal": row["modal_price"]})
    if not records:
        raise RuntimeError("CEDA returned no observations; existing archive retained")
    incoming = pd.DataFrame(records)
    if output.exists():
        previous = pd.read_csv(output, dtype={"market_id": str})
        incoming["market_id"] = incoming.market_id.astype(str)
        previous = previous.loc[previous.variety.eq("Unspecified")]
        incoming = pd.concat([previous, incoming], ignore_index=True)
    keys = ["t", "market_id", "cmdty", "variety"]
    incoming = incoming.drop_duplicates(keys, keep="last")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp")
    incoming.to_csv(temp, index=False)
    temp.replace(output)
    print(f"Saved {len(incoming)} observations to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--output", type=Path, default=DEFAULT_PRICES.with_name("haryana_wheat_ceda_api.csv"))
    args = parser.parse_args()
    if not 1 <= args.days <= 365:
        parser.error("--days must be between 1 and 365")
    end = date.today()
    refresh(end - timedelta(days=args.days - 1), end, args.output)


if __name__ == "__main__":
    main()
