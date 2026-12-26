"""Publish source-tagged observed prices without deriving forecasts."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ml.price_prediction.train import DEFAULT_PRICES, KEY, ROOT, load_prices

DEFAULT_ARCHIVE = ROOT / "artifacts/price_prediction/archive.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, default=DEFAULT_PRICES)
    parser.add_argument("--output", type=Path, default=DEFAULT_ARCHIVE)
    args = parser.parse_args()
    prices = load_prices(args.prices)
    if prices.empty:
        parser.error("No valid historical prices")
    markets = []
    for key, group in prices.groupby(KEY, observed=True):
        state, district, market_id, name, crop, variety = key
        markets.append({
            "id": json.dumps([state, market_id, crop, variety], ensure_ascii=False, separators=(",", ":")),
            "state": state, "district": district, "name": name, "crop": crop, "variety": variety,
            "records": len(group),
            "history": [{"date": day.date().isoformat(), "price": float(value)}
                        for day, value in group[["t", "p_modal"]].itertuples(index=False, name=None)],
        })
    markets.sort(key=lambda item: item["records"], reverse=True)
    archive = {"source_mode": "historical", "source": "CEDA / AGMARKNET",
               "start": prices.t.min().date().isoformat(), "end": prices.t.max().date().isoformat(),
               "records": len(prices), "markets": markets}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(archive, ensure_ascii=False), encoding="utf-8")
    temporary.replace(args.output)
    print(f"{len(prices)} valid price reports in {len(markets)} market-variety series, "
          f"{archive['start']} through {archive['end']}.")


if __name__ == "__main__":
    main()
