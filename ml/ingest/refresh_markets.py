"""Refresh real market observations and run exploratory training."""
import argparse
import subprocess
import sys
import time
from datetime import date, timedelta
from pathlib import Path

from ml.ingest.ceda import refresh
from ml.price_prediction.train import DEFAULT_PRICES, ROOT

LIVE_CSV = DEFAULT_PRICES.with_name("haryana_wheat_ceda_api.csv")
ARCHIVE = ROOT / "artifacts/price_prediction/archive.json"


def run(days: int):
    end = date.today()
    refresh(end - timedelta(days=days - 1), end, LIVE_CSV)
    subprocess.run([sys.executable, "-m", "ml.price_prediction.audit_archive",
                    "--prices", str(LIVE_CSV), "--output", str(ARCHIVE)], check=True)
    subprocess.run([sys.executable, "-m", "ml.price_prediction.train_real",
                    "--prices", str(LIVE_CSV),
                    "--output-dir", str(ARCHIVE.parent / "live_experiment")], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--interval-hours", type=float, default=0)
    args = parser.parse_args()
    if not 1 <= args.days <= 365 or args.interval_hours < 0:
        parser.error("Use 1–365 days and a nonnegative interval")
    while True:
        try:
            run(args.days)
        except (RuntimeError, subprocess.CalledProcessError) as error:
            if not args.interval_hours:
                raise
            print(f"Refresh failed: {type(error).__name__}. Retaining last published archive.", flush=True)
        if not args.interval_hours:
            break
        time.sleep(args.interval_hours * 3600)


if __name__ == "__main__":
    main()
