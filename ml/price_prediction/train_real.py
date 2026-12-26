"""Train exploratory pooled price models using observed AGMARKNET labels only."""
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from xgboost import XGBRegressor

from ml.price_prediction.train import DEFAULT_PRICES, FEATURES, HORIZONS, KEY, ROOT, daily_features, load_prices

OUTPUT = ROOT / "artifacts/price_prediction/real_experiment.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, default=DEFAULT_PRICES)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT.parent)
    args = parser.parse_args()
    prices = load_prices(args.prices)
    if prices.empty:
        raise ValueError("No valid observed prices")
    boundary = prices.t.min() + pd.Timedelta(days=45)
    results = []
    models = {}
    for horizon in HORIZONS:
        frames = []
        for _, group in prices.groupby(KEY, observed=True):
            features = daily_features(group.set_index("t").p_modal, prices.t.max())
            examples = features.assign(target=features.observed.shift(-horizon)).dropna(subset=["last", "target"])
            frames.append(examples)
        panel = pd.concat(frames)
        train = panel.loc[panel.index + pd.Timedelta(days=horizon) <= boundary]
        test = panel.loc[panel.index > boundary]
        if len(train) < 10 or len(test) < 5:
            results.append({"horizon": horizon, "status": "insufficient_data"})
            continue
        model = XGBRegressor(n_estimators=60, max_depth=2, learning_rate=.04,
                             min_child_weight=5, reg_lambda=10, n_jobs=2, random_state=42)
        model.fit(train[FEATURES], train.target - train["last"])
        models[horizon] = model
        predictions = {
            "xgboost": test["last"].to_numpy() + model.predict(test[FEATURES]),
            "last_observed": test["last"].to_numpy(),
        }
        for name, values in predictions.items():
            errors = values - test.target.to_numpy()
            results.append({"horizon": horizon, "model": name, "train_n": len(train),
                            "test_n": len(test), "mae": round(float(np.abs(errors).mean()), 2),
                            "rmse": round(float(np.sqrt(np.square(errors).mean())), 2)})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": models, "features": FEATURES, "training_target": "target_minus_last",
                 "source": "CEDA / AGMARKNET", "split": str(boundary.date())},
                args.output_dir / "real_models.joblib")
    (args.output_dir / "real_experiment.json").write_text(json.dumps({"source": "CEDA / AGMARKNET", "source_mode": "historical",
                                  "as_of": str(prices.t.max().date()), "split": str(boundary.date()),
                                  "status": "exploratory", "results": results}, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
