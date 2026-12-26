"""Record existing yield and price evaluation artifacts in an MLflow experiment."""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=ROOT / "artifacts/price_prediction/snapshot.json")
    parser.add_argument("--yield-metadata", type=Path, default=ROOT / "artifacts/yield_prediction/model_metadata.json")
    args = parser.parse_args()

    import mlflow

    mlflow.set_experiment("cropcast-evaluation")
    yield_data = json.loads(args.yield_metadata.read_text(encoding="utf-8"))
    with mlflow.start_run(run_name=yield_data["model_version"]):
        mlflow.set_tags({"task": "yield", "source_mode": "historical"})
        mlflow.log_param("model", yield_data["selected_model"])
        mlflow.log_param("test_years", yield_data["eval_test_years"])
        mlflow.log_metrics(yield_data["test_metrics_2013_2017"])
        mlflow.log_artifact(str(args.yield_metadata))

    if not args.snapshot.is_file():
        return
    snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
    with mlflow.start_run(run_name=f"market-{snapshot['source_mode']}-{snapshot['as_of']}"):
        mlflow.set_tags({"task": "market", "source_mode": snapshot["source_mode"]})
        mlflow.log_params(snapshot["splits"])
        mlflow.log_param("valid_reports", snapshot["valid_rows"])
        for row in snapshot["evaluation"]:
            horizon = row["horizon"]
            model = re.sub(r"[^a-z0-9]+", "_", row["model"].lower()).strip("_")
            if row["selected"]:
                mlflow.log_param(f"h{horizon}_model", row["model"])
            mlflow.log_metrics({f"h{horizon}_{model}_{key}": row[key]
                                for key in ("mae", "rmse", "wape_pct", "direction_pct", "coverage_pct", "n")})


if __name__ == "__main__":
    main()
