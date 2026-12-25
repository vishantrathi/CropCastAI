"""Explainability analysis (Feature Importance + SHAP) for the winning CropCast AI yield model.

Explains BOTH stages of the winning TrendResidualRegressor (`yield_v1.1.0`):
  - Stage 1 (Log-Trend + District LinearRegression): baseline yield per district and
    diminishing-returns growth curve.
  - Stage 2 (RandomForestRegressor on detrended weather + area residuals): uses SHAP
    TreeExplainer to show which Rabi-season weather features push yield above or below
    each district's historical trend (e.g., Feb-Mar unseasonal rain shocks).

Outputs (under artifacts/yield_prediction/explainability/):
  - 01_stage1_district_baselines.png
  - 02_shap_weather_summary_beeswarm.png
  - 03_shap_weather_importance_bar.png
  - shap_feature_importance.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

DATA_PATH = ROOT_DIR / "datasets" / "processed" / "haryana_wheat_yield_with_weather.csv"
ARTIFACT_DIR = ROOT_DIR / "artifacts" / "yield_prediction"
MODEL_PATH = ARTIFACT_DIR / "yield_model_v1.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"
OUT_DIR = ARTIFACT_DIR / "explainability"


def main() -> None:
    assert MODEL_PATH.exists(), f"Trained model not found: {MODEL_PATH}"
    assert DATA_PATH.exists(), f"Dataset not found: {DATA_PATH}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH).sort_values(["district", "year"]).reset_index(drop=True)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    model = joblib.load(MODEL_PATH)

    print("=== CropCast AI — Yield Model Explainability (SHAP) ===")
    print(f"Loaded model  : {metadata['selected_model']} ({metadata['model_version']})")
    print(f"Dataset rows  : {len(df)} ({df['year'].min()}-{df['year'].max()})")

    # 1. Stage 1: District baselines evaluated at 2017 (last observed historical year)
    districts = metadata["valid_districts"]
    probe_2017 = pd.DataFrame({"year": [2017] * len(districts), "district": districts})
    baseline_2017 = model.trend_model_.predict(probe_2017)
    stage1_df = (
        pd.DataFrame({"district": districts, "trend_baseline_2017_kg_ha": baseline_2017})
        .sort_values("trend_baseline_2017_kg_ha", ascending=True)
        .reset_index(drop=True)
    )

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.barh(stage1_df["district"], stage1_df["trend_baseline_2017_kg_ha"], color="#2E7D32")
    for idx, row in stage1_df.iterrows():
        ax.text(
            row["trend_baseline_2017_kg_ha"] + 30,
            idx,
            f"{row['trend_baseline_2017_kg_ha']:.0f} kg/ha",
            va="center",
            fontsize=9,
        )
    ax.set_xlim(0, stage1_df["trend_baseline_2017_kg_ha"].max() + 650)
    ax.set_xlabel("Stage-1 Log-Trend Baseline Yield at 2017 (kg/ha)")
    ax.set_title("Stage 1: District Trend Baselines (2017 Historical Benchmark)", fontsize=12, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "01_stage1_district_baselines.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\n--- Stage-1 District Baselines at 2017 (Historical Log-Trend) ---")
    print(stage1_df.sort_values("trend_baseline_2017_kg_ha", ascending=False).round(2).to_string(index=False))

    # 2. Stage 2: SHAP TreeExplainer on residual RandomForest (area + Rabi weather)
    resid_cols = list(model.residual_cols)
    X_resid = df[resid_cols].copy()
    resid_model = model.residual_model_

    explainer = shap.TreeExplainer(resid_model)
    shap_values = explainer.shap_values(X_resid)

    # Global importance table (mean |SHAP| in kg/ha + RF impurity importance)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    rf_imp = getattr(resid_model, "feature_importances_", np.full(len(resid_cols), np.nan))
    imp_df = (
        pd.DataFrame({
            "feature": resid_cols,
            "mean_abs_shap_kg_ha": mean_abs_shap,
            "rf_impurity_importance": rf_imp,
        })
        .sort_values("mean_abs_shap_kg_ha", ascending=False)
        .reset_index(drop=True)
    )
    imp_csv_path = OUT_DIR / "shap_feature_importance.csv"
    imp_df.round(4).to_csv(imp_csv_path, index=False)

    print("\n--- Stage-2 Weather & Area Feature Importance (SHAP vs. RF Impurity) ---")
    print(imp_df.round(3).to_string(index=False))

    # Beeswarm plot (direction + magnitude of each weather feature's effect in kg/ha)
    plt.figure(figsize=(10, 6.5))
    shap.summary_plot(shap_values, X_resid, show=False, max_display=len(resid_cols))
    plt.title(
        "SHAP Summary: Weather & Area Impact on Yield Residual (kg/ha)",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    plt.xlabel("SHAP value (kg/ha impact relative to district trend)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "02_shap_weather_summary_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Bar plot of mean |SHAP|
    plot_imp = imp_df.sort_values("mean_abs_shap_kg_ha", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.barh(plot_imp["feature"], plot_imp["mean_abs_shap_kg_ha"], color="#1565C0")
    for idx, row in plot_imp.iterrows():
        ax.text(
            row["mean_abs_shap_kg_ha"] + 0.8,
            idx,
            f"{row['mean_abs_shap_kg_ha']:.1f} kg/ha",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlim(0, plot_imp["mean_abs_shap_kg_ha"].max() * 1.2)
    ax.set_xlabel("Mean |SHAP value| (average yield shift in kg/ha)")
    ax.set_title("Global Feature Importance — Stage-2 Residual RandomForest", fontsize=12, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "03_shap_weather_importance_bar.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved explainability outputs under: {OUT_DIR}")
    for fname in [
        "01_stage1_district_baselines.png",
        "02_shap_weather_summary_beeswarm.png",
        "03_shap_weather_importance_bar.png",
        "shap_feature_importance.csv",
    ]:
        print(f"  - {OUT_DIR / fname}")


if __name__ == "__main__":
    main()
