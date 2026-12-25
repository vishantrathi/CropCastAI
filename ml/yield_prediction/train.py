"""Train, evaluate, ablate, and persist CropCast AI wheat yield regression models.

Validation Strategy (Zero Temporal Leakage):
  - Data: datasets/processed/haryana_wheat_yield_with_weather.csv (259 rows, 1981-2017)
  - Development window: 1981-2012 (224 rows, 32 agricultural years x 7 districts)
      * 4 expanding-window CV folds grouped strictly by year (each validates 5 unseen future years)
  - Final held-out test set: 2013-2017 (35 rows, 5 unseen future years x 7 districts)
      * Model selection is based strictly on CV RMSE (never peeking at the test set).

Models Evaluated:
  1. DummyRegressor (mean baseline)
  2. LinearRegression (scaled numeric + one-hot district)
  3. DecisionTreeRegressor
  4. RandomForestRegressor
  5. XGBRegressor (CPU-friendly)
  6. LGBMRegressor (CPU-friendly)
  7. Hybrid TrendResidualRegressor variants (Linear trend + Ridge / RF / XGBoost on weather residuals)

Additional Evidence-Based Experiments:
  - Weather ablation: compare best linear & hybrid models WITH vs WITHOUT weather features.
  - 1989 anomaly sensitivity: compare CV RMSE WITH vs WITHOUT the 1989 area-spike rows.

Final Persistence:
  - Refits the winning architecture (selected by CV RMSE) on all 1981-2017 observations
    and saves model + metadata + verified metrics + input range bounds under artifacts/yield_prediction/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

# Ensure project root is importable when executed as a script
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.yield_prediction.models import TrendResidualRegressor  # noqa: E402

DATA_PATH = ROOT_DIR / "datasets" / "processed" / "haryana_wheat_yield_with_weather.csv"
ARTIFACT_DIR = ROOT_DIR / "artifacts" / "yield_prediction"
PLOTS_DIR = ARTIFACT_DIR / "plots"

MODEL_VERSION = "yield_v1.1.0"
TARGET_COL = "yield_kg_per_ha"
CAT_COLS = ["district"]
BASE_NUM_COLS = ["year", "area_1000_ha"]
WEATHER_COLS = [
    "rabi_temp_mean_c",
    "rabi_temp_max_mean_c",
    "rabi_temp_min_mean_c",
    "rabi_precip_total_mm",
    "rabi_humidity_mean_pct",
    "rabi_rainy_days",
    "rabi_heavy_rain_days",
    "feb_mar_temp_max_mean_c",
    "feb_mar_precip_total_mm",
    "mar_heat_days_gt35",
    "dec_jan_cold_days_lt4",
]
ALL_NUM_COLS = BASE_NUM_COLS + WEATHER_COLS
ALL_FEATURE_COLS = ["district"] + ALL_NUM_COLS

# Expanding-window chronological validation folds (train_end_year, val_start, val_end)
CV_FOLDS: list[tuple[int, int, int]] = [
    (1992, 1993, 1997),
    (1997, 1998, 2002),
    (2002, 2003, 2007),
    (2007, 2008, 2012),
]
TRAIN_END_YEAR = 2012
TEST_START_YEAR = 2013
TEST_END_YEAR = 2017


def build_preprocessor(num_cols: list[str], cat_cols: list[str], scale_num: bool) -> ColumnTransformer:
    """Create a leakage-safe ColumnTransformer fitted only inside each training split."""
    num_transformer = StandardScaler() if scale_num else "passthrough"
    transformers = [("num", num_transformer, num_cols)]
    if cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression metrics: MAE, RMSE, and R²."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_cv(estimator, df_dev: pd.DataFrame, feature_cols: list[str]) -> dict[str, float]:
    """Evaluate an estimator across all expanding-window year-grouped CV folds."""
    fold_maes, fold_rmses, fold_r2s = [], [], []
    oof_true, oof_pred = [], []

    for train_end, val_start, val_end in CV_FOLDS:
        tr = df_dev.loc[df_dev["year"] <= train_end]
        va = df_dev.loc[df_dev["year"].between(val_start, val_end)]

        model = Pipeline([("est", estimator)]) if not hasattr(estimator, "fit") else estimator
        # Fresh clone via sklearn utility inside TrendResidualRegressor/Pipeline
        from sklearn.base import clone

        fitted = clone(model).fit(tr[feature_cols], tr[TARGET_COL])
        preds = fitted.predict(va[feature_cols])

        m = compute_metrics(va[TARGET_COL].to_numpy(), preds)
        fold_maes.append(m["mae"])
        fold_rmses.append(m["rmse"])
        fold_r2s.append(m["r2"])
        oof_true.extend(va[TARGET_COL].to_numpy())
        oof_pred.extend(preds)

    # Report both fold-averaged metrics and pooled out-of-fold metrics
    oof_metrics = compute_metrics(np.array(oof_true), np.array(oof_pred))
    return {
        "cv_mae_mean": float(np.mean(fold_maes)),
        "cv_rmse_mean": float(np.mean(fold_rmses)),
        "cv_r2_mean": float(np.mean(fold_r2s)),
        "cv_oof_mae": oof_metrics["mae"],
        "cv_oof_rmse": oof_metrics["rmse"],
        "cv_oof_r2": oof_metrics["r2"],
    }


def evaluate_test(
    estimator,
    df_dev: pd.DataFrame,
    df_test: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[dict[str, float], np.ndarray]:
    """Fit on full development window (1981-2012) and evaluate on held-out 2013-2017."""
    from sklearn.base import clone

    fitted = clone(estimator).fit(df_dev[feature_cols], df_dev[TARGET_COL])
    preds = fitted.predict(df_test[feature_cols])
    metrics = compute_metrics(df_test[TARGET_COL].to_numpy(), preds)
    return {
        "test_mae": metrics["mae"],
        "test_rmse": metrics["rmse"],
        "test_r2": metrics["r2"],
    }, preds


def tune_candidate(
    builder_fn,
    param_grid: dict,
    df_dev: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[object, dict, dict[str, float]]:
    """Lightweight expanding-year CV grid search selecting strictly by lowest cv_rmse_mean."""
    best_score = float("inf")
    best_params: dict = {}
    best_est = None
    best_cv: dict[str, float] = {}

    for params in ParameterGrid(param_grid):
        est = builder_fn(**params)
        cv = evaluate_cv(est, df_dev, feature_cols)
        if cv["cv_rmse_mean"] < best_score:
            best_score = cv["cv_rmse_mean"]
            best_params = dict(params)
            best_est = est
            best_cv = cv

    return best_est, best_params, best_cv


def make_candidates() -> list[dict]:
    """Define all 6 baseline/standard models plus hybrid trend+residual models."""
    resid_num_cols = ["area_1000_ha"] + WEATHER_COLS
    resid_weather_only = list(WEATHER_COLS)

    return [
        {
            "name": "DummyRegressor (Mean)",
            "group": "baseline",
            "features": ALL_FEATURE_COLS,
            "builder": lambda: DummyRegressor(strategy="mean"),
            "grid": {},
        },
        {
            "name": "LinearRegression (No Weather)",
            "group": "ablation",
            "features": CAT_COLS + BASE_NUM_COLS,
            "builder": lambda: Pipeline([
                ("pre", build_preprocessor(BASE_NUM_COLS, CAT_COLS, scale_num=True)),
                ("model", LinearRegression()),
            ]),
            "grid": {},
        },
        {
            "name": "LinearRegression (All Features)",
            "group": "standard",
            "features": ALL_FEATURE_COLS,
            "builder": lambda: Pipeline([
                ("pre", build_preprocessor(ALL_NUM_COLS, CAT_COLS, scale_num=True)),
                ("model", LinearRegression()),
            ]),
            "grid": {},
        },
        {
            "name": "DecisionTreeRegressor",
            "group": "standard",
            "features": ALL_FEATURE_COLS,
            "builder": lambda max_depth, min_samples_leaf: Pipeline([
                ("pre", build_preprocessor(ALL_NUM_COLS, CAT_COLS, scale_num=False)),
                (
                    "model",
                    DecisionTreeRegressor(
                        max_depth=max_depth,
                        min_samples_leaf=min_samples_leaf,
                        random_state=42,
                    ),
                ),
            ]),
            "grid": {"max_depth": [3, 5, 8], "min_samples_leaf": [3, 5, 10]},
        },
        {
            "name": "RandomForestRegressor",
            "group": "standard",
            "features": ALL_FEATURE_COLS,
            "builder": lambda n_estimators, max_depth, min_samples_leaf: Pipeline([
                ("pre", build_preprocessor(ALL_NUM_COLS, CAT_COLS, scale_num=False)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        min_samples_leaf=min_samples_leaf,
                        random_state=42,
                        n_jobs=1,
                    ),
                ),
            ]),
            "grid": {
                "n_estimators": [200],
                "max_depth": [5, 8, None],
                "min_samples_leaf": [2, 4],
            },
        },
        {
            "name": "XGBRegressor",
            "group": "standard",
            "features": ALL_FEATURE_COLS,
            "builder": lambda n_estimators, max_depth, learning_rate: Pipeline([
                ("pre", build_preprocessor(ALL_NUM_COLS, CAT_COLS, scale_num=False)),
                (
                    "model",
                    XGBRegressor(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        learning_rate=learning_rate,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=1.0,
                        random_state=42,
                        n_jobs=1,
                        verbosity=0,
                    ),
                ),
            ]),
            "grid": {
                "n_estimators": [150, 300],
                "max_depth": [2, 3, 4],
                "learning_rate": [0.03, 0.05],
            },
        },
        {
            "name": "LGBMRegressor",
            "group": "standard",
            "features": ALL_FEATURE_COLS,
            "builder": lambda n_estimators, max_depth, num_leaves, learning_rate: Pipeline([
                ("pre", build_preprocessor(ALL_NUM_COLS, CAT_COLS, scale_num=False)),
                (
                    "model",
                    LGBMRegressor(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        num_leaves=num_leaves,
                        learning_rate=learning_rate,
                        min_child_samples=10,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=42,
                        n_jobs=1,
                        verbose=-1,
                    ),
                ),
            ]),
            "grid": {
                "n_estimators": [150, 300],
                "max_depth": [3, 5],
                "num_leaves": [7, 15],
                "learning_rate": [0.03, 0.05],
            },
        },
        {
            "name": "Hybrid Trend + Ridge (Weather)",
            "group": "hybrid",
            "features": ALL_FEATURE_COLS,
            "builder": lambda alpha: TrendResidualRegressor(
                residual_estimator=Pipeline([
                    ("scaler", StandardScaler()),
                    ("ridge", Ridge(alpha=alpha)),
                ]),
                residual_cols=tuple(resid_weather_only),
            ),
            "grid": {"alpha": [1.0, 5.0, 10.0, 25.0, 50.0, 100.0]},
        },
        {
            "name": "Hybrid Log-Trend + Ridge (Weather)",
            "group": "hybrid_concave",
            "features": ALL_FEATURE_COLS,
            "builder": lambda alpha: TrendResidualRegressor(
                residual_estimator=Pipeline([
                    ("scaler", StandardScaler()),
                    ("ridge", Ridge(alpha=alpha)),
                ]),
                residual_cols=tuple(resid_weather_only),
                trend_mode="log",
            ),
            "grid": {"alpha": [1.0, 5.0, 10.0, 25.0, 50.0, 100.0]},
        },
        {
            "name": "Hybrid Log-Trend + RandomForest",
            "group": "hybrid_concave",
            "features": ALL_FEATURE_COLS,
            "builder": lambda max_depth, min_samples_leaf: TrendResidualRegressor(
                residual_estimator=RandomForestRegressor(
                    n_estimators=200,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    random_state=42,
                    n_jobs=1,
                ),
                residual_cols=tuple(resid_num_cols),
                trend_mode="log",
            ),
            "grid": {"max_depth": [3, 5], "min_samples_leaf": [4, 8, 12]},
        },
        {
            "name": "Hybrid Sqrt-Trend + Ridge (Weather)",
            "group": "hybrid_concave",
            "features": ALL_FEATURE_COLS,
            "builder": lambda alpha: TrendResidualRegressor(
                residual_estimator=Pipeline([
                    ("scaler", StandardScaler()),
                    ("ridge", Ridge(alpha=alpha)),
                ]),
                residual_cols=tuple(resid_weather_only),
                trend_mode="sqrt",
            ),
            "grid": {"alpha": [1.0, 5.0, 10.0, 25.0, 50.0, 100.0]},
        },
        {
            "name": "Hybrid Sqrt-Trend + RandomForest",
            "group": "hybrid_concave",
            "features": ALL_FEATURE_COLS,
            "builder": lambda max_depth, min_samples_leaf: TrendResidualRegressor(
                residual_estimator=RandomForestRegressor(
                    n_estimators=200,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    random_state=42,
                    n_jobs=1,
                ),
                residual_cols=tuple(resid_num_cols),
                trend_mode="sqrt",
            ),
            "grid": {"max_depth": [3, 5], "min_samples_leaf": [4, 8, 12]},
        },
        {
            "name": "Hybrid Trend + RandomForest",
            "group": "hybrid",
            "features": ALL_FEATURE_COLS,
            "builder": lambda max_depth, min_samples_leaf: TrendResidualRegressor(
                residual_estimator=RandomForestRegressor(
                    n_estimators=200,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    random_state=42,
                    n_jobs=1,
                ),
                residual_cols=tuple(resid_num_cols),
            ),
            "grid": {"max_depth": [3, 5], "min_samples_leaf": [4, 8, 12]},
        },
        {
            "name": "Hybrid Trend + XGBoost",
            "group": "hybrid",
            "features": ALL_FEATURE_COLS,
            "builder": lambda n_estimators, max_depth, learning_rate, reg_lambda: TrendResidualRegressor(
                residual_estimator=XGBRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=reg_lambda,
                    random_state=42,
                    n_jobs=1,
                    verbosity=0,
                ),
                residual_cols=tuple(resid_num_cols),
            ),
            "grid": {
                "n_estimators": [100, 200],
                "max_depth": [2, 3],
                "learning_rate": [0.03, 0.05],
                "reg_lambda": [5.0, 10.0],
            },
        },
        {
            "name": "Hybrid Trend + LightGBM",
            "group": "hybrid",
            "features": ALL_FEATURE_COLS,
            "builder": lambda n_estimators, max_depth, learning_rate, reg_lambda: TrendResidualRegressor(
                residual_estimator=LGBMRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    num_leaves=7,
                    learning_rate=learning_rate,
                    min_child_samples=15,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=reg_lambda,
                    random_state=42,
                    n_jobs=1,
                    verbose=-1,
                ),
                residual_cols=tuple(resid_num_cols),
            ),
            "grid": {
                "n_estimators": [100, 200],
                "max_depth": [2, 3],
                "learning_rate": [0.03, 0.05],
                "reg_lambda": [5.0, 10.0],
            },
        },
    ]


def save_plots(comparison_df: pd.DataFrame, preds_df: pd.DataFrame, winner_name: str) -> None:
    """Save model comparison and test-set diagnostic plots."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. CV vs Test RMSE Comparison
    plot_df = comparison_df.sort_values("cv_rmse_mean", ascending=True).copy()
    y_pos = np.arange(len(plot_df))
    height = 0.38

    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.barh(y_pos - height / 2, plot_df["cv_rmse_mean"], height=height, color="#1976D2", label="CV RMSE (1993–2012, 4 folds)")
    ax.barh(y_pos + height / 2, plot_df["test_rmse"], height=height, color="#EF6C00", label="Test RMSE (2013–2017, unseen)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["model_name"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("RMSE (kg/ha) — lower is better")
    ax.set_title("CropCast AI Yield Model Comparison (Chronological Validation)", fontsize=12, fontweight="bold")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "01_model_comparison_rmse.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Winning model Actual vs Predicted on held-out 2013-2017
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    y_true = preds_df["actual_yield_kg_per_ha"]
    y_pred = preds_df["predicted_yield_kg_per_ha"]
    lo = min(y_true.min(), y_pred.min()) - 150
    hi = max(y_true.max(), y_pred.max()) + 150

    axes[0].scatter(y_true, y_pred, color="#2E7D32", alpha=0.85, edgecolor="white", s=55)
    axes[0].plot([lo, hi], [lo, hi], "r--", linewidth=1.6, label="Perfect Prediction")
    axes[0].set_xlim(lo, hi)
    axes[0].set_ylim(lo, hi)
    axes[0].set_title(f"Actual vs. Predicted (2013–2017)\n{winner_name}", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Actual Yield (kg/ha)")
    axes[0].set_ylabel("Predicted Yield (kg/ha)")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # Right: Haryana 7-district yearly average actual vs predicted
    yearly = preds_df.groupby("year")[["actual_yield_kg_per_ha", "predicted_yield_kg_per_ha"]].mean()
    axes[1].plot(yearly.index, yearly["actual_yield_kg_per_ha"], marker="o", linewidth=2.2, color="#1B5E20", label="Actual 7-District Mean")
    axes[1].plot(yearly.index, yearly["predicted_yield_kg_per_ha"], marker="s", linestyle="--", linewidth=2.2, color="#EF6C00", label="Predicted 7-District Mean")
    axes[1].set_title("Held-Out Test Trend (2013–2017)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Agricultural Year (ICRISAT)")
    axes[1].set_ylabel("Mean Yield (kg/ha)")
    axes[1].set_xticks(yearly.index)
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "02_actual_vs_predicted_test.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def compute_training_ranges(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Record genuine numeric min/max/mean/std bounds to power Phase 10 guardrails."""
    ranges: dict[str, dict[str, float]] = {}
    for col in ALL_NUM_COLS:
        s = df[col]
        ranges[col] = {
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "p05": round(float(s.quantile(0.05)), 4),
            "p95": round(float(s.quantile(0.95)), 4),
        }
    return ranges


def main() -> None:
    assert DATA_PATH.exists(), f"Merged dataset not found: {DATA_PATH}"
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH).sort_values(["district", "year"]).reset_index(drop=True)
    df_dev = df.loc[df["year"] <= TRAIN_END_YEAR].copy()
    df_test = df.loc[df["year"].between(TEST_START_YEAR, TEST_END_YEAR)].copy()

    print("=== CropCast AI — Wheat Yield Modeling (Phase 3) ===")
    print(f"Dataset        : {DATA_PATH.name} ({len(df)} rows, {df['year'].min()}-{df['year'].max()})")
    print(f"Dev (CV) set   : {len(df_dev)} rows ({df_dev['year'].min()}-{df_dev['year'].max()})")
    print(f"Test set       : {len(df_test)} rows ({df_test['year'].min()}-{df_test['year'].max()})")
    print(f"CV folds       : {CV_FOLDS}\n")

    results: list[dict] = []
    fitted_specs: dict[str, dict] = {}

    for spec in make_candidates():
        name = spec["name"]
        features = spec["features"]

        if spec["grid"]:
            best_est, best_params, cv_metrics = tune_candidate(
                spec["builder"], spec["grid"], df_dev, features
            )
        else:
            best_est = spec["builder"]()
            best_params = {}
            cv_metrics = evaluate_cv(best_est, df_dev, features)

        test_metrics, test_preds = evaluate_test(best_est, df_dev, df_test, features)

        row = {
            "model_name": name,
            "group": spec["group"],
            **cv_metrics,
            **test_metrics,
            "best_params": json.dumps(best_params),
        }
        results.append(row)
        fitted_specs[name] = {
            "estimator": best_est,
            "features": features,
            "best_params": best_params,
            "cv_metrics": cv_metrics,
            "test_metrics": test_metrics,
            "test_preds": test_preds,
        }

        print(
            f"{name:<34} | CV RMSE: {cv_metrics['cv_rmse_mean']:7.2f} "
            f"| CV R2: {cv_metrics['cv_r2_mean']:+6.3f} "
            f"| Test RMSE: {test_metrics['test_rmse']:7.2f} "
            f"| Test R2: {test_metrics['test_r2']:+6.3f}",
            flush=True,
        )

    comparison_df = pd.DataFrame(results).sort_values("cv_rmse_mean", ascending=True).reset_index(drop=True)
    comparison_path = ARTIFACT_DIR / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    # Select winning model strictly by lowest CV RMSE (no peeking at test set!)
    winner_name = str(comparison_df.iloc[0]["model_name"])
    winner = fitted_specs[winner_name]

    # 1989 anomaly sensitivity test using the winning architecture
    df_dev_no1989 = df_dev.loc[df_dev["year"] != 1989].copy()
    cv_no1989 = evaluate_cv(winner["estimator"], df_dev_no1989, winner["features"])
    print("\n=== 1989 Area-Spike Sensitivity Check (Winning Model) ===")
    print(f"CV RMSE WITH 1989    : {winner['cv_metrics']['cv_rmse_mean']:.2f} kg/ha")
    print(f"CV RMSE WITHOUT 1989 : {cv_no1989['cv_rmse_mean']:.2f} kg/ha")
    print(
        f"Difference           : {cv_no1989['cv_rmse_mean'] - winner['cv_metrics']['cv_rmse_mean']:+.2f} kg/ha"
    )

    # Save held-out test predictions (clearly separating actuals from predictions)
    preds_df = df_test[["year", "district", "area_1000_ha", TARGET_COL]].copy()
    preds_df = preds_df.rename(columns={TARGET_COL: "actual_yield_kg_per_ha"})
    preds_df["predicted_yield_kg_per_ha"] = np.round(winner["test_preds"], 2)
    preds_df["residual_kg_per_ha"] = np.round(
        preds_df["actual_yield_kg_per_ha"] - preds_df["predicted_yield_kg_per_ha"], 2
    )
    preds_path = ARTIFACT_DIR / "predictions_test_2013_2017.csv"
    preds_df.to_csv(preds_path, index=False)

    # Save diagnostic plots
    save_plots(comparison_df, preds_df, winner_name)

    # Refit winning architecture on full genuine dataset (1981-2017) for inference
    from sklearn.base import clone

    final_model = clone(winner["estimator"]).fit(df[winner["features"]], df[TARGET_COL])
    model_path = ARTIFACT_DIR / "yield_model_v1.joblib"
    joblib.dump(final_model, model_path)

    metadata = {
        "model_version": MODEL_VERSION,
        "selected_model": winner_name,
        "selection_criterion": "lowest cv_rmse_mean (4 expanding-year CV folds, 1993-2012)",
        "best_params": winner["best_params"],
        "target": TARGET_COL,
        "features": winner["features"],
        "categorical_features": CAT_COLS,
        "numeric_features": [c for c in winner["features"] if c not in CAT_COLS],
        "valid_districts": sorted(df["district"].unique().tolist()),
        "dataset_file": str(DATA_PATH.relative_to(ROOT_DIR)).replace("\\", "/"),
        "dataset_rows_total": int(len(df)),
        "dataset_year_range": [int(df["year"].min()), int(df["year"].max())],
        "eval_train_years": [int(df_dev["year"].min()), int(df_dev["year"].max())],
        "eval_test_years": [TEST_START_YEAR, TEST_END_YEAR],
        "cv_metrics": {k: round(v, 4) for k, v in winner["cv_metrics"].items()},
        "test_metrics_2013_2017": {k: round(v, 4) for k, v in winner["test_metrics"].items()},
        "sensitivity_1989_cv_rmse": {
            "with_1989": round(winner["cv_metrics"]["cv_rmse_mean"], 4),
            "without_1989": round(cv_no1989["cv_rmse_mean"], 4),
        },
        "training_ranges": compute_training_ranges(df),
        "limitations": [
            "Historical ICRISAT yield observations end at agricultural year 2017-18 (labeled 2017).",
            "Soil pH/NPK and district fertilizer series are omitted due to lack of aligned 1981-2017 data.",
            "Predictions are decision-support estimates, not guaranteed agricultural outcomes.",
            "Trend extrapolation beyond 2017 assumes historical secular yield growth continues linearly.",
        ],
    }
    metadata_path = ARTIFACT_DIR / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\n=== Selected Winning Model: {winner_name} ===")
    print(f"Best params     : {winner['best_params']}")
    print(
        f"CV Metrics      : MAE={winner['cv_metrics']['cv_mae_mean']:.2f}, "
        f"RMSE={winner['cv_metrics']['cv_rmse_mean']:.2f}, "
        f"R2={winner['cv_metrics']['cv_r2_mean']:.3f}"
    )
    print(
        f"Test (2013-17)  : MAE={winner['test_metrics']['test_mae']:.2f}, "
        f"RMSE={winner['test_metrics']['test_rmse']:.2f}, "
        f"R2={winner['test_metrics']['test_r2']:.3f}"
    )
    print(f"\nSaved artifacts :")
    print(f"  - {model_path}")
    print(f"  - {metadata_path}")
    print(f"  - {comparison_path}")
    print(f"  - {preds_path}")
    print(f"  - {PLOTS_DIR / '01_model_comparison_rmse.png'}")
    print(f"  - {PLOTS_DIR / '02_actual_vs_predicted_test.png'}")


if __name__ == "__main__":
    main()
