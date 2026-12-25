"""Reusable custom scikit-learn estimators for CropCast AI wheat yield prediction.

Keeping custom estimator classes in a dedicated importable module (instead of __main__
inside train.py) ensures joblib can safely deserialize saved models inside FastAPI or
other inference scripts later.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder


def _transform_year_linear(year_values: np.ndarray) -> np.ndarray:
    """Identity linear year trend."""
    return np.asarray(year_values, dtype=float)


def _transform_year_log(year_values: np.ndarray) -> np.ndarray:
    """Concave diminishing-returns trend anchored at 1965 (Green Revolution baseline)."""
    shifted = np.maximum(np.asarray(year_values, dtype=float) - 1965.0, 1.0)
    return np.log(shifted)


def _transform_year_sqrt(year_values: np.ndarray) -> np.ndarray:
    """Moderate diminishing-returns trend anchored at 1975."""
    shifted = np.maximum(np.asarray(year_values, dtype=float) - 1975.0, 1.0)
    return np.sqrt(shifted)


TREND_TRANSFORMS = {
    "linear": _transform_year_linear,
    "log": _transform_year_log,
    "sqrt": _transform_year_sqrt,
}


class TrendResidualRegressor(BaseEstimator, RegressorMixin):
    """Two-stage hybrid regressor for trending panel data.

    Stage 1 (Trend Model):
        Fits a LinearRegression on a transformed `year` trend basis (`linear`, `log`,
        or `sqrt` for diminishing returns) plus one-hot-encoded `district` to extrapolate
        long-term yield growth and capture district baselines.

    Stage 2 (Residual Model):
        Fits an arbitrary scikit-learn estimator on the remaining features (area +
        Rabi-season weather) to predict the residual (actual_yield - trend_prediction).

    Why? Pure tree-based models (Random Forest, XGBoost, LightGBM) cannot extrapolate
    beyond the maximum `year` seen during training, while a straight-line trend can
    overshoot plateauing agricultural yields. Separating a concave trend from weather
    residuals handles both diminishing returns and nonlinear weather shocks.
    """

    def __init__(
        self,
        residual_estimator,
        trend_cols: tuple[str, ...] = ("year", "district"),
        residual_cols: tuple[str, ...] = (),
        use_district_in_residual: bool = False,
        trend_mode: str = "linear",
    ) -> None:
        self.residual_estimator = residual_estimator
        self.trend_cols = trend_cols
        self.residual_cols = residual_cols
        self.use_district_in_residual = use_district_in_residual
        self.trend_mode = trend_mode

    def _build_trend_pipeline(self) -> Pipeline:
        if self.trend_mode not in TREND_TRANSFORMS:
            raise ValueError(
                f"Unknown trend_mode={self.trend_mode!r}. Expected one of {list(TREND_TRANSFORMS)}."
            )
        year_fn = TREND_TRANSFORMS[self.trend_mode]
        pre = ColumnTransformer(
            transformers=[
                ("num", FunctionTransformer(year_fn, validate=False), ["year"]),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    ["district"],
                ),
            ],
            remainder="drop",
        )
        return Pipeline([("pre", pre), ("lin", LinearRegression())])

    def _select_residual_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        cols = list(self.residual_cols)
        if self.use_district_in_residual and "district" not in cols:
            cols.append("district")
        return X[cols]

    def fit(self, X: pd.DataFrame, y):
        y_arr = np.asarray(y, dtype=float)

        # Stage 1: fit secular trend + district intercept
        self.trend_model_ = self._build_trend_pipeline()
        self.trend_model_.fit(X[list(self.trend_cols)], y_arr)
        trend_pred = self.trend_model_.predict(X[list(self.trend_cols)])

        # Stage 2: fit nonlinear / regularized model on detrended residuals
        residuals = y_arr - trend_pred
        self.residual_model_ = clone(self.residual_estimator)
        self.residual_model_.fit(self._select_residual_frame(X), residuals)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        trend_pred = self.trend_model_.predict(X[list(self.trend_cols)])
        resid_pred = self.residual_model_.predict(self._select_residual_frame(X))
        return trend_pred + resid_pred
