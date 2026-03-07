"""Automated spatial regression benchmarking.

Provides :class:`LazyRegressor`, which fits and compares dozens of
regression models — including scikit-learn, XGBoost, LightGBM, PySAL spreg,
and MGWR — in a single call.
"""

from __future__ import annotations

import logging
import time
import warnings
from typing import Any, Callable, Sequence

import lightgbm
import numpy as np
import pandas as pd
import xgboost
from mgwr.gwr import MGWR
from sklearn.base import RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.utils import all_estimators
from spreg import (
    GM_Combo,
    GM_Combo_Het,
    GM_Combo_Hom,
    GM_Endog_Error,
    GM_Endog_Error_Het,
    GM_Endog_Error_Hom,
    GM_Error,
    GM_Error_Het,
    GM_Error_Hom,
    GM_Lag,
    GMM_Error,
    ML_Error,
    ML_Lag,
    NSLX,
)
from tqdm import tqdm

from autospred.base import MGWRModel, PysalSpregModel, SklearnModel

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model registry helpers
# ---------------------------------------------------------------------------

#: Sklearn estimators excluded from the benchmark (incompatible signatures,
#: multi-output only, or ensemble meta-estimators).
EXCLUDED_REGRESSORS: frozenset[str] = frozenset(
    {
        "TheilSenRegressor",
        "ARDRegression",
        "CCA",
        "IsotonicRegression",
        "StackingRegressor",
        "MultiOutputRegressor",
        "MultiTaskElasticNet",
        "MultiTaskElasticNetCV",
        "MultiTaskLasso",
        "MultiTaskLassoCV",
        "PLSCanonical",
        "PLSRegression",
        "RadiusNeighborsRegressor",
        "RegressorChain",
        "VotingRegressor",
    }
)

SPREG_MODELS: list[tuple[str, type]] = [
    ("spreg.GM_Lag", GM_Lag),
    ("spreg.ML_Lag", ML_Lag),
    ("spreg.ML_Error", ML_Error),
    ("spreg.GMM_Error", GMM_Error),
    ("spreg.GM_Error", GM_Error),
    ("spreg.GM_Error_Het", GM_Error_Het),
    ("spreg.GM_Error_Hom", GM_Error_Hom),
    ("spreg.GM_Combo", GM_Combo),
    ("spreg.GM_Combo_Het", GM_Combo_Het),
    ("spreg.GM_Combo_Hom", GM_Combo_Hom),
    ("spreg.GM_Endog_Error", GM_Endog_Error),
    ("spreg.GM_Endog_Error_Het", GM_Endog_Error_Het),
    ("spreg.GM_Endog_Error_Hom", GM_Endog_Error_Hom),
    ("spreg.NSLX", NSLX),
]

BOOSTING_MODELS: list[tuple[str, type]] = [
    ("XGBRegressor", xgboost.XGBRegressor),
    ("LGBMRegressor", lightgbm.LGBMRegressor),
]


def _build_model_registry() -> list[tuple[str, Any]]:
    """Lazily build the full model registry.

    Models are wrapped in their adapter class only when needed so that
    import-time side effects (e.g., sklearn estimator instantiation) are
    avoided.
    """
    registry: list[tuple[str, Any]] = []

    # Scikit-learn regressors
    for name, cls in all_estimators():
        if issubclass(cls, RegressorMixin) and name not in EXCLUDED_REGRESSORS:
            registry.append((name, SklearnModel(cls)))

    # Spreg spatial models
    for name, cls in SPREG_MODELS:
        registry.append((name, PysalSpregModel(cls)))

    # Boosting models (sklearn-compatible API)
    for name, cls in BOOSTING_MODELS:
        registry.append((name, SklearnModel(cls)))

    # MGWR
    registry.append(("mgwr.MGWR", MGWRModel(MGWR)))

    return registry


# ---------------------------------------------------------------------------
# Preprocessing pipelines
# ---------------------------------------------------------------------------

_numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
    ]
)

_categorical_low_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoding", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
)

_categorical_high_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoding", OrdinalEncoder()),
    ]
)


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def get_card_split(
    df: pd.DataFrame,
    cols: pd.Index,
    n: int = 11,
) -> tuple[pd.Index, pd.Index]:
    """Split categorical columns by cardinality.

    Parameters
    ----------
    df : pandas.DataFrame
        Source dataframe.
    cols : pandas.Index
        Categorical column names.
    n : int, default 11
        Threshold; columns with more than *n* unique values are
        classified as "high cardinality".

    Returns
    -------
    card_low : pandas.Index
        Columns with cardinality <= *n*.
    card_high : pandas.Index
        Columns with cardinality > *n*.
    """
    high_mask = df[cols].nunique() > n
    return cols[~high_mask], cols[high_mask]


def adjusted_r_squared(r2: float, n: int, p: int) -> float:
    """Compute the adjusted R² statistic.

    Parameters
    ----------
    r2 : float
        Unadjusted R² value.
    n : int
        Number of observations.
    p : int
        Number of explanatory variables.

    Returns
    -------
    float
        Adjusted R².
    """
    if n - p - 1 == 0:
        return float("nan")
    return 1.0 - (1.0 - r2) * ((n - 1) / (n - p - 1))


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create a column transformer for the given feature matrix."""
    numeric_features = X.select_dtypes(include=[np.number]).columns
    categorical_features = X.select_dtypes(include=["object", "string"]).columns
    cat_low, cat_high = get_card_split(X, categorical_features)

    return ColumnTransformer(
        transformers=[
            ("numeric", _numeric_pipeline, numeric_features),
            ("categorical_low", _categorical_low_pipeline, cat_low),
            ("categorical_high", _categorical_high_pipeline, cat_high),
        ]
    )


# ---------------------------------------------------------------------------
# LazyRegressor
# ---------------------------------------------------------------------------


class LazyRegressor:
    """Benchmark many regression models in a single call.

    Fits scikit-learn regressors, PySAL spreg spatial models, boosting
    models (XGBoost / LightGBM), and MGWR, then returns a ranked
    comparison table.

    Parameters
    ----------
    verbose : int, default 0
        Verbosity level. Set > 0 to print per-model scores.
    ignore_warnings : bool, default True
        If ``True``, suppress warnings and silently skip models that fail.
    custom_metric : callable or None, default None
        A function ``f(y_true, y_pred) -> float`` used as an additional
        evaluation metric.
    predictions : bool, default False
        If ``True``, return a DataFrame of predictions alongside scores.
    random_state : int, default 42
        Random seed (currently unused; reserved for future shuffling /
        cross-validation support).
    regressors : list[type] or ``"all"``, default ``"all"``
        List of model wrapper instances to benchmark, or ``"all"`` to use
        the full registry.

    Examples
    --------
    >>> from autospred import LazyRegressor
    >>> reg = LazyRegressor(verbose=0, ignore_warnings=True)
    >>> scores = reg.fit(X, y, coords=coords, W=W)
    """

    def __init__(
        self,
        verbose: int = 0,
        ignore_warnings: bool = True,
        custom_metric: Callable[..., float] | None = None,
        predictions: bool = False,
        random_state: int = 42,
        regressors: Sequence[Any] | str = "all",
    ) -> None:
        self.verbose = verbose
        self.ignore_warnings = ignore_warnings
        self.custom_metric = custom_metric
        self.predictions = predictions
        self.random_state = random_state
        self.regressors = regressors

        # Populated after fit()
        self.models_: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: np.ndarray,
        *,
        coords: np.ndarray | None = None,
        W: Any | None = None,
    ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
        """Fit all registered models and return a ranked comparison table.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix.
        y : array-like of shape (n_samples,)
            Target variable.
        coords : array-like of shape (n_samples, 2), optional
            Spatial coordinates (required by MGWR).
        W : libpysal.weights.W, optional
            Spatial weight matrix (required by spreg models).

        Returns
        -------
        scores : pandas.DataFrame
            Per-model metrics sorted by Adjusted R² (descending).
        predictions : pandas.DataFrame
            Only returned when ``self.predictions is True``.
        """
        X = pd.DataFrame(X) if isinstance(X, np.ndarray) else X.copy()

        # Preprocess
        preprocessor = _build_preprocessor(X)
        X_transformed = preprocessor.fit_transform(X)

        # Resolve model list
        models_to_run = self._resolve_regressors()

        # Accumulate results
        results: list[dict[str, Any]] = []
        prediction_map: dict[str, np.ndarray] = {}

        for name, model in tqdm(models_to_run, disable=self.verbose == 0):
            start = time.perf_counter()
            try:
                y_pred = self._fit_predict_one(
                    model,
                    X_transformed,
                    y,
                    coords=coords,
                    W=W,
                )
            except Exception as exc:
                if not self.ignore_warnings:
                    logger.warning("Model %s failed: %s", name, exc)
                continue

            elapsed = time.perf_counter() - start
            self.models_[name] = model

            r2 = r2_score(y, y_pred)
            adj_r2 = adjusted_r_squared(
                r2, X_transformed.shape[0], X_transformed.shape[1]
            )
            rmse = float(np.sqrt(mean_squared_error(y, y_pred)))

            row: dict[str, Any] = {
                "Model": name,
                "Adjusted R-Squared": adj_r2,
                "R-Squared": r2,
                "RMSE": rmse,
                "Time Taken": elapsed,
            }

            if self.custom_metric is not None:
                row[self.custom_metric.__name__] = self.custom_metric(y, y_pred)

            results.append(row)

            if self.verbose > 0:
                logger.info(row)

            if self.predictions:
                prediction_map[name] = np.asarray(y_pred).flatten()

        scores_df = (
            pd.DataFrame(results)
            .sort_values("Adjusted R-Squared", ascending=False)
            .set_index("Model")
        )

        if self.predictions:
            return scores_df, pd.DataFrame(prediction_map)
        return scores_df

    def provide_models(self) -> dict[str, Any]:
        """Return all fitted model objects.

        Returns
        -------
        dict[str, BaseModel]
            Mapping of model name to fitted wrapper instance.

        Raises
        ------
        RuntimeError
            If ``fit()`` has not been called.
        """
        if not self.models_:
            raise RuntimeError("No models available. Call fit() first.")
        return self.models_

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_regressors(self) -> list[tuple[str, Any]]:
        """Normalise the ``regressors`` parameter into a list of (name, model) pairs."""
        if self.regressors == "all":
            return _build_model_registry()

        resolved: list[tuple[str, Any]] = []
        for reg in self.regressors:  # type: ignore[union-attr]
            if isinstance(reg, tuple) and len(reg) == 2:
                resolved.append(reg)
            elif hasattr(reg, "__name__"):
                resolved.append((reg.__name__, reg))
            else:
                raise TypeError(
                    f"Expected (name, model) tuple or class, got {type(reg)}"
                )
        return resolved

    @staticmethod
    def _fit_predict_one(
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        *,
        coords: np.ndarray | None,
        W: Any | None,
    ) -> np.ndarray:
        """Fit a single model and return its predictions."""
        if isinstance(model, MGWRModel):
            if coords is None:
                raise ValueError("MGWR requires `coords`.")
            model.fit(X, y, coords=coords)
            return model.predict()
        elif isinstance(model, PysalSpregModel):
            if W is None:
                raise ValueError("PySAL spreg models require a weight matrix `W`.")
            model.fit(X, y, W=W)
            return model.predict()
        else:
            model.fit(X, y)
            return model.predict(X)


# Backwards-compatible alias
Regression = LazyRegressor
