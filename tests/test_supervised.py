"""Unit tests for autospred.supervised utility functions and LazyRegressor."""

from __future__ import annotations

import math
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from autospred.supervised import (
    LazyRegressor,
    adjusted_r_squared,
    get_card_split,
    _build_preprocessor,
)


# ---------------------------------------------------------------------------
# adjusted_r_squared
# ---------------------------------------------------------------------------

class TestAdjustedRSquared:
    def test_perfect_fit(self):
        assert adjusted_r_squared(1.0, 100, 5) == 1.0

    def test_zero_r2(self):
        result = adjusted_r_squared(0.0, 100, 5)
        expected = 1.0 - (99 / 94)
        assert abs(result - expected) < 1e-10

    def test_edge_case_n_equals_p_plus_1(self):
        """When n == p + 1, denominator is zero → NaN."""
        result = adjusted_r_squared(0.5, 6, 5)
        assert math.isnan(result)

    def test_typical_value(self):
        r2, n, p = 0.85, 200, 10
        expected = 1.0 - (1.0 - 0.85) * (199 / 189)
        result = adjusted_r_squared(r2, n, p)
        assert abs(result - expected) < 1e-10

    def test_negative_r2(self):
        """Negative R² should still compute a valid adjusted value."""
        result = adjusted_r_squared(-0.5, 50, 3)
        assert isinstance(result, float)
        assert result < -0.5  # adjusted R² is worse for negative R²


# ---------------------------------------------------------------------------
# get_card_split
# ---------------------------------------------------------------------------

class TestGetCardSplit:
    def test_basic_split(self):
        df = pd.DataFrame(
            {
                "low": ["a", "b", "c"] * 10,          # 3 unique
                "high": [str(i) for i in range(30)],   # 30 unique
            }
        )
        cols = pd.Index(["low", "high"])
        low, high = get_card_split(df, cols, n=11)
        assert list(low) == ["low"]
        assert list(high) == ["high"]

    def test_all_low(self):
        df = pd.DataFrame({"a": ["x"] * 5, "b": ["y", "z"] * 2 + ["y"]})
        cols = pd.Index(["a", "b"])
        low, high = get_card_split(df, cols, n=11)
        assert len(low) == 2
        assert len(high) == 0

    def test_all_high(self):
        df = pd.DataFrame(
            {"a": list(range(20)), "b": list(range(20))}
        ).astype(str)
        cols = pd.Index(["a", "b"])
        low, high = get_card_split(df, cols, n=5)
        assert len(low) == 0
        assert len(high) == 2

    def test_custom_threshold(self):
        df = pd.DataFrame({"col": list("abcde") * 2})
        cols = pd.Index(["col"])
        low, high = get_card_split(df, cols, n=4)
        assert list(high) == ["col"]


# ---------------------------------------------------------------------------
# _build_preprocessor
# ---------------------------------------------------------------------------

class TestBuildPreprocessor:
    def test_numeric_only(self):
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        pp = _build_preprocessor(df)
        result = pp.fit_transform(df)
        assert result.shape == (3, 2)

    def test_mixed_types(self):
        df = pd.DataFrame(
            {
                "num": [1.0, 2.0, 3.0],
                "cat": ["a", "b", "a"],
            }
        )
        pp = _build_preprocessor(df)
        result = pp.fit_transform(df)
        # numeric (1) + one-hot (2 categories) = 3
        assert result.shape[0] == 3
        assert result.shape[1] >= 2

    def test_handles_missing(self):
        df = pd.DataFrame(
            {
                "num": [1.0, np.nan, 3.0],
                "cat": ["a", None, "b"],
            }
        )
        pp = _build_preprocessor(df)
        result = pp.fit_transform(df)
        assert not np.isnan(result).any()


# ---------------------------------------------------------------------------
# LazyRegressor
# ---------------------------------------------------------------------------

class TestLazyRegressorInit:
    def test_default_params(self):
        reg = LazyRegressor()
        assert reg.verbose == 0
        assert reg.ignore_warnings is True
        assert reg.custom_metric is None
        assert reg.predictions is False
        assert reg.random_state == 42
        assert reg.regressors == "all"

    def test_custom_params(self):
        metric_fn = lambda y, yp: 0.5
        reg = LazyRegressor(
            verbose=2,
            ignore_warnings=False,
            custom_metric=metric_fn,
            predictions=True,
            random_state=99,
        )
        assert reg.verbose == 2
        assert reg.ignore_warnings is False
        assert reg.custom_metric is metric_fn
        assert reg.predictions is True
        assert reg.random_state == 99


class TestLazyRegressorFit:
    @pytest.fixture
    def small_dataset(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.standard_normal((30, 3)), columns=["a", "b", "c"])
        y = rng.standard_normal(30)
        return X, y

    def test_fit_with_sklearn_subset(self, small_dataset):
        """Fit with a small subset of sklearn models to keep the test fast."""
        from sklearn.linear_model import LinearRegression, Ridge

        from autospred.base import SklearnModel

        regressors = [
            ("LinearRegression", SklearnModel(LinearRegression)),
            ("Ridge", SklearnModel(Ridge)),
        ]
        reg = LazyRegressor(regressors=regressors)
        X, y = small_dataset
        scores = reg.fit(X, y)

        assert isinstance(scores, pd.DataFrame)
        assert len(scores) == 2
        assert "R-Squared" in scores.columns
        assert "Adjusted R-Squared" in scores.columns
        assert "RMSE" in scores.columns
        assert "Time Taken" in scores.columns

    def test_fit_returns_predictions(self, small_dataset):
        from sklearn.linear_model import LinearRegression

        from autospred.base import SklearnModel

        regressors = [("LinearRegression", SklearnModel(LinearRegression))]
        reg = LazyRegressor(regressors=regressors, predictions=True)
        X, y = small_dataset
        result = reg.fit(X, y)

        assert isinstance(result, tuple)
        scores, preds = result
        assert isinstance(preds, pd.DataFrame)
        assert "LinearRegression" in preds.columns
        assert len(preds) == len(y)

    def test_fit_with_custom_metric(self, small_dataset):
        from sklearn.linear_model import LinearRegression

        from autospred.base import SklearnModel

        def my_metric(y_true, y_pred):
            return float(np.mean(np.abs(y_true - y_pred)))

        regressors = [("LinearRegression", SklearnModel(LinearRegression))]
        reg = LazyRegressor(regressors=regressors, custom_metric=my_metric)
        X, y = small_dataset
        scores = reg.fit(X, y)

        assert "my_metric" in scores.columns

    def test_fit_ignores_failing_model(self, small_dataset):
        """A model that raises should be silently skipped."""
        from sklearn.linear_model import LinearRegression

        from autospred.base import SklearnModel

        broken = MagicMock()
        broken.fit.side_effect = RuntimeError("boom")

        regressors = [
            ("Broken", broken),
            ("LinearRegression", SklearnModel(LinearRegression)),
        ]
        reg = LazyRegressor(regressors=regressors, ignore_warnings=True)
        X, y = small_dataset
        scores = reg.fit(X, y)

        assert len(scores) == 1
        assert scores.index[0] == "LinearRegression"

    def test_fit_with_numpy_X(self, small_dataset):
        """Accept raw numpy arrays, not just DataFrames."""
        from sklearn.linear_model import Ridge

        from autospred.base import SklearnModel

        X_df, y = small_dataset
        X_arr = X_df.values

        regressors = [("Ridge", SklearnModel(Ridge))]
        reg = LazyRegressor(regressors=regressors)
        scores = reg.fit(X_arr, y)

        assert isinstance(scores, pd.DataFrame)
        assert len(scores) == 1


class TestLazyRegressorProvideModels:
    def test_provide_models_before_fit_raises(self):
        reg = LazyRegressor()
        with pytest.raises(RuntimeError, match="No models available"):
            reg.provide_models()

    def test_provide_models_after_fit(self):
        from sklearn.linear_model import LinearRegression

        from autospred.base import SklearnModel

        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.standard_normal((20, 2)), columns=["x1", "x2"])
        y = rng.standard_normal(20)

        regressors = [("LinearRegression", SklearnModel(LinearRegression))]
        reg = LazyRegressor(regressors=regressors)
        reg.fit(X, y)

        models = reg.provide_models()
        assert "LinearRegression" in models


class TestLazyRegressorResolve:
    def test_resolve_all(self):
        reg = LazyRegressor(regressors="all")
        resolved = reg._resolve_regressors()
        assert len(resolved) > 0
        # Each entry should be a (name, model) tuple
        for name, model in resolved:
            assert isinstance(name, str)

    def test_resolve_invalid_type_raises(self):
        reg = LazyRegressor(regressors=[42])
        with pytest.raises(TypeError, match="Expected"):
            reg._resolve_regressors()
