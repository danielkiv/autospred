"""Unit tests for autospred.base model wrappers."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from autospred.base import BaseModel, MGWRModel, PysalSpregModel, SklearnModel


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_X():
    """Simple 20×3 feature matrix."""
    rng = np.random.default_rng(42)
    return rng.standard_normal((20, 3))


@pytest.fixture
def sample_y():
    """Simple 20-element target vector."""
    rng = np.random.default_rng(42)
    return rng.standard_normal(20)


@pytest.fixture
def sample_coords():
    """Simple 20×2 coordinate array."""
    rng = np.random.default_rng(42)
    return rng.standard_normal((20, 2))


# ---------------------------------------------------------------------------
# BaseModel cannot be instantiated
# ---------------------------------------------------------------------------


class TestBaseModel:
    def test_cannot_instantiate(self):
        with pytest.raises(TypeError):
            BaseModel()


# ---------------------------------------------------------------------------
# SklearnModel
# ---------------------------------------------------------------------------


class TestSklearnModel:
    def test_fit_predict(self, sample_X, sample_y):
        """Model should fit and predict without error."""
        from sklearn.linear_model import LinearRegression

        model = SklearnModel(LinearRegression)
        model.fit(sample_X, sample_y)
        preds = model.predict(sample_X)

        assert preds.shape == sample_y.shape
        assert model.model_ is not None

    def test_predict_before_fit_raises(self, sample_X):
        from sklearn.linear_model import Ridge

        model = SklearnModel(Ridge)
        with pytest.raises(RuntimeError, match="not been fitted"):
            model.predict(sample_X)

    def test_predict_without_X_raises(self, sample_X, sample_y):
        from sklearn.linear_model import Ridge

        model = SklearnModel(Ridge)
        model.fit(sample_X, sample_y)
        with pytest.raises(ValueError, match="requires feature matrix"):
            model.predict(None)

    def test_different_regressors(self, sample_X, sample_y):
        """Smoke test: multiple sklearn regressors should work."""
        from sklearn.tree import DecisionTreeRegressor
        from sklearn.neighbors import KNeighborsRegressor

        for cls in (DecisionTreeRegressor, KNeighborsRegressor):
            model = SklearnModel(cls)
            model.fit(sample_X, sample_y)
            preds = model.predict(sample_X)
            assert preds.shape == sample_y.shape


# ---------------------------------------------------------------------------
# PysalSpregModel
# ---------------------------------------------------------------------------


class TestPysalSpregModel:
    def test_fit_predict_with_mock(self, sample_X, sample_y):
        """Using a mock spreg class to avoid heavy dependencies in CI."""
        mock_cls = MagicMock()
        mock_result = MagicMock()
        mock_result.predy = np.ones(20)
        mock_cls.return_value = mock_result

        W = MagicMock()

        model = PysalSpregModel(mock_cls)
        model.fit(sample_X, sample_y, W=W)

        assert W.transform == "r"
        mock_cls.assert_called_once_with(sample_y, sample_X, w=W)

        preds = model.predict()
        np.testing.assert_array_equal(preds, np.ones(20))

    def test_predict_before_fit_raises(self):
        mock_cls = MagicMock()
        model = PysalSpregModel(mock_cls)
        with pytest.raises(RuntimeError, match="not been fitted"):
            model.predict()


# ---------------------------------------------------------------------------
# MGWRModel
# ---------------------------------------------------------------------------


class TestMGWRModel:
    @patch("autospred.base.MGWRModel.fit")
    def test_predict_before_fit_raises(self, _mock_fit):
        mock_cls = MagicMock()
        model = MGWRModel(mock_cls)
        with pytest.raises(RuntimeError, match="not been fitted"):
            model.predict()

    def test_fit_predict_with_mocks(self, sample_X, sample_y, sample_coords):
        """Test MGWR wrapper with fully mocked MGWR internals."""
        mock_mgwr_cls = MagicMock()
        model = MGWRModel(mock_mgwr_cls)

        # Mock the Sel_BW and model().fit() chain
        mock_results = MagicMock()
        mock_results.predy = np.ones(20)
        mock_mgwr_cls.return_value.fit.return_value = mock_results

        with patch("mgwr.sel_bw.Sel_BW") as mock_sel_bw:
            mock_selector = MagicMock()
            mock_sel_bw.return_value = mock_selector

            model.fit(sample_X, sample_y, coords=sample_coords)

        preds = model.predict()
        np.testing.assert_array_equal(preds, np.ones(20))
