"""Base model abstractions for autospred.

Provides adapter classes that wrap scikit-learn, PySAL spreg, and MGWR
models behind a unified fit/predict interface.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

logger = logging.getLogger(__name__)


class BaseModel(ABC):
    """Abstract base class for all model wrappers."""

    @abstractmethod
    def fit(self, X: ArrayLike, y: ArrayLike, **kwargs: Any) -> None:
        """Fit the model to the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix.
        y : array-like of shape (n_samples,)
            Target values.
        **kwargs
            Additional keyword arguments required by specific model types
            (e.g., spatial weight matrices, coordinates).
        """

    @abstractmethod
    def predict(self, X: ArrayLike | None = None) -> np.ndarray:
        """Generate predictions.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features), optional
            Feature matrix. Required for sklearn-style models; ignored by
            models that compute predictions during fitting.

        Returns
        -------
        np.ndarray
            Predicted values.
        """


class SklearnModel(BaseModel):
    """Wrapper for scikit-learn compatible regressors.

    Parameters
    ----------
    model_cls : type
        An *uninstantiated* scikit-learn estimator class (e.g.,
        ``sklearn.linear_model.Ridge``).
    """

    def __init__(self, model_cls: type) -> None:
        self.model_cls = model_cls
        self.model_: Any | None = None

    def fit(self, X: ArrayLike, y: ArrayLike, **kwargs: Any) -> None:
        self.model_ = self.model_cls()
        self.model_.fit(X, y)

    def predict(self, X: ArrayLike | None = None) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        if X is None:
            raise ValueError("SklearnModel.predict() requires feature matrix X.")
        return self.model_.predict(X)


class PysalSpregModel(BaseModel):
    """Wrapper for PySAL spreg spatial regression models.

    Parameters
    ----------
    model_cls : type
        A PySAL spreg model class (e.g., ``spreg.GM_Lag``).

    Notes
    -----
    Spreg models compute predictions during fitting; ``predict()`` returns
    the fitted values from the last call to ``fit()``.
    """

    def __init__(self, model_cls: type) -> None:
        self.model_cls = model_cls
        self._y_pred: np.ndarray | None = None

    def fit(self, X: ArrayLike, y: ArrayLike, *, W: Any, **kwargs: Any) -> None:
        """Fit a spatial regression model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix.
        y : array-like of shape (n_samples,)
            Target values.
        W : libpysal.weights.W
            Spatial weight matrix. Will be row-standardised before fitting.
        """
        W.transform = "r"
        reg = self.model_cls(y, X, w=W)
        self._y_pred = reg.predy

    def predict(self, X: ArrayLike | None = None) -> np.ndarray:
        if self._y_pred is None:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        return self._y_pred


class MGWRModel(BaseModel):
    """Wrapper for Multiscale Geographically Weighted Regression (MGWR).

    Parameters
    ----------
    model_cls : type
        The MGWR model class (``mgwr.gwr.MGWR``).

    Notes
    -----
    MGWR computes predictions during fitting; ``predict()`` returns the
    fitted values from the last call to ``fit()``.
    """

    def __init__(self, model_cls: type) -> None:
        self.model_cls = model_cls
        self._y_pred: np.ndarray | None = None

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        coords: ArrayLike,
        **kwargs: Any,
    ) -> None:
        """Fit the MGWR model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix.
        y : array-like of shape (n_samples,)
            Target values.
        coords : array-like of shape (n_samples, 2)
            Spatial coordinates (latitude, longitude) for each sample.
        """
        from mgwr.sel_bw import Sel_BW  # deferred import to keep module lightweight

        selector = Sel_BW(coords, y, X, multi=True)
        selector.search(multi_bw_min=[2])

        results = self.model_cls(
            coords=coords,
            X=X,
            y=y,
            selector=selector,
            fixed=False,
            kernel="bisquare",
            sigma2_v1=True,
        ).fit()
        self._y_pred = results.predy

    def predict(self, X: ArrayLike | None = None) -> np.ndarray:
        if self._y_pred is None:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        return self._y_pred
