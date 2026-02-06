"""Autospred — Automatic Spatial Prediction.

A Lazy Predict-style library for quickly benchmarking various spatial
regression models using scikit-learn, MGWR, and PySAL's spreg.
"""

__author__ = "CyberGIS Center"
__email__ = "help@cybergis.org"
__version__ = "0.3.0"

from autospred.base import BaseModel, MGWRModel, PysalSpregModel, SklearnModel
from autospred.supervised import LazyRegressor, Regression, adjusted_r_squared

__all__ = [
    "BaseModel",
    "LazyRegressor",
    "MGWRModel",
    "PysalSpregModel",
    "Regression",
    "SklearnModel",
    "adjusted_r_squared",
]
