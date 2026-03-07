"""Tests for autospred package-level imports."""

from __future__ import annotations


def test_version():
    import autospred

    assert autospred.__version__ == "0.3.0"


def test_public_api():
    from autospred import (
        BaseModel,
        LazyRegressor,
        MGWRModel,
        PysalSpregModel,
        Regression,
        SklearnModel,
        adjusted_r_squared,
    )

    # Regression is an alias for LazyRegressor
    assert Regression is LazyRegressor
