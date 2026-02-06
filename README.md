# Autospred

**Automatic Spatial Prediction and Model Benchmarking**

Autospred is a Python library designed for geospatial data scientists and researchers who need to quickly evaluate and compare multiple spatial regression models. Inspired by LazyPredict, it provides a unified interface to benchmark dozens of regression algorithms, including scikit-learn estimators, gradient boosting models, and spatial econometrics methods from PySAL and MGWR, in a single function call.

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

## Features

- **Comprehensive Model Coverage**: Automatically benchmarks 70+ regression models including:
  - All compatible scikit-learn regressors (Ridge, Lasso, Random Forest, etc.)
  - Gradient boosting frameworks (XGBoost, LightGBM)
  - Spatial econometrics models from PySAL's spreg (Spatial Lag, Spatial Error, etc.)
  - Multiscale Geographically Weighted Regression (MGWR)

- **Automated Preprocessing**: Intelligent handling of mixed-type data with automatic:
  - Missing value imputation (mean for numeric, constant for categorical)
  - Feature scaling and standardization
  - Categorical encoding (one-hot for low cardinality, ordinal for high cardinality)

- **Spatial Analysis Support**: Native support for spatial effects through:
  - Spatial weight matrices for spreg models
  - Geographic coordinates for MGWR
  - Proper handling of spatial autocorrelation

- **Comprehensive Evaluation Metrics**: Returns performance metrics including:
  - R² and Adjusted R²
  - Root Mean Squared Error (RMSE)
  - Model training time
  - Custom metric support

- **Clean, Type-Safe API**: Fully typed codebase with comprehensive docstrings for better IDE support and code quality

## Installation

### Requirements
- Python 3.9 or higher
- NumPy, pandas, scikit-learn
- XGBoost, LightGBM
- MGWR, PySAL (spreg, libpysal)

### From PyPI (when available)
```bash
pip install autospred
```

### From Source
```bash
git clone https://github.com/cybergis/autospred.git
cd autospred
pip install -e .
```

### Development Installation
```bash
git clone https://github.com/cybergis/autospred.git
cd autospred
pip install -e ".[dev]"
pytest tests/  # Run test suite
```

## Quick Start

### Basic Usage (Non-Spatial Models)

```python
import pandas as pd
from autospred import LazyRegressor

# Load your data
X = pd.DataFrame(...)  # Features
y = pd.Series(...)     # Target variable

# Benchmark all models
reg = LazyRegressor(verbose=0, ignore_warnings=True)
scores = reg.fit(X, y)

print(scores)
```

**Output:**
```
                              Adjusted R-Squared  R-Squared    RMSE  Time Taken
Model                                                                           
ExtraTreesRegressor                      0.8234     0.8456  12.34        0.45
GradientBoostingRegressor                0.8123     0.8312  13.21        0.89
RandomForestRegressor                    0.8034     0.8234  13.87        0.56
XGBRegressor                             0.7987     0.8198  14.02        0.23
...
```

### Spatial Regression with PySAL

```python
import pandas as pd
import geopandas as gpd
from libpysal.weights import Queen
from autospred import LazyRegressor

# Load spatial data
gdf = gpd.read_file("data.geojson")
X = gdf.drop(columns=["target", "geometry"])
y = gdf["target"]

# Create spatial weight matrix
W = Queen.from_dataframe(gdf)

# Benchmark spatial and non-spatial models
reg = LazyRegressor(verbose=1, ignore_warnings=True)
scores = reg.fit(X, y, W=W)

print(scores)
```

### Geographically Weighted Regression

```python
import pandas as pd
import geopandas as gpd
from autospred import LazyRegressor

# Load spatial data with coordinates
gdf = gpd.read_file("data.geojson")
X = gdf.drop(columns=["target", "geometry"])
y = gdf["target"]

# Extract coordinates from geometry
coords = gdf.geometry.apply(lambda geom: [geom.x, geom.y]).tolist()

# Benchmark including MGWR
reg = LazyRegressor()
scores = reg.fit(X, y, coords=coords)
```

### Custom Metrics and Model Selection

```python
from sklearn.metrics import mean_absolute_error
from autospred import LazyRegressor

# Define custom metric
def custom_mae(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)

# Run with custom metric and return predictions
reg = LazyRegressor(
    custom_metric=custom_mae,
    predictions=True,
    verbose=1
)
scores, predictions = reg.fit(X, y)

# Access fitted models
models = reg.provide_models()
best_model = models["ExtraTreesRegressor"]
```

### Benchmarking Specific Models

```python
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from autospred import LazyRegressor, SklearnModel

# Only benchmark selected models
regressors = [
    ("Ridge", SklearnModel(Ridge)),
    ("Lasso", SklearnModel(Lasso)),
    ("RandomForest", SklearnModel(RandomForestRegressor)),
]

reg = LazyRegressor(regressors=regressors)
scores = reg.fit(X, y)
```

## API Reference

### `LazyRegressor`

Main class for automated model benchmarking.

**Parameters:**
- `verbose` (int, default=0): Verbosity level. Set > 0 to print per-model scores.
- `ignore_warnings` (bool, default=True): Whether to suppress warnings and skip failing models.
- `custom_metric` (callable, optional): Custom evaluation function with signature `f(y_true, y_pred) -> float`.
- `predictions` (bool, default=False): Whether to return predictions DataFrame alongside scores.
- `random_state` (int, default=42): Random seed for reproducibility.
- `regressors` (list or "all", default="all"): Models to benchmark. Use "all" for full suite.

**Methods:**
- `fit(X, y, coords=None, W=None)`: Fit all models and return performance metrics.
  - `X`: Feature matrix (array-like or DataFrame)
  - `y`: Target variable (array-like)
  - `coords`: Spatial coordinates for MGWR (optional, shape: [n_samples, 2])
  - `W`: Spatial weight matrix for spreg models (optional, libpysal.weights.W)
  
- `provide_models()`: Returns dictionary of fitted model objects.

### Utility Functions

- `adjusted_r_squared(r2, n, p)`: Calculate adjusted R² statistic.
- `get_card_split(df, cols, n=11)`: Split categorical columns by cardinality.

## Model Coverage

### Scikit-learn Regressors
Linear Models, Tree-based Models, Ensemble Methods, Support Vector Machines, Nearest Neighbors, Gaussian Processes, and more.

### Gradient Boosting
- XGBoost (`XGBRegressor`)
- LightGBM (`LGBMRegressor`)

### Spatial Econometrics (PySAL spreg)
- Spatial Lag Models: `GM_Lag`, `ML_Lag`
- Spatial Error Models: `GM_Error`, `ML_Error`, `GMM_Error`
- Spatial Combo Models: `GM_Combo`, `GM_Endog_Error`
- Variants with heteroskedasticity corrections

### Spatial Regression
- `MGWR`: Multiscale Geographically Weighted Regression

## Testing

The package includes a comprehensive test suite with 34 tests covering all major functionality:

```bash
pytest tests/                    # Run all tests
pytest tests/ -v                 # Verbose output
pytest tests/ --cov=autospred    # With coverage report
```

## Citation

If you use Autospred in your research, please cite:

```bibtex
@software{autospred2024,
  title = {Autospred: Automatic Spatial Prediction and Model Benchmarking},
  author = {{CyberGIS Center}},
  year = {2024},
  url = {https://github.com/cybergis/autospred}
}
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Make your changes and add tests
4. Ensure all tests pass (`pytest tests/`)
5. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
6. Push to the branch (`git push origin feature/AmazingFeature`)
7. Open a Pull Request

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Inspired by [LazyPredict](https://github.com/shankarpandala/lazypredict)
- Built on top of [scikit-learn](https://scikit-learn.org/), [PySAL](https://pysal.org/), and [MGWR](https://mgwr.readthedocs.io/)
- Developed at the [CyberGIS Center](https://cybergis.illinois.edu/)

## Contact

- **Project**: [github.com/cybergis/autospred](https://github.com/cybergis/autospred)
- **Email**: help@cybergis.org
- **Issues**: [GitHub Issues](https://github.com/cybergis/autospred/issues)
