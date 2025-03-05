"""
Supervised Models
"""
# Author: Shankar Rao Pandala <shankar.pandala@live.com>

from autospred.base import SklearnModel, PysalSpregModel, MGWRModel
import datetime
from mgwr.gwr import MGWR
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.utils import all_estimators
from sklearn.base import RegressorMixin
from sklearn.base import ClassifierMixin
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    f1_score,
    r2_score,
    mean_squared_error,
)
from spreg import (
    GM_Lag,
    ML_Lag,
    ML_Error,
    GMM_Error,
    GM_Error,
    GM_Error_Het,
    GM_Error_Hom,
    GM_Combo,
    GM_Combo_Het,
    GM_Combo_Hom,
    GM_Endog_Error,
    GM_Endog_Error_Het,
    GM_Endog_Error_Hom,
    NSLX
)
from tqdm import tqdm
import time
import warnings
import xgboost

# import catboost
import lightgbm

warnings.filterwarnings("ignore")
pd.set_option("display.precision", 2)
pd.set_option("display.float_format", lambda x: "%.2f" % x)

removed_regressors = [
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
    "VotingRegressor"
]

SKLEARN_EST = [
    (est[0], SklearnModel(est[1]))
    for est in all_estimators()
    if (issubclass(est[1], RegressorMixin) and (est[0] not in removed_regressors))
]

SPREG_MODELS = [
    ("spreg.GM_Lag", PysalSpregModel(GM_Lag)),
    ("spreg.ML_Lag", PysalSpregModel(ML_Lag)),
    ("spreg.ML_Error", PysalSpregModel(ML_Error)),
    ("spreg.GMM_Error", PysalSpregModel(GMM_Error)),
    ("spreg.GM_Error", PysalSpregModel(GM_Error)),
    ("spreg.GM_Error_Het", PysalSpregModel(GM_Error_Het)),
    ("spreg.GM_Error_Hom", PysalSpregModel(GM_Error_Hom)),
    ("spreg.GM_Combo", PysalSpregModel(GM_Combo)),
    ("spreg.GM_Combo_Het", PysalSpregModel(GM_Combo_Het)),
    ("spreg.GM_Combo_Hom", PysalSpregModel(GM_Combo_Hom)),
    ("spreg.GM_Endog_Error", PysalSpregModel(GM_Endog_Error)),
    ("spreg.GM_Endog_Error_Het", PysalSpregModel(GM_Endog_Error_Het)),
    ("spreg.GM_Endog_Error_Hom", PysalSpregModel(GM_Endog_Error_Hom)),
    ("spreg.NSLX", PysalSpregModel(NSLX)),
]

# Define the model registry
MODEL_REGISTRY = [
    *SKLEARN_EST,
    *SPREG_MODELS,
    ("XGBRegressor", SklearnModel(xgboost.XGBRegressor)),
    ("LGBMRegressor", SklearnModel(lightgbm.LGBMRegressor)),
    ("mgwr.MGWR", MGWRModel(MGWR))
]

numeric_transformer = Pipeline(
    steps=[("imputer", SimpleImputer(strategy="mean")), ("scaler", StandardScaler())]
)

categorical_transformer_low = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoding", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
)

categorical_transformer_high = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        # 'OrdianlEncoder' Raise a ValueError when encounters an unknown value. Check https://github.com/scikit-learn/scikit-learn/pull/13423
        ("encoding", OrdinalEncoder()),
    ]
)


def get_card_split(df: pd.DataFrame, cols: list, n: int = 11):
    """
    Splits categorical columns into 2 lists based on cardinality (i.e # of unique values)
    Parameters
    ----------
    df : Pandas DataFrame
        DataFrame from which the cardinality of the columns is calculated.
    cols : list-like
        Categorical columns to list
    n : int, optional (default=11)
        The value of 'n' will be used to split columns.
    Returns
    -------
    card_low : list-like
        Columns with cardinality < n
    card_high : list-like
        Columns with cardinality >= n
    """
    cond = df[cols].nunique() > n
    card_high = cols[cond]
    card_low = cols[~cond]
    return card_low, card_high


def adjusted_rsquared(r2: float, n: int, p: int) -> float:
    """
    Calculates the adjusted R2 of the model.
    Parameters
    ----------
        r2 : float
            unadjusted R2 value
        n : int
            sample size
        p : int
            number of explanatory variables
    Returns
    -------
        float
            adjusted R2
    """
    return 1 - (1 - r2) * ((n - 1) / (n - p - 1))


class LazyRegressor:
    """
    This module helps in fitting regression models that are available in Scikit-learn
    Parameters
    ----------
    verbose : int, optional (default=0)
        For the liblinear and lbfgs solvers set verbose to any positive
        number for verbosity.
    ignore_warnings : bool, optional (default=True)
        When set to True, the warning related to algorigms that are not able to run are ignored.
    custom_metric : function, optional (default=None)
        When function is provided, models are evaluated based on the custom evaluation metric provided.
    prediction : bool, optional (default=False)
        When set to True, the predictions of all the models models are returned as dataframe.
    regressors : list, optional (default="all")
        When function is provided, trains the chosen regressor(s).

    Examples
    --------
    >>> from lazypredict.Supervised import LazyRegressor
    >>> from sklearn import datasets
    >>> from sklearn.utils import shuffle
    >>> import numpy as np

    >>> diabetes  = datasets.load_diabetes()
    >>> X, y = shuffle(diabetes.data, diabetes.target, random_state=13)
    >>> X = X.astype(np.float32)

    >>> offset = int(X.shape[0] * 0.9)
    >>> X_train, y_train = X[:offset], y[:offset]
    >>> X_test, y_test = X[offset:], y[offset:]

    >>> reg = LazyRegressor(verbose=0, ignore_warnings=False, custom_metric=None)
    >>> models, predictions = reg.fit(X_train, X_test, y_train, y_test)
    >>> model_dictionary = reg.provide_models(X_train, X_test, y_train, y_test)
    >>> models
    | Model                         |   Adjusted R-Squared |   R-Squared |     RMSE |   Time Taken |
    |:------------------------------|---------------------:|------------:|---------:|-------------:|
    | ExtraTreesRegressor           |           0.378921   |  0.520076   |  54.2202 |   0.121466   |
    | OrthogonalMatchingPursuitCV   |           0.374947   |  0.517004   |  54.3934 |   0.0111742  |
    | Lasso                         |           0.373483   |  0.515873   |  54.457  |   0.00620174 |
    | LassoLars                     |           0.373474   |  0.515866   |  54.4575 |   0.0087235  |
    | LarsCV                        |           0.3715     |  0.514341   |  54.5432 |   0.0160234  |
    | LassoCV                       |           0.370413   |  0.513501   |  54.5903 |   0.0624897  |
    | PassiveAggressiveRegressor    |           0.366958   |  0.510831   |  54.7399 |   0.00689793 |
    | LassoLarsIC                   |           0.364984   |  0.509306   |  54.8252 |   0.0108321  |
    | SGDRegressor                  |           0.364307   |  0.508783   |  54.8544 |   0.0055306  |
    | RidgeCV                       |           0.363002   |  0.507774   |  54.9107 |   0.00728202 |
    | Ridge                         |           0.363002   |  0.507774   |  54.9107 |   0.00556874 |
    | BayesianRidge                 |           0.362296   |  0.507229   |  54.9411 |   0.0122972  |
    | LassoLarsCV                   |           0.361749   |  0.506806   |  54.9646 |   0.0175984  |
    | TransformedTargetRegressor    |           0.361749   |  0.506806   |  54.9646 |   0.00604773 |
    | LinearRegression              |           0.361749   |  0.506806   |  54.9646 |   0.00677514 |
    | Lars                          |           0.358828   |  0.504549   |  55.0903 |   0.00935149 |
    | ElasticNetCV                  |           0.356159   |  0.502486   |  55.2048 |   0.0478678  |
    | HuberRegressor                |           0.355251   |  0.501785   |  55.2437 |   0.0129263  |
    | RandomForestRegressor         |           0.349621   |  0.497434   |  55.4844 |   0.2331     |
    | AdaBoostRegressor             |           0.340416   |  0.490322   |  55.8757 |   0.0512381  |
    | LGBMRegressor                 |           0.339239   |  0.489412   |  55.9255 |   0.0396187  |
    | HistGradientBoostingRegressor |           0.335632   |  0.486625   |  56.0779 |   0.0897055  |
    | PoissonRegressor              |           0.323033   |  0.476889   |  56.6072 |   0.00953603 |
    | ElasticNet                    |           0.301755   |  0.460447   |  57.4899 |   0.00604224 |
    | KNeighborsRegressor           |           0.299855   |  0.458979   |  57.5681 |   0.00757337 |
    | OrthogonalMatchingPursuit     |           0.292421   |  0.453235   |  57.8729 |   0.00709486 |
    | BaggingRegressor              |           0.291213   |  0.452301   |  57.9223 |   0.0302746  |
    | GradientBoostingRegressor     |           0.247009   |  0.418143   |  59.7011 |   0.136803   |
    | TweedieRegressor              |           0.244215   |  0.415984   |  59.8118 |   0.00633955 |
    | XGBRegressor                  |           0.224263   |  0.400567   |  60.5961 |   0.339694   |
    | GammaRegressor                |           0.223895   |  0.400283   |  60.6105 |   0.0235181  |
    | RANSACRegressor               |           0.203535   |  0.38455    |  61.4004 |   0.0653253  |
    | LinearSVR                     |           0.116707   |  0.317455   |  64.6607 |   0.0077076  |
    | ExtraTreeRegressor            |           0.00201902 |  0.228833   |  68.7304 |   0.00626636 |
    | NuSVR                         |          -0.0667043  |  0.175728   |  71.0575 |   0.0143399  |
    | SVR                           |          -0.0964128  |  0.152772   |  72.0402 |   0.0114729  |
    | DummyRegressor                |          -0.297553   | -0.00265478 |  78.3701 |   0.00592971 |
    | DecisionTreeRegressor         |          -0.470263   | -0.136112   |  83.4229 |   0.00749898 |
    | GaussianProcessRegressor      |          -0.769174   | -0.367089   |  91.5109 |   0.0770502  |
    | MLPRegressor                  |          -1.86772    | -1.21597    | 116.508  |   0.235267   |
    | KernelRidge                   |          -5.03822    | -3.6659     | 169.061  |   0.0243919  |
    """

    def __init__(
        self,
        verbose=0,
        ignore_warnings=True,
        custom_metric=None,
        predictions=False,
        random_state=42,
        regressors="all",
    ):
        self.verbose = verbose
        self.ignore_warnings = ignore_warnings
        self.custom_metric = custom_metric
        self.predictions = predictions
        self.models = {}
        self.random_state = random_state
        self.regressors = regressors

    def fit(self, X, y, coords, W):
        """Fit regression algorithms to X and y, incorporating spatial effects
        using coordinates and a spatial weight matrix.

        Parameters
        ----------
        X : array-like
            Feature matrix, where rows represent the number of samples and columns represent the number of features.
        y : array-like
            Target variable, where rows represent the number of samples.
        coords : tuple or array-like
            Spatial coordinates (latitude, longitude) associated with each sample.
        W : array-like
            Spatial weight matrix representing the spatial relationships between observations.

        Returns
        -------
        scores : pandas.DataFrame
            Metrics of all the models evaluated, returned as a DataFrame.
        predictions : pandas.DataFrame
            Predictions from all the models, returned as a DataFrame.
        """
        R2 = []
        ADJR2 = []
        RMSE = []
        # WIN = []
        names = []
        TIME = []
        predictions = {}

        if self.custom_metric:
            CUSTOM_METRIC = []

        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X)

        numeric_features = X.select_dtypes(include=[np.number]).columns
        categorical_features = X.select_dtypes(include=["object"]).columns

        categorical_low, categorical_high = get_card_split(
            X, categorical_features
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("numeric", numeric_transformer, numeric_features),
                ("categorical_low", categorical_transformer_low, categorical_low),
                ("categorical_high", categorical_transformer_high, categorical_high),
            ]
        )

        # Fit the transformers and transfom the data and concatenate
        X = preprocessor.fit_transform(X)

        if self.regressors == "all":
            self.regressors = MODEL_REGISTRY
        else:
            try:
                temp_list = []
                for regressor in self.regressors:
                    full_name = (regressor.__name__, regressor)
                    temp_list.append(full_name)
                self.regressors = temp_list
            except Exception as exception:
                print(exception)
                print("Invalid Regressor(s)")

        for name, model in tqdm(self.regressors):
            start = time.time()
            try:
                # Handle different fit requirements dynamically
                if isinstance(model, MGWRModel):
                    model.fit(X, y, coords=coords)
                    # MGWR, according to the package, doesn't take a parameter for prediction
                    y_pred = model.predict()
                elif isinstance(model, PysalSpregModel):
                    model.fit(X, y, W=W)
                    y_pred = model.predict()
                else:
                    model.fit(X, y)
                    y_pred = model.predict(X)

                self.models[name] = model

                r_squared = r2_score(y, y_pred)
                adj_rsquared = adjusted_rsquared(
                    r_squared, X.shape[0], X.shape[1]
                )
                rmse = np.sqrt(mean_squared_error(y, y_pred))

                names.append(name)
                R2.append(r_squared)
                ADJR2.append(adj_rsquared)
                RMSE.append(rmse)
                TIME.append(time.time() - start)

                if self.custom_metric:
                    custom_metric = self.custom_metric(y, y_pred)
                    CUSTOM_METRIC.append(custom_metric)

                if self.verbose > 0:
                    scores_verbose = {
                        "Model": name,
                        "R-Squared": r_squared,
                        "Adjusted R-Squared": adj_rsquared,
                        "RMSE": rmse,
                        "Time taken": time.time() - start,
                    }

                    if self.custom_metric:
                        scores_verbose[self.custom_metric.__name__] = custom_metric

                    print(scores_verbose)
                if self.predictions:
                    # Flatten array because when combining at the Pandas DataFrame stage
                    # requires 1-dimensional array as pre-input
                    predictions[name] = y_pred.flatten()
            except Exception as exception:
                if self.ignore_warnings is False:
                    print(name + " model failed to execute")
                    print(exception)

        scores = {
            "Model": names,
            "Adjusted R-Squared": ADJR2,
            "R-Squared": R2,
            "RMSE": RMSE,
            "Time Taken": TIME,
        }

        if self.custom_metric:
            scores[self.custom_metric.__name__] = CUSTOM_METRIC

        scores = pd.DataFrame(scores)
        scores = scores.sort_values(by="Adjusted R-Squared", ascending=False).set_index(
            "Model"
        )

        if self.predictions:
            predictions_df = pd.DataFrame.from_dict(predictions)
        return scores, predictions_df if self.predictions is True else scores

    def provide_models(self, X_train, X_test, y_train, y_test):
        """
        This function returns all the model objects trained in fit function.
        If fit is not called already, then we call fit and then return the models.
        Parameters
        ----------
        X_train : array-like,
            Training vectors, where rows is the number of samples
            and columns is the number of features.
        X_test : array-like,
            Testing vectors, where rows is the number of samples
            and columns is the number of features.
        y_train : array-like,
            Training vectors, where rows is the number of samples
            and columns is the number of features.
        y_test : array-like,
            Testing vectors, where rows is the number of samples
            and columns is the number of features.
        Returns
        -------
        models: dict-object,
            Returns a dictionary with each model pipeline as value
            with key as name of models.
        """
        if len(self.models.keys()) == 0:
            self.fit(X_train, X_test, y_train, y_test)

        return self.models


Regression = LazyRegressor
# Classification = LazyClassifier
