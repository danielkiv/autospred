
from abc import ABC, abstractmethod
from mgwr.sel_bw import Sel_BW


class BaseModel(ABC):
    @abstractmethod
    def fit(self, X, y, **kwargs):
        """Fit the model with given data"""
        pass

    @abstractmethod
    def predict(self, X):
        """Make predictions"""
        pass


class SklearnModel(BaseModel):
    def __init__(self, model):
        self.model = model()

    def fit(self, X, y, **kwargs):
        self.model.fit(X, y)  # sklearn models only use X, y

        return

    def predict(self, X):
        return self.model.predict(X)


class PysalSpregModel(BaseModel):
    def __init__(self, model):
        self.model = model
        self.y_pred = None

    def fit(self, X, y, W, **kwargs):
        W.transform = 'r'
        reg = self.model(y, X, w=W)  # Spatial models use weight matrix W
        self.y_pred = reg.predy

        return

    def predict(self):
        return self.y_pred


class MGWRModel(BaseModel):
    def __init__(self, model):
        self.model = model
        self.y_pred = None

    def fit(self, X, y, coords, **kwargs):

        selector = Sel_BW(coords, y, X, multi=True)
        selector.search(multi_bw_min=[2])
        # selector.search(search_range=[2,len(coords)])

        results = self.model(coords=coords,
                             X=X,
                             y=y,
                             selector=selector,
                             fixed=False,
                             kernel='bisquare',
                             sigma2_v1=True
                             ).fit()  # MGWR needs coordinates
        self.y_pred = results.predy

        # Running summary() on results does give the error metrics
        # possible to get y_hat values? seems entirely inference.

        return

    def predict(self):
        return self.y_pred
