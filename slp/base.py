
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

    def predict(self, X):
        return self.model.predict(X)

class PysalSpregModel(BaseModel):
    def __init__(self, model):
        self.model = model
        self.y_pred = None

    def fit(self, X, y, W, **kwargs):
        W.transform = 'r'
        reg = self.model(y, X, w = W)  # Spatial models use weight matrix W
        self.y_pred = reg.predy

    def predict(self):
        return self.y_pred

class MGWRModel(BaseModel):
    def __init__(self, model):
        self.model = model
        self.y_pred = None

    def fit(self, X, y, coords, **kwargs):

        selector = Sel_BW(coords, y, X, multi = True)
        selector.search(multi_bw_min = [2])
        # selector.search(search_range=[2,len(coords)])

        self.model(coords = coords, 
                   X = X, 
                   y = y,
                   selector = selector,
                   fixed = False, 
                   kernel = 'bisquare', 
                   sigma2_v1 = True
                   )  # MGWR needs coordinates
        
        results = self.model.fit()

        # Running summary() on results does give the error metrics
        # possible to get y_hat values? seems entirely inference.
        pass

    def predict(self):
        # return self.y_pred
        pass
