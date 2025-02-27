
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

    def fit(self, X, y, W, **kwargs):
        self.model.fit(X, y, W)  # Spatial models use weight matrix W

    def predict(self, X):
        return self.model.predict(X)

class MGWRModel(BaseModel):
    def __init__(self, model):
        self.model = model

    def fit(self, X, y, coords, **kwargs):
        self.model.fit(X, y, coords)  # MGWR needs coordinates

    def predict(self, X):
        return self.model.predict(X)
