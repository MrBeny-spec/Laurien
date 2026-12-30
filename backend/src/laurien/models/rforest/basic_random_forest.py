from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from backend.src.laurien.core.laurien_models_core import BaseModel
from backend.src.laurien.config import Config

class BaseRandomForest(BaseModel):

    def __init__(self, config: Config, name: str):
        super().__init__(config, name)
        if self.n_buckets is None:
            self.model = RandomForestRegressor()
        else:
            self.model = RandomForestClassifier()

    def fit(self, x_axis, y_axis):
        raise NotImplementedError("fit: TODO")


    def predict(self, x_axis):
        raise NotImplementedError("fit: TODO")

    