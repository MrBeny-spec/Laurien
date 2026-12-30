# this abstract import makes check taht every model needs to have def functions with decorator
from abc import ABC, abstractmethod

from backend.src.laurien.config import Config

class BaseModel(ABC):
    def __init__(self, config: Config, name: str):
        self.name = name
        self.n_buckets = config.n_buckets

    @abstractmethod
    def fit(self, x_axis, y_axis):
        raise NotImplementedError(f"{self.name} has no fit method")
    
    @abstractmethod
    def predict(self, x_axis):
        raise NotImplementedError(f"{self.name} has no predict method")
