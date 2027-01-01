import time
from pathlib import Path

import joblib
from pandas import DataFrame
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from backend.src.laurien.config import Config
from backend.src.laurien.core.laurien_models_core import BaseModel

MODEL_DIR = Path(__file__).parent / "models" / "rforest"

class BaseRandomForest(BaseModel):

    def __init__(self, config: Config, name: str, n_estimators: int = 100, max_depth: int = 5, random_state: int = 1, n_jobs: int = -2, max_features: float = 0.3):
        super().__init__(config, name)
        if self.n_buckets is None:
            self.model = RandomForestRegressor(
                n_estimators = n_estimators, 
                max_depth = max_depth, 
                random_state = random_state, 
                n_jobs = n_jobs, 
                max_features = max_features,
            )
        else:
            self.model = RandomForestClassifier(
                n_estimators = n_estimators,
                max_depth = max_depth, 
                random_state = random_state,
                n_jobs = n_jobs,
                max_features = max_features
            )

    def fit(self, train_input_df: DataFrame) -> None:
        # feature creation
        start_time = time.time()
        model_input = train_input_df.DataFrame(index=train_input_df.index)
        
        self.model.fit()
        print(f"It took {time.time() - start_time:.1f} s to proccess data and fit RandomForest model.")
        joblib.dump(self.model, MODEL_DIR / f"{self.name}_rf.joblib")

        raise NotImplementedError("fit: TODO")


    def predict(self, x_axis):
        raise NotImplementedError("predict: TODO")

    