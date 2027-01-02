import time
from pathlib import Path

import joblib
import pandas
import numpy
from pandas import DataFrame, Series
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from laurien.config import Config
from laurien.core.laurien_models_core import BaseModel

# Time for which we will make target
PREDICTION_TIME = 10

# This features are what are inputs to random forest model
# Features are defined in _make_features function
FEATURES = ["ret_1", "ret_5", "ret_10", "ret_20", "ret_60", "volatility_ratio"]

# Sets path where model will be saved
MODEL_DIR = Path(__file__).parent / "models" / "rforest"

class ForexBasicRandomForest(BaseModel):

    def __init__(self, config: Config, name: str, n_estimators: int = 100, max_depth: int = 7, random_state: int = 1, n_jobs: int = -2, max_features: float = 0.3):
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

    def _prepare_input(self, input_df: DataFrame) -> DataFrame:
        input_df = input_df.sort_index()
        # Getting rid of duplicates and sqeezing values
        input_df = input_df[~input_df.index.duplicated(keep="first")]
        input_df = input_df[input_df.index.day_of_week != 5].copy()
        gap = input_df.index.to_series().diff() > pandas.Timedelta("1h")
        jump = input_df["close"].diff().where(gap, 0)
        input_df["price_adj"] = input_df["close"] - jump.cumsum()
        input_df["volatility"] = numpy.log(input_df["price_adj"]).diff().rolling(60).std()
        return input_df

    def _make_features(self, prepared_df: DataFrame) -> DataFrame:
        input_df = prepared_df.copy()
        input_df["volatility_ratio"] =  numpy.log(input_df["price_adj"]).diff().rolling(10).std() / input_df["volatility"]
        for i in [1, 5, 10, 20, 60]:
            input_df[f"ret_{i}"] = numpy.log(input_df["price_adj"]).diff(i) / (input_df["volatility"] * i**0.5)
        return input_df[FEATURES].dropna()

    def _make_targets(self, prepared_df: DataFrame) -> Series:
        target_df = ( numpy.log(prepared_df["price_adj"].shift(-PREDICTION_TIME)) - numpy.log(prepared_df["price_adj"]) ) / (prepared_df["volatility"] * PREDICTION_TIME **0.5)
        return target_df.dropna()

    def fit(self, train_input_df: DataFrame) -> None:
        start_time = time.time()

        # define features / x-axis  / HERE
        prepared_input = self._prepare_input(train_input_df)
        processed_x_input = self._make_features(prepared_input)
        processed_y_input = self._make_targets(prepared_input)

        # keep only rows that have both features and target
        common = processed_x_input.index.intersection(processed_y_input.index)
        processed_x_input = processed_x_input.loc[common]
        processed_y_input = processed_y_input.loc[common]

        self.model.fit(processed_x_input, processed_y_input)
        print(f"It took {time.time() - start_time:.1f} s to proccess data and fit RandomForest model.")
       
        # joblib.dump(self.model, MODEL_DIR / f"{self.name}_rf.joblib")


    def predict(self, test_input_df: DataFrame) -> None:
        prepared_input = self._prepare_input(test_input_df)
        processed_x_input = self._make_features(prepared_input)
        return Series(self.model.predict(processed_x_input), index=processed_x_input.index, name="pred")