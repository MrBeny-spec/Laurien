from datetime import datetime
from pathlib import Path

import pandas



from laurien.core.laurien_core import LaurienBase
from laurien.models.rforest.forex_basic_random_forest import ForexBasicRandomForest
from laurien.config import Config


config = Config()

laurien = LaurienBase()

#laurien.download_dukascopy( datetime(2023, 1, 1), datetime(2024, 1, 1), data_name="train_data", data_location = Path("data/train"))
#laurien.download_dukascopy( datetime(2022, 1, 1), datetime(2023, 1, 1), data_name="test_data", data_location = Path("data/test"))
model = ForexBasicRandomForest(config, "testing")
dt_train = pandas.read_parquet("data/train/train_data_EURUSD.parquet")
dt_test = pandas.read_parquet("data/test/test_data_EURUSD.parquet")
model.fit(dt_train)

print("train:", dt_train.index.min(), "to", dt_train.index.max(), len(dt_train))
print("test: ", dt_test.index.min(), "to", dt_test.index.max(), len(dt_test))