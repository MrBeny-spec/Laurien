import pandas

from datetime import datetime, timezone

from laurien.core.laurien_core import LaurienBase


laurien = LaurienBase()

files = laurien.download_dukascopy(datetime(2025, 1, 1, tzinfo=timezone.utc), datetime(2025, 2, 1, tzinfo=timezone.utc), ["EURUSD", "GBPUSD"],)



print(pandas.read_parquet(files[0]))