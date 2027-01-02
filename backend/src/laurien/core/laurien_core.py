from datetime import datetime
from pathlib import Path

import dukascopy_python.compat as duka
from dukascopy_python.compat import instruments

DUKASCOPY_INSTRUMENTS = {
    "EURUSD": instruments.INSTRUMENT_FX_MAJORS_EUR_USD,
    "GBPUSD": instruments.INSTRUMENT_FX_MAJORS_GBP_USD,
    "USDJPY": instruments.INSTRUMENT_FX_MAJORS_USD_JPY,
}

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "train"


class LaurienBase:
    def __init__(self): ...

    def download_dukascopy(
        self,
        date_start: datetime = datetime(2023, 1, 1),
        date_end: datetime = datetime(2024, 1, 1),
        forex_list: str | list[str] = "EURUSD",
        data_name: str = "train_data",
        data_location: Path = Path(DATA_DIR),
    ) -> list[Path]:

        return_paths = []

        if isinstance(forex_list, str):
            forex_list = [forex_list]

        unknown_forex = [p for p in forex_list if p not in DUKASCOPY_INSTRUMENTS]
        if unknown_forex:
            raise ValueError(
                f"Unknown forex input to download: {unknown_forex}. Choose from {list(DUKASCOPY_INSTRUMENTS)}"
            )

        data_location.mkdir(parents=True, exist_ok=True)

        for forex in forex_list:
            fetched_bid_data = duka.fetch(
                DUKASCOPY_INSTRUMENTS[forex],
                duka.INTERVAL_MIN_1,
                duka.OFFER_SIDE_BID,
                date_start,
                date_end,
            )

            file = data_location / f"{data_name}_{forex}.parquet"
            fetched_bid_data.to_parquet(file)
            print(f"Saved {file}: {len(fetched_bid_data)} rows")

            return_paths.append(file)

        return return_paths

    def load_data(self, data_location: Path) -> None: ...

    def forward(self) -> float: ...
