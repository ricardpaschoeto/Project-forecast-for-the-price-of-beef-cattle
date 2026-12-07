import datetime as dt

import numpy as np
import pandas as pd
from modules.market.cepea_source import CepeaHistoricalDataSource
from utils.date_utils import ensure_date_range_df


def to_daily_ffill(df, start, end):
    index = pd.date_range(start=start, end=end, freq="D")
    if df is None or df.empty:
        return pd.DataFrame(index=index)
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    return df.reindex(index).ffill()


def get_market_data(
    start: dt.date,
    end: dt.date,
    force_refresh: bool = False,
) -> pd.DataFrame:
    index = pd.date_range(start=start, end=end, freq="D")
    market = pd.DataFrame(index=index)

    cepea = CepeaHistoricalDataSource()
    soja = cepea.fetch_series("soja_real", start, end, force_refresh)
    boi = cepea.fetch_series("boi_negociado", start, end, force_refresh)
    boi_dolar = cepea.fetch_series("boi_dolar", start, end, force_refresh)
    milho = cepea.fetch_series("milho_real", start, end, force_refresh)

    market["soja_real"] = to_daily_ffill(soja, start, end).get("value", np.nan)
    market["boi_negociado"] = to_daily_ffill(boi, start, end).get("value", np.nan)
    market["boi_real"] = market["boi_negociado"]
    market["boi_dolar"] = to_daily_ffill(boi_dolar, start, end).get("value", np.nan)
    market["milho_real"] = to_daily_ffill(milho, start, end).get("value", np.nan)

    return ensure_date_range_df(market, start, end)
