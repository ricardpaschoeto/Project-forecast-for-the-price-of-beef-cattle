from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
from modules.macro.bcb_source import BcbSource
from modules.macro.ecb_source import EcbSource
from modules.macro.fred_source import FredSource
from modules.macro.ibge_source import IbgeSource
from modules.macro.lpr_source import LprSource


def _daily_values(
    series: pd.DataFrame,
    index: pd.DatetimeIndex,
    column: str = "value",
) -> pd.Series:
    if series.empty:
        return pd.Series(np.nan, index=index, dtype=float)
    if column not in series.columns:
        raise ValueError(f"Macro source is missing the '{column}' column.")

    values = pd.to_numeric(series[column], errors="coerce")
    values.index = pd.to_datetime(values.index)
    values = values.groupby(level=0).last().sort_index()
    timeline = values.reindex(values.index.union(index)).sort_index().ffill()
    return timeline.reindex(index)


def get_macro_data(start: dt.date, end: dt.date) -> pd.DataFrame:
    """Build daily macroeconomic series from public historical sources."""
    if start > end:
        raise ValueError("The start date must be on or before the end date.")

    index = pd.date_range(start=start, end=end, freq="D", name="date")
    macro = pd.DataFrame(index=index)

    bcb = BcbSource()
    macro["dolar_brl"] = _daily_values(
        bcb.fetch_usd_brl(start, end),
        index,
    )
    macro["selic"] = _daily_values(bcb.fetch_series(start, end), index)
    macro["Taxa_EUA"] = _daily_values(FredSource().fetch_series(start, end), index)
    macro["Taxa_EU"] = _daily_values(EcbSource().fetch_series(start, end), index)

    lpr = LprSource().fetch_series(start, end)
    macro["Taxa_china"] = _daily_values(lpr, index, "lpr_1y")
    macro["Taxa_china_5y"] = _daily_values(lpr, index, "lpr_5y")

    ibge = IbgeSource()
    for indicator in ("ipca", "pib_brasil", "pib_agro"):
        macro[indicator] = _daily_values(
            ibge.fetch_series(indicator, start, end),
            index,
        )

    return macro
