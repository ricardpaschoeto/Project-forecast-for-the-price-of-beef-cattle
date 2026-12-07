from __future__ import annotations

import datetime as dt
from io import BytesIO
from typing import ClassVar

import pandas as pd
import requests
from utils.cache_utils import cache_file, read_cache, write_cache


class FredCsvParser:
    """Parse FRED graph CSV downloads into date-indexed observations."""

    @staticmethod
    def parse(content: bytes) -> pd.DataFrame:
        raw = pd.read_csv(BytesIO(content))
        columns = {str(column).casefold(): column for column in raw.columns}
        date_column = columns.get("observation_date", columns.get("date"))
        value_column = columns.get("fedfunds")
        if date_column is None or value_column is None:
            raise ValueError("The FRED CSV is missing its date or FEDFUNDS column.")

        dates = pd.to_datetime(raw[date_column], errors="coerce")
        values = pd.to_numeric(raw[value_column], errors="coerce")
        result = pd.DataFrame(
            {"value": values.to_numpy()},
            index=pd.DatetimeIndex(dates),
        )
        result = result.loc[~result.index.isna()].dropna(subset=["value"])
        result.index.name = "date"
        return result.groupby(level=0).last().sort_index()


class FredSource:
    """Fetch the US effective federal funds rate from FRED."""

    URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
    SERIES_ID = "FEDFUNDS"
    REQUEST_HEADERS: ClassVar[dict[str, str]] = {"Accept": "text/csv"}

    def __init__(
        self,
        session: requests.Session | None = None,
        timeout: int = 30,
    ) -> None:
        self._session = session if session is not None else requests.Session()
        self._timeout = timeout

    def fetch_series(
        self,
        start: dt.date,
        end: dt.date,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        if start > end:
            raise ValueError("The start date must be on or before the end date.")

        cache_path = cache_file("fred", self.SERIES_ID, start, end)
        if not force_refresh:
            cached = read_cache(cache_path)
            if cached is not None and not cached.empty:
                return cached

        response = self._session.get(
            self.URL,
            params={
                "id": self.SERIES_ID,
                "cosd": start.replace(day=1).isoformat(),
                "coed": end.isoformat(),
            },
            headers=self.REQUEST_HEADERS,
            timeout=self._timeout,
        )
        response.raise_for_status()
        observations = FredCsvParser.parse(response.content)
        index = pd.date_range(start=start, end=end, freq="D", name="date")
        monthly = observations.copy()
        monthly.index = monthly.index.to_period("M")
        monthly = monthly.groupby(level=0).last()
        monthly_index = pd.period_range(
            start=pd.Period(start, freq="M") - 1,
            end=pd.Period(end, freq="M"),
            freq="M",
        )
        monthly = monthly.reindex(monthly_index).ffill()
        periods = pd.Series(index.to_period("M"), index=index)
        series = pd.DataFrame({"value": periods.map(monthly["value"])}, index=index)
        if series["value"].notna().any():
            write_cache(series, cache_path)
        return series
