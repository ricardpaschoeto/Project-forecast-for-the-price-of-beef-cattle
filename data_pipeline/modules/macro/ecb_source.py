from __future__ import annotations

import datetime as dt
from io import BytesIO
from typing import ClassVar

import pandas as pd
import requests
from utils.cache_utils import cache_file, read_cache, write_cache


class EcbCsvParser:
    """Parse ECB Data Portal CSV observations."""

    @staticmethod
    def parse(content: bytes) -> pd.DataFrame:
        raw = pd.read_csv(BytesIO(content))
        required = {"TIME_PERIOD", "OBS_VALUE"}
        if not required.issubset(raw.columns):
            raise ValueError("The ECB CSV is missing its period or observation value.")

        dates = pd.to_datetime(raw["TIME_PERIOD"], errors="coerce")
        values = pd.to_numeric(raw["OBS_VALUE"], errors="coerce")
        result = pd.DataFrame(
            {"value": values.to_numpy()},
            index=pd.DatetimeIndex(dates),
        )
        result = result.loc[~result.index.isna()].dropna(subset=["value"])
        result.index.name = "date"
        return result.groupby(level=0).last().sort_index()


class EcbSource:
    """Fetch the ECB deposit facility rate from the official CSV data API."""

    URL = "https://data-api.ecb.europa.eu/service/data/FM/D.U2.EUR.4F.KR.DFR.LEV"
    SERIES_ID = "ECB_DEPOSIT_RATE"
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

        cache_path = cache_file("ecb", self.SERIES_ID, start, end)
        if not force_refresh:
            cached = read_cache(cache_path)
            if cached is not None and not cached.empty:
                return cached

        response = self._session.get(
            self.URL,
            params={
                "startPeriod": start.isoformat(),
                "endPeriod": end.isoformat(),
                "format": "csvdata",
            },
            headers=self.REQUEST_HEADERS,
            timeout=self._timeout,
        )
        response.raise_for_status()
        series = EcbCsvParser.parse(response.content)
        series = series.loc[
            (series.index.date >= start) & (series.index.date <= end)
        ]
        if not series.empty:
            write_cache(series, cache_path)
        return series
