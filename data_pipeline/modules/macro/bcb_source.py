from __future__ import annotations

import datetime as dt

import pandas as pd
import requests
from utils.cache_utils import cache_file, read_cache, write_cache


class BcbSource:
    """Fetch daily interest-rate and exchange-rate series from the BCB."""

    URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{series_id}/dados"
    SELIC_SERIES_ID = 432
    USD_BRL_SERIES_ID = 1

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
        """Fetch the daily Selic target rate."""
        return self._fetch_series(
            self.SELIC_SERIES_ID,
            "selic",
            start,
            end,
            force_refresh,
        )

    def fetch_usd_brl(
        self,
        start: dt.date,
        end: dt.date,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Fetch the daily USD/BRL exchange rate (USD selling rate)."""
        return self._fetch_series(
            self.USD_BRL_SERIES_ID,
            "dolar_brl",
            start,
            end,
            force_refresh,
            lookback_days=7,
        )

    def _fetch_series(
        self,
        series_id: int,
        cache_key: str,
        start: dt.date,
        end: dt.date,
        force_refresh: bool,
        lookback_days: int = 0,
    ) -> pd.DataFrame:
        if start > end:
            raise ValueError("The start date must be on or before the end date.")

        cache_path = cache_file("bcb", cache_key, start, end)
        if not force_refresh:
            cached = read_cache(cache_path)
            if cached is not None and not cached.empty:
                return cached

        records: list[dict[str, str]] = []
        chunk_start = start - dt.timedelta(days=lookback_days)
        while chunk_start <= end:
            chunk_end = min(end, chunk_start + dt.timedelta(days=365 * 9 - 1))
            response = self._session.get(
                self.URL.format(series_id=series_id),
                params={
                    "formato": "json",
                    "dataInicial": chunk_start.strftime("%d/%m/%Y"),
                    "dataFinal": chunk_end.strftime("%d/%m/%Y"),
                },
                timeout=self._timeout,
            )
            response.raise_for_status()
            records.extend(response.json())
            chunk_start = chunk_end + dt.timedelta(days=1)

        observations = BcbSeriesParser.parse(records)
        series = BcbSeriesParser.expand_daily(observations, start, end)
        if series["value"].notna().any():
            write_cache(series, cache_path)
        return series


class BcbSeriesParser:
    """Convert Banco Central SGS JSON records to the common date/value schema."""

    @staticmethod
    def parse(records: list[dict[str, str]]) -> pd.DataFrame:
        if not records:
            return pd.DataFrame(
                {"value": pd.Series(dtype=float)},
                index=pd.DatetimeIndex([], name="date"),
            )

        raw = pd.DataFrame(records)
        if not {"data", "valor"}.issubset(raw.columns):
            raise ValueError("The BCB response is missing date or value fields.")

        dates = pd.to_datetime(raw["data"], format="%d/%m/%Y", errors="coerce")
        values = pd.to_numeric(
            raw["valor"].astype(str).str.replace(",", ".", regex=False),
            errors="coerce",
        )
        result = pd.DataFrame(
            {"value": values.to_numpy()},
            index=pd.DatetimeIndex(dates),
        )
        result = result.loc[~result.index.isna()].dropna(subset=["value"])
        result.index.name = "date"
        return result.groupby(level=0).last().sort_index()

    @staticmethod
    def expand_daily(
        observations: pd.DataFrame,
        start: dt.date,
        end: dt.date,
    ) -> pd.DataFrame:
        index = pd.date_range(start=start, end=end, freq="D", name="date")
        timeline = observations.reindex(observations.index.union(index)).sort_index()
        return timeline.ffill().reindex(index)
