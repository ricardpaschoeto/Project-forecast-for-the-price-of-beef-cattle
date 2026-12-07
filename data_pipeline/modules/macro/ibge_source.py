from __future__ import annotations

import datetime as dt
from typing import ClassVar

import pandas as pd
import requests
from utils.cache_utils import cache_file, read_cache, write_cache


class IbgeSidraParser:
    """Parse SIDRA JSON observations and expand them to daily values."""

    INDICATORS: ClassVar[dict[str, tuple[int, int, str]]] = {
        "ipca": (1737, 63, "month"),
        "pib_brasil": (5932, 6564, "quarter"),
        "pib_agro": (5932, 6564, "quarter"),
    }
    GDP_SECTORS: ClassVar[dict[str, int]] = {
        "pib_brasil": 90707,
        "pib_agro": 90687,
    }

    @classmethod
    def parse(
        cls,
        records: list[dict[str, str]],
        indicator: str,
        start: dt.date,
        end: dt.date,
    ) -> pd.DataFrame:
        if indicator not in cls.INDICATORS:
            supported = ", ".join(sorted(cls.INDICATORS))
            raise ValueError(
                f"Unsupported SIDRA indicator: {indicator}. Options: {supported}."
            )

        period_frequency = cls.INDICATORS[indicator][2]
        pandas_frequency = "M" if period_frequency == "month" else "Q-DEC"
        period_values: dict[pd.Period, float] = {}
        for row in records[1:]:
            period_code = str(row.get("D3C", ""))
            raw_value = row.get("V", "")
            if len(period_code) != 6 or not raw_value or raw_value in {".", "..", "..."}:
                continue
            if period_frequency == "month":
                period = pd.Period(
                    year=int(period_code[:4]),
                    month=int(period_code[4:]),
                    freq="M",
                )
            else:
                period = pd.Period(
                    year=int(period_code[:4]),
                    quarter=int(period_code[4:]),
                    freq="Q-DEC",
                )
            value = pd.to_numeric(raw_value, errors="coerce")
            if pd.notna(value):
                period_values[period] = float(value)

        index = pd.date_range(start=start, end=end, freq="D", name="date")
        period_index = pd.period_range(
            start=pd.Period(start, freq=pandas_frequency) - 1,
            end=pd.Period(end, freq=pandas_frequency),
            freq=pandas_frequency,
        )
        values = pd.Series(period_values, dtype=float).reindex(period_index).ffill()
        daily_periods = pd.Series(index.to_period(pandas_frequency), index=index)
        return pd.DataFrame({"value": daily_periods.map(values)}, index=index)

    @classmethod
    def request_url(
        cls,
        indicator: str,
        start: dt.date,
        end: dt.date,
    ) -> str:
        if indicator not in cls.INDICATORS:
            supported = ", ".join(sorted(cls.INDICATORS))
            raise ValueError(
                f"Unsupported SIDRA indicator: {indicator}. Options: {supported}."
            )
        table_id, variable_id, frequency = cls.INDICATORS[indicator]
        pandas_frequency = "M" if frequency == "month" else "Q-DEC"
        previous_period_start = (
            pd.Period(start, freq=pandas_frequency) - 1
        ).start_time.date()
        start_period = cls._period_code(previous_period_start, frequency)
        end_period = cls._period_code(end, frequency)
        url = (
            "https://apisidra.ibge.gov.br/values/"
            f"t/{table_id}/n1/1/v/{variable_id}/p/{start_period}-{end_period}"
        )
        if frequency == "quarter":
            url += f"/c11255/{cls.GDP_SECTORS[indicator]}"
        return url

    @staticmethod
    def _period_code(date: dt.date, frequency: str) -> str:
        if frequency == "month":
            return date.strftime("%Y%m")
        quarter = (date.month - 1) // 3 + 1
        return f"{date.year}{quarter:02d}"


class IbgeSource:
    """Fetch IPCA and quarterly GDP growth series from IBGE SIDRA."""

    REQUEST_HEADERS: ClassVar[dict[str, str]] = {"Accept": "application/json"}
    INDICATORS = IbgeSidraParser.INDICATORS

    def __init__(
        self,
        session: requests.Session | None = None,
        timeout: int = 30,
    ) -> None:
        self._session = session if session is not None else requests.Session()
        self._timeout = timeout

    def fetch_series(
        self,
        indicator: str,
        start: dt.date,
        end: dt.date,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        if indicator not in self.INDICATORS:
            supported = ", ".join(sorted(self.INDICATORS))
            raise ValueError(
                f"Unsupported IBGE indicator: {indicator}. Options: {supported}."
            )
        if start > end:
            raise ValueError("The start date must be on or before the end date.")

        cache_path = cache_file("ibge", indicator, start, end)
        if not force_refresh:
            cached = read_cache(cache_path)
            if cached is not None and not cached.empty:
                return cached

        response = self._session.get(
            IbgeSidraParser.request_url(indicator, start, end),
            headers=self.REQUEST_HEADERS,
            timeout=self._timeout,
        )
        response.raise_for_status()
        series = IbgeSidraParser.parse(response.json(), indicator, start, end)
        if not series.empty:
            write_cache(series, cache_path)
        return series
