"""Historical CEPEA market data source.

The official CEPEA historical spreadsheets are used instead of a JSON API.
Prices are returned in the currency and units published by each indicator.
CEPEA data is licensed under CC BY-NC 4.0.
"""

from __future__ import annotations

import argparse
import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from typing import ClassVar

import pandas as pd
import requests
from python_calamine import load_workbook
from utils.cache_utils import cache_file, read_cache, write_cache


@dataclass(frozen=True)
class CepeaIndicator:
    """Metadata needed to retrieve one official CEPEA historical series."""

    url: str
    unit: str
    currency: str


class CepeaWorkbookParser:
    """Adapter from CEPEA Excel workbooks to the pipeline's standard schema."""

    @staticmethod
    def parse(content: bytes, currency: str = "BRL") -> pd.DataFrame:
        workbook = load_workbook(BytesIO(content))
        try:
            raw = pd.DataFrame(
                workbook.get_sheet_by_index(0).to_python(skip_empty_area=False)
            )
        finally:
            workbook.close()
        return CepeaWorkbookParser.parse_table(raw, currency=currency)

    @staticmethod
    def parse_table(raw: pd.DataFrame, currency: str = "BRL") -> pd.DataFrame:
        if currency not in {"BRL", "USD"}:
            raise ValueError(f"Unsupported CEPEA price currency: {currency}.")

        currency_token = "r$" if currency == "BRL" else "us$"
        header_row = None
        headers: list[str] = []

        for row_index, row in raw.iterrows():
            candidate = [
                str(value).strip() if pd.notna(value) else "" for value in row.tolist()
            ]
            has_price_header = any(
                token in value.casefold()
                for value in candidate
                for token in ("r$", "us$", "valor")
            )
            if any("data" in value.casefold() for value in candidate) and has_price_header:
                header_row = row_index
                headers = candidate
                break

        if header_row is None:
            raise ValueError("Could not find a date and price header in the CEPEA workbook.")

        date_column = next(
            (index for index, name in enumerate(headers) if "data" in name.casefold()),
            None,
        )
        price_column = next(
            (
                index
                for index, name in enumerate(headers)
                if currency_token in name.casefold()
            ),
            None,
        )
        if price_column is None and currency == "BRL":
            price_column = next(
                (
                    index
                    for index, name in enumerate(headers)
                    if "valor" in name.casefold() and "us$" not in name.casefold()
                ),
                None,
            )
        if date_column is None or price_column is None:
            raise ValueError(
                f"The CEPEA workbook does not contain date and {currency} price columns."
            )

        observations = raw.iloc[header_row + 1 :, [date_column, price_column]].copy()
        observations.columns = ["date", "value"]
        observations = observations.dropna(subset=["date", "value"])

        date_values = observations["date"]
        numeric_dates = pd.to_numeric(date_values, errors="coerce")
        excel_dates = numeric_dates.between(20000, 80000)
        parsed_dates = pd.to_datetime(date_values, errors="coerce", dayfirst=True)
        if excel_dates.any():
            parsed_dates.loc[excel_dates] = pd.to_datetime(
                numeric_dates.loc[excel_dates],
                unit="D",
                origin="1899-12-30",
                errors="coerce",
            )
        observations.index = pd.DatetimeIndex(parsed_dates, name="date")
        observations = observations.loc[~observations.index.isna()]

        values = observations["value"]
        if not pd.api.types.is_numeric_dtype(values):
            text_values = values.astype(str).str.strip()
            has_comma_decimal = text_values.str.contains(",", regex=False)
            text_values.loc[has_comma_decimal] = (
                text_values.loc[has_comma_decimal]
                .str.replace(".", "", regex=False)
                .str.replace(",", ".", regex=False)
            )
            values = text_values
        observations["value"] = pd.to_numeric(values, errors="coerce")

        result = observations[["value"]].dropna().sort_index()
        if result.empty:
            raise ValueError("The CEPEA workbook contains no valid price observations.")
        return result


class CepeaHistoricalDataSource:
    """Retrieves and caches CEPEA historical series for market consumers."""

    REQUEST_HEADERS: ClassVar[dict[str, str]] = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 "
            "Safari/537.36"
        ),
        "Referer": "https://www.cepea.org.br/br/indicador/",
    }

    INDICATORS: ClassVar[dict[str, CepeaIndicator]] = {
        "boi_negociado": CepeaIndicator(
            url="https://www.cepea.org.br/br/indicador/series/boi-gordo.aspx?id=2",
            unit="R$/arroba",
            currency="BRL",
        ),
        "boi_dolar": CepeaIndicator(
            url="https://www.cepea.org.br/br/indicador/series/boi-gordo.aspx?id=2",
            unit="US$/arroba",
            currency="USD",
        ),
        "soja_real": CepeaIndicator(
            url="https://www.cepea.org.br/br/indicador/series/soja.aspx?id=92",
            unit="R$/saca de 60 kg",
            currency="BRL",
        ),
        "milho_real": CepeaIndicator(
            url="https://www.cepea.org.br/br/indicador/series/milho.aspx?id=77",
            unit="R$/saca de 60 kg",
            currency="BRL",
        ),
        "boi_gordo": CepeaIndicator(
            url="https://www.cepea.org.br/br/indicador/series/boi-gordo.aspx?id=2",
            unit="R$/arroba",
            currency="BRL",
        ),
        "milho": CepeaIndicator(
            url="https://www.cepea.org.br/br/indicador/series/milho.aspx?id=77",
            unit="R$/saca de 60 kg",
            currency="BRL",
        ),
        "soja": CepeaIndicator(
            url="https://www.cepea.org.br/br/indicador/series/soja.aspx?id=92",
            unit="R$/saca de 60 kg",
            currency="BRL",
        ),
    }

    def __init__(
        self,
        session: requests.Session | None = None,
        timeout: int = 60,
    ) -> None:
        self._session = session if session is not None else requests.Session()
        self._timeout = timeout
        self._parser = CepeaWorkbookParser()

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
                f"Unsupported CEPEA indicator: {indicator}. Options: {supported}."
            )
        if start > end:
            raise ValueError("The start date must be on or before the end date.")

        cache_path = cache_file("cepea", indicator, start, end)
        if not force_refresh:
            cached = read_cache(cache_path)
            if cached is not None and not cached.empty:
                return cached

        metadata = self.INDICATORS[indicator]
        response = self._session.get(
            metadata.url,
            headers=self.REQUEST_HEADERS,
            timeout=self._timeout,
        )
        response.raise_for_status()

        series = self._parser.parse(response.content, currency=metadata.currency)
        series = series.loc[(series.index.date >= start) & (series.index.date <= end)]
        if not series.empty:
            write_cache(series, cache_path)
        return series


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Fetch public CEPEA historical price series."
    )
    parser.add_argument(
        "--indicator",
        "--indicador",
        dest="indicator",
        choices=sorted(CepeaHistoricalDataSource.INDICATORS),
        nargs="+",
        default=["boi_negociado", "boi_dolar", "soja_real", "milho_real"],
        help="Indicators to fetch (default: all).",
    )
    parser.add_argument(
        "--start",
        "--inicio",
        dest="start",
        type=dt.date.fromisoformat,
        default=dt.date.today() - dt.timedelta(days=30),
        help="Start date in YYYY-MM-DD format (default: last 30 days).",
    )
    parser.add_argument(
        "--end",
        "--fim",
        dest="end",
        type=dt.date.fromisoformat,
        default=dt.date.today(),
        help="End date in YYYY-MM-DD format (default: today).",
    )
    args = parser.parse_args(argv)

    source = CepeaHistoricalDataSource()
    for indicator in args.indicator:
        result = source.fetch_series(indicator, args.start, args.end)
        unit = source.INDICATORS[indicator].unit
        print(f"\n{indicator} ({unit})")
        print(result.to_string())


if __name__ == "__main__":
    main()
