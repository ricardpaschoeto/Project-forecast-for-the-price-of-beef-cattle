import datetime as dt
from unittest.mock import Mock

import pandas as pd
import pytest
import requests

from data_pipeline.modules.future_market import nasdaq_source
from data_pipeline.modules.future_market.future_market_builder import (
    FutureMarketBuilder,
)


class FakeResponse:
    def __init__(self, content, status_code=200):
        self.content = content
        self.status_code = status_code
        self.ok = status_code < 400


class FakeSession:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response


@pytest.mark.parametrize(
    ("indicator", "dataset"),
    [
        ("boi_futuro", "CME_LC1"),
        ("soja_futuro", "CME_S1"),
        ("milho_futuro", "CME_C1"),
    ],
)
def test_fetches_cme_settlements_from_nasdaq_data_link(
    indicator,
    dataset,
    monkeypatch,
):
    content = (
        b"Date,Open,High,Low,Last,Change,Settle,Volume,Previous Day Open Interest\n"
        b"2026-12-03,100,102,99,101,1,100.5,10,20\n"
        b"2026-12-04,101,103,100,102,1,101.5,12,22\n"
    )
    session = FakeSession(FakeResponse(content))
    monkeypatch.setattr(nasdaq_source, "read_cache", Mock(return_value=None))
    write_cache = Mock()
    monkeypatch.setattr(nasdaq_source, "write_cache", write_cache)
    source = nasdaq_source.NasdaqDataLinkSource(
        session=session,
        api_key="test-key",
    )

    result = source.fetch_series(
        indicator,
        dt.date(2026, 12, 4),
        dt.date(2026, 12, 5),
        force_refresh=True,
    )

    assert session.calls[0][0] == source.URL.format(dataset=dataset)
    assert session.calls[0][1]["params"] == {
        "start_date": "2026-11-27",
        "end_date": "2026-12-05",
        "order": "asc",
        "api_key": "test-key",
    }
    assert result["value"].tolist() == [101.5, 101.5]
    assert write_cache.call_count == 1


def test_fills_non_trading_day_from_previous_settlement(monkeypatch):
    content = (
        b"Date,Settle\n"
        b"2026-12-04,101.5\n"
    )
    session = FakeSession(FakeResponse(content))
    monkeypatch.setattr(nasdaq_source, "read_cache", Mock(return_value=None))
    monkeypatch.setattr(nasdaq_source, "write_cache", Mock())

    result = nasdaq_source.NasdaqDataLinkSource(
        session=session,
    ).fetch_series(
        "milho_futuro",
        dt.date(2026, 12, 6),
        dt.date(2026, 12, 6),
        force_refresh=True,
    )

    assert result.index.tolist() == [pd.Timestamp("2026-12-06")]
    assert result["value"].tolist() == [101.5]


def test_parser_rejects_csv_without_settlement_column():
    with pytest.raises(ValueError, match="Date and Settle"):
        nasdaq_source.NasdaqDataLinkCsvParser.parse(
            b"Date,Close\n2026-12-04,101.5\n",
            dt.date(2026, 12, 4),
            dt.date(2026, 12, 4),
        )


def test_rejects_reversed_period_and_unknown_indicator():
    source = nasdaq_source.NasdaqDataLinkSource()

    with pytest.raises(ValueError, match="start date"):
        source.fetch_series(
            "boi_futuro",
            dt.date(2026, 12, 5),
            dt.date(2026, 12, 4),
        )
    with pytest.raises(ValueError, match="Unsupported futures indicator"):
        source.fetch_series(
            "boi_negociado",
            dt.date(2026, 12, 4),
            dt.date(2026, 12, 4),
        )


def test_propagates_nasdaq_http_errors(monkeypatch):
    session = FakeSession(FakeResponse(b"forbidden", status_code=403))
    monkeypatch.setattr(nasdaq_source, "read_cache", Mock(return_value=None))
    source = nasdaq_source.NasdaqDataLinkSource(session=session)

    with pytest.raises(requests.HTTPError, match="HTTP 403"):
        source.fetch_series(
            "boi_futuro",
            dt.date(2026, 12, 4),
            dt.date(2026, 12, 4),
            force_refresh=True,
        )


def test_future_market_builder_uses_nasdaq_for_all_futures():
    class FakeNasdaqSource:
        def __init__(self):
            self.indicators = []

        def fetch_series(self, indicator, start, end, force_refresh=False):
            self.indicators.append(indicator)
            values = {
                "boi_futuro": 218.55,
                "soja_futuro": 1100.0,
                "milho_futuro": 450.0,
            }
            return pd.DataFrame(
                {"value": [values[indicator]]},
                index=pd.DatetimeIndex([start], name="date"),
            )

    source = FakeNasdaqSource()
    result = FutureMarketBuilder(nasdaq_source=source).build(
        dt.date(2026, 12, 4),
        dt.date(2026, 12, 5),
    )

    assert source.indicators == ["boi_futuro", "soja_futuro", "milho_futuro"]
    assert result.loc["2026-12-05"].to_dict() == {
        "boi_futuro": 218.55,
        "soja_futuro": 1100.0,
        "milho_futuro": 450.0,
    }
