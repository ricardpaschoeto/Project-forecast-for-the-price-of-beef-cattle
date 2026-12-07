import datetime as dt
import os

import pytest

from data_pipeline.modules.future_market.nasdaq_source import (
    NasdaqDataLinkSource,
)

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_MARKET_DATA_INTEGRATION_TESTS") != "1",
    reason="Set RUN_MARKET_DATA_INTEGRATION_TESTS=1 to contact Nasdaq Data Link.",
)


@pytest.mark.parametrize(
    ("indicator", "window"),
    [
        ("boi_futuro", 1),
        ("boi_futuro", 30),
        ("boi_futuro", 2192),
        ("soja_futuro", 1),
        ("soja_futuro", 30),
        ("soja_futuro", 2192),
        ("milho_futuro", 1),
        ("milho_futuro", 30),
        ("milho_futuro", 2192),
    ],
)
def test_fetches_nasdaq_futures_for_requested_window(indicator, window, monkeypatch):
    from data_pipeline.modules.future_market import nasdaq_source

    monkeypatch.setattr(nasdaq_source, "write_cache", lambda *_: None)
    end = dt.date.today() - dt.timedelta(days=1)
    start = end - dt.timedelta(days=window - 1)
    result = NasdaqDataLinkSource().fetch_series(
        indicator,
        start,
        end,
        force_refresh=True,
    )

    assert not result.empty
    assert result["value"].notna().any()
    assert result.index.min().date() == start
    assert result.index.max().date() == end
