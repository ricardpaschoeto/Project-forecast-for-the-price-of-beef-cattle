import datetime as dt
import os

import pytest

from data_pipeline.modules.macro.bcb_source import BcbSource
from data_pipeline.modules.macro.ecb_source import EcbSource
from data_pipeline.modules.macro.fred_source import FredSource
from data_pipeline.modules.macro.ibge_source import IbgeSource
from data_pipeline.modules.macro.lpr_source import LprSource

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_MACRO_DATA_INTEGRATION_TESTS") != "1",
    reason="Set RUN_MACRO_DATA_INTEGRATION_TESTS=1 to contact macro data providers.",
)


@pytest.mark.parametrize("window_days", [1, 30])
@pytest.mark.parametrize(
    ("source_name", "indicator"),
    [
        ("dolar_brl", None),
        ("bcb", None),
        ("fred", None),
        ("ecb", None),
        ("ibge", "ipca"),
        ("ibge", "pib_brasil"),
        ("ibge", "pib_agro"),
        ("lpr", None),
    ],
)
def test_macro_sources_fetch_recent_historical_windows(source_name, indicator, window_days):
    end = dt.date.today() - dt.timedelta(days=1)
    start = end - dt.timedelta(days=window_days - 1)
    sources = {
        "dolar_brl": BcbSource,
        "bcb": BcbSource,
        "fred": FredSource,
        "ecb": EcbSource,
        "ibge": IbgeSource,
        "lpr": LprSource,
    }

    if source_name == "ibge":
        result = sources[source_name]().fetch_series(
            indicator,
            start,
            end,
            force_refresh=True,
        )
    elif source_name == "dolar_brl":
        result = sources[source_name]().fetch_usd_brl(
            start,
            end,
            force_refresh=True,
        )
    else:
        result = sources[source_name]().fetch_series(
            start,
            end,
            force_refresh=True,
        )

    assert not result.empty
    assert result.index.min().date() >= start
    assert result.index.max().date() <= end
