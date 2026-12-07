import datetime as dt

import pandas as pd

from data_pipeline.modules.market import market_builder


class FakeCepeaSource:
    def fetch_series(self, indicator, start, end, force_refresh=False):
        values = {
            "soja_real": 130.0,
            "boi_negociado": 320.0,
            "boi_dolar": 64.0,
            "milho_real": 75.0,
        }
        return pd.DataFrame(
            {"value": [values[indicator]]},
            index=pd.DatetimeIndex([start], name="date"),
        )


def test_market_builder_uses_cepea_without_legacy_sources(monkeypatch):
    monkeypatch.setattr(
        market_builder,
        "CepeaHistoricalDataSource",
        FakeCepeaSource,
    )

    result = market_builder.get_market_data(
        dt.date(2026, 12, 1),
        dt.date(2026, 12, 2),
    )

    assert list(result.columns) == [
        "soja_real",
        "boi_negociado",
        "boi_real",
        "boi_dolar",
        "milho_real",
    ]
    assert result.loc[pd.Timestamp("2026-12-02"), "boi_real"] == 320.0
    assert result.loc[pd.Timestamp("2026-12-02"), "boi_dolar"] == 64.0
