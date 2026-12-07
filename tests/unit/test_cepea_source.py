import datetime as dt
from io import BytesIO
from unittest.mock import Mock

import pandas as pd
import pytest

from data_pipeline.modules.market import cepea_source


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass


class FakeSession:
    def __init__(self, content):
        self.content = content
        self.url = None
        self.request_timeout = None
        self.request_headers = None

    def get(self, url, timeout, headers):
        self.url = url
        self.request_timeout = timeout
        self.request_headers = headers
        return FakeResponse(self.content)


def _workbook_bytes():
    raw = pd.DataFrame(
        [
            ["Data", "Valor US$", "Valor R$"],
            ["04/12/2026", "70,25", "400,00"],
        ]
    )
    content = BytesIO()
    raw.to_excel(content, header=False, index=False)
    return content.getvalue()


def test_fetches_the_official_cepea_usd_column(monkeypatch):
    session = FakeSession(_workbook_bytes())
    monkeypatch.setattr(cepea_source, "read_cache", Mock(return_value=None))
    monkeypatch.setattr(cepea_source, "write_cache", Mock())

    result = cepea_source.CepeaHistoricalDataSource(session=session).fetch_series(
        "boi_dolar",
        dt.date(2026, 12, 4),
        dt.date(2026, 12, 4),
        force_refresh=True,
    )

    assert session.url == cepea_source.CepeaHistoricalDataSource.INDICATORS[
        "boi_dolar"
    ].url
    assert session.request_timeout == 60
    assert (
        session.request_headers
        == cepea_source.CepeaHistoricalDataSource.REQUEST_HEADERS
    )
    assert result.iloc[0]["value"] == 70.25
    assert result.index[0] == pd.Timestamp("2026-12-04")


def test_parses_brl_indicators_and_rejects_missing_usd_column():
    raw = pd.DataFrame(
        [
            ["Data", "Valor US$", "Valor R$"],
            ["04/12/2026", "70,25", "400,00"],
        ]
    )

    result = cepea_source.CepeaWorkbookParser.parse_table(raw, currency="BRL")

    assert result.iloc[0]["value"] == 400.0
    assert cepea_source.CepeaHistoricalDataSource.INDICATORS["soja_real"].url.endswith(
        "soja.aspx?id=92"
    )
    assert cepea_source.CepeaHistoricalDataSource.INDICATORS["milho_real"].url.endswith(
        "milho.aspx?id=77"
    )

    with pytest.raises(ValueError, match="USD price columns"):
        cepea_source.CepeaWorkbookParser.parse_table(
            pd.DataFrame([["Data", "Valor R$"], ["04/12/2026", "400,00"]]),
            currency="USD",
        )
